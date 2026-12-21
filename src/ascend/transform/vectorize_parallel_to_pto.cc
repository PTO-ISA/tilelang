// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file vectorize_parallel_to_pto.cc
 * \brief VectorizeParallelToPTO: rewrite verified T.Parallel loops inside
 * PTO SIMD_VF blocks into logical VMI code.
 *
 * Consumes the pto_parallel_loop_layout fragment written by
 * LayoutInference and verified by VerifyParallelToPTO. Per parallel unit:
 *   1. invert the lane fragment through the shared helper (the inverse
 *      layout's own Forward result is the single source of truth);
 *   2. build the chunk loop for q in [0, E/L), mapping the loop variable
 *      to q * L + lane;
 *   3. classify UB accesses via the shared MemoryAccess analysis
 *      (continuous -> vload/vstore via tl.access_ptr(start, L, rw);
 *      lane-uniform -> scalar BufferLoad with lane bound to 0);
 *   4. convert the structured source statements recursively: If becomes
 *      either a scalar IfThenElse (scalar condition) or a pair of branch
 *      masks derived from the current active mask, and Serial is copied
 *      through as a scalar shell with only its body converted;
 *   5. convert value expressions (value roles tracked by result dtype);
 *      every VMI with a return value is bound through EmitBind before use;
 *   6. delete the consumed layout annotation, keep the SIMD_VF block
 *      annotations, and leave no unconverted Parallel behind.
 *
 * A local written in any automatic Parallel in a VF is a single register
 * shared by the units of that VF. Branches and tails merge into its current
 * value under the active mask. A full overwrite requires no merge.
 *
 * Mask model. The converter tracks SSA references to runtime VMI masks; no
 * runtime mask stack is emitted. The unit's chunk/tail root mask is
 * mask_var_ (`shared_mask_` when the extent is divisible, a per-chunk
 * create_mask(remaining) otherwise). Every statement region has an active
 * mask (`active_mask_`), initialized to the root mask and narrowed at each
 * lane-varying conditional:
 *
 *     M_then = active & cond
 *     M_else = active & ~M_then            (only when an else arm exists)
 *
 * Continuous stores use the active mask, so an inactive lane is never
 * written. Branches do not modify the root mask, the layout or the chunk
 * mapping; `active_mask_`, `bind_env_` and `value_map_` are saved and
 * restored per If arm and per Serial shell. The source condition is
 * converted at the original If entry, so its loads are read once and before
 * any branch store (the entry snapshot). Min/Max use direct instructions or,
 * for strict floating point, ordered comparison and selection over the same
 * operands. `tl.infinity` becomes a FloatImm at the Call entry.
 *
 * Supported shapes: 1D parallel units and two-layer adjacent Parallel nests
 * (2D — the nest converts as one unit with the layout
 * annotation on its outermost For); sequential units and static extents
 * with full or tail masks are allowed. Nested If/Serial inside T.Parallel is
 * supported. A third parallel layer or any other unsupported structure is
 * rejected by Verify.
 *
 * Non-divisible extents emit a tail chunk whose vload reads the full L
 * lanes from its chunk base: the ISA intentionally keeps load instructions
 * unmasked for performance, so the per-chunk tail mask constrains
 * computation and stores only, never the load. Reading the full L lanes
 * past the logical tail requires a caller-provided readable padded range.
 * A branch mask also leaves the load width unchanged. The caller must
 * provide L readable elements from the emitted start address, including
 * lanes excluded by the branch condition.
 * The compute and store masks keep those padded values out of the valid
 * outputs. Compact outputs of exactly E elements remain safe because the
 * masked store never writes past E.
 */

#include <tvm/ffi/base_details.h>
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/extra/structural_hash.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "parallel_to_pto_utils.h"
#include "vmi_alloc.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;
namespace pto_analysis = ::tvm::tl::pto;

namespace {

DataType VectorDType(DataType elem, int64_t lanes) {
  return elem.with_lanes(static_cast<int>(lanes));
}

const Op &VmiOp(const std::string &tail) { return Op::Get("tl.vmi." + tail); }

// This version keeps local DCE in Vectorize so
// its directly emitted TIR/PTODSL is cleaner and easier to inspect.
// Cleanup may later move to PTOAS canonicalization/DCE to reduce
// TileLang-specific code and maintenance; clean-output checks would then
// target the optimized PTOAS IR. The emitted IR must be valid and preserve
// program semantics even before DCE.
//
// Dead vector-chain elimination on one converted chunk body. The
// conversion can leave Bind statements whose Var is never referenced:
// source binds consumed only through the address alias environment
// (bind_env_) never use their converted Var, and an unused source bind
// strands its whole value chain (vci/vbrc/vadd/vload).
//
// The traversal is a scope-aware *reverse liveness* pass — a
// dead Bind must not survive just because it was wrapped in an AttrStmt
// or appears as the only statement of a body. The rules are:
//   1. A SeqStmt is processed back to front; `live` always holds the
//      vars everything *after* the current statement needs.
//   2. A Bind's LHS var is a definition, never a use. When the result is
//      not live and the RHS is discardable, the Bind is deleted and its
//      RHS inputs do NOT become live (so the dead chain collapses in one
//      pass); otherwise it is kept and its RHS inputs join `live`.
//   3. An AttrStmt body is cleaned in its own nested scope with a fresh
//      liveness set; only the vars actually referenced inside propagate
//      outward. Attribute node/value references are always uses, and the
//      attribute structure and evaluation position are preserved.
//   4. A bare Bind follows the same rules; when everything dies the
//      remains are a legal no-op (Evaluate(0)).
// Nothing is merged, reordered or otherwise rescheduled;
// referenced loads stay exactly where they were (vecadd keeps its three
// vloads), and Bind-free (frontend-inlined) bodies are untouched.
class DeadBindElim {
public:
  Stmt operator()(const Stmt &stmt) {
    std::set<const VarNode *> live;
    Stmt out = Run(stmt, &live);
    return out.defined() ? out : NoOp();
  }

private:
  static Stmt NoOp() { return Evaluate(make_zero(DataType::Int(32))); }

  static void CollectExprVars(const PrimExpr &expr,
                              std::set<const VarNode *> *live) {
    PostOrderVisit(expr, [&](const ObjectRef &n) {
      if (const auto *v = n.as<VarNode>()) {
        live->insert(v);
      }
    });
  }

  static void CollectStmtVars(const Stmt &stmt,
                              std::set<const VarNode *> *live) {
    PostOrderVisit(stmt, [&](const ObjectRef &n) {
      if (const auto *v = n.as<VarNode>()) {
        live->insert(v);
      }
    });
  }

  static bool DiscardableRhs(const PrimExpr &rhs) {
    // Only discard known read-only VMI calls, their address descriptors
    // and scalar bit operations. Verify excludes volatile loads and opaque
    // address computations, so ordinary UB reads are safe to drop too.
    static const std::set<std::string> kDiscardable = {
        "tl.vmi.vload",
        "tl.vmi.vbrc",
        "tl.vmi.vci",
        "tl.vmi.vadd",
        "tl.vmi.vsub",
        "tl.vmi.vmul",
        "tl.vmi.vdiv",
        "tl.vmi.vmin",
        "tl.vmi.vmax",
        "tl.vmi.vmins",
        "tl.vmi.vmaxs",
        "tl.vmi.vabs",
        "tl.vmi.vexp",
        "tl.vmi.vln",
        "tl.vmi.vsqrt",
        "tl.vmi.vcvt",
        "tl.vmi.vinterpret_cast",
        "tl.vmi.vcmp",
        "tl.vmi.vcmps",
        "tl.vmi.vsel",
        "tl.vmi.vand",
        "tl.vmi.vor",
        "tl.vmi.vnot",
        "tl.vmi.pair_get",
        "tl.vmi.vfloordiv",
        "tl.vmi.vfloormod",
        "tl.vmi.vshl",
        "tl.vmi.vshls",
        "tl.vmi.vshr",
        "tl.vmi.vshrs",
        "tl.vmi.vxor",
        "tl.access_ptr",
    };
    bool discardable = true;
    PostOrderVisit(rhs, [&](const ObjectRef &n) {
      if (const auto *call = n.as<CallNode>()) {
        const auto *op = call->op.as<OpNode>();
        const std::string name = op != nullptr ? op->name : "";
        if (kDiscardable.count(name) == 0 &&
            pto_analysis::GetPtoBitOp(GetRef<Call>(call)) ==
                pto_analysis::PtoBitOp::kNone) {
          discardable = false;
        }
      }
    });
    return discardable;
  }

  // Returns the kept statement, or an *undefined* Stmt when the statement
  // was deleted (only a Bind can be deleted). `live` is threaded from
  // later statements back to earlier ones.
  Stmt Run(const Stmt &stmt, std::set<const VarNode *> *live) {
    if (const auto *bind = stmt.as<BindNode>()) {
      if (live->count(bind->var.get()) == 0 && DiscardableRhs(bind->value)) {
        // Dead and safe to drop: the RHS inputs stay out of `live`, so a
        // chain feeding only this Bind collapses in the same pass.
        return Stmt();
      }
      // Kept: classic liveness — subtract the definition, add the uses.
      live->erase(bind->var.get());
      CollectExprVars(bind->value, live);
      return stmt;
    }
    if (const auto *seq = stmt.as<SeqStmtNode>()) {
      Array<Stmt> kept;
      for (auto it = seq->seq.rbegin(); it != seq->seq.rend(); ++it) {
        Stmt sub = Run(*it, live);
        if (sub.defined()) {
          kept.push_back(sub);
        }
      }
      if (kept.empty()) {
        return NoOp();
      }
      // std::reverse does not accept the ffi Array iterators on this
      // toolchain; re-append in reverse instead.
      Array<Stmt> forward;
      for (auto it = kept.rbegin(); it != kept.rend(); ++it) {
        forward.push_back(*it);
      }
      return SeqStmt::Flatten(forward);
    }
    if (const auto *attr = stmt.as<AttrStmtNode>()) {
      // Nested scope: clean the body with a fresh liveness set, then
      // propagate only the references that survive to its entry (external
      // uses; vars defined and used only inside never escape because the
      // converted Vars are unique objects). Attribute node/value
      // references are always uses and keep the structure.
      std::set<const VarNode *> body_live;
      Stmt body = Run(attr->body, &body_live);
      if (!body.defined()) {
        body = NoOp();
      }
      live->insert(body_live.begin(), body_live.end());
      if (auto ne = attr->node.try_cast<ObjectRef>()) {
        if (const auto *pe = ne.value().as<PrimExprNode>()) {
          CollectExprVars(GetRef<PrimExpr>(pe), live);
        }
      }
      CollectExprVars(attr->value, live);
      if (body.same_as(attr->body)) {
        return stmt;
      }
      return AttrStmt(attr->node, attr->attr_key, attr->value, body);
    }
    // Any other statement is always kept; all its Var occurrences are
    // uses.
    CollectStmtVars(stmt, live);
    return stmt;
  }
};

class VectorizeParallelToPTOImpl : public StmtExprMutator {
public:
  static PrimFunc Substitute(PrimFunc f, bool relaxed_minmax) {
    VectorizeParallelToPTOImpl mutator;
    mutator.relaxed_minmax_ = relaxed_minmax;
    mutator.storage_.Build(f->body);
    PrimFuncNode *fptr = f.CopyOnWrite();
    fptr->body = mutator.VisitStmt(f->body);
    return GetRef<PrimFunc>(fptr);
  }

private:
  // ------------------------------------------------------------------
  // Unified unit discovery (shared rules with Verify).
  // A SIMD_VF region contains zero or more *sequential* parallel units.
  // Each unit is the outermost parallel For of a 1D loop or of a
  // two-layer adjacent Parallel nest (2D); a third parallel layer (or a
  // Parallel under an unsupported wrapper) is rejected by Verify and
  // defensively rejected here too.
  // ------------------------------------------------------------------
  // ------------------------------------------------------------------
  // SIMD_VF block entry
  // ------------------------------------------------------------------
  // AllocBuffer is a flat definition visible to later siblings. Every other
  // statement restores the owner environment on leaving its lexical scope.
  Stmt VisitStmt(const Stmt &stmt) final {
    if (stmt.as<AllocBufferNode>()) {
      return StmtExprMutator::VisitStmt(stmt);
    }
    const size_t allocation_mark = active_allocations_.size();
    Stmt result = StmtExprMutator::VisitStmt(stmt);
    active_allocations_.resize(allocation_mark);
    return result;
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    for (const Buffer &buffer : op->alloc_buffers) {
      active_allocations_.push_back(buffer);
    }
    if (op->name_hint != "SIMD_VF" || !unit_mappings_.empty()) {
      auto block = Downcast<SBlock>(StmtExprMutator::VisitStmt_(op));
      return RemovePromotedAllocations(block);
    }
    // Shared region scan: the same implementation Verify uses, so
    // skip/reject/convert decisions cannot drift apart.
    const Stmt &region = op->body;
    pto_analysis::PtoRegionScan scan = pto_analysis::ScanPtoRegion(region);
    if (!scan.has_any_parallel) {
      // Pure hand-written VMI region (possibly with control flow): skipped
      // by both passes; no lanes annotation needed.
      return StmtExprMutator::VisitStmt_(op);
    }
    ICHECK(!scan.has_unsupported_wrapper)
        << "[VectorizeParallelToPTO] internal error: unsupported wrapper "
           "structure passed Verify: "
        << scan.issue;
    ICHECK(!scan.units.empty())
        << "[VectorizeParallelToPTO] internal error: parallel units lost "
           "after scan";

    // Compute each inverse once for both mask planning and conversion.
    bool any_divisible = false;
    for (const For &unit : scan.units) {
      auto mapping = pto_analysis::InvertPtoLaneLayout(unit);
      any_divisible |= mapping.tail_lanes == 0;
      unit_mappings_.emplace(unit, std::move(mapping));
    }

    // Keep the mapping alive across ConvertUnit and ConvertScoped resets.
    lanes_ = unit_mappings_.at(scan.units.front()).lanes;
    Array<Stmt> prologue;
    if (any_divisible) {
      shared_mask_ = Var("mask", DataType::Bool(lanes_));
      IntImm size(DataType::Int(32), lanes_);
      prologue.push_back(
          Bind(shared_mask_, Call(shared_mask_.dtype(), VmiOp("create_mask"),
                                  {size}, {{"size", size}})));
    }
    for (const Buffer &old : storage_.PrivateAllocations(op)) {
      Buffer slot = decl_buffer(old->shape, old->dtype.with_lanes(lanes_),
                                old->name + "_v", old.scope());
      promoted_.Set(old->data, slot);
      bool scalar = old.scope() == "local.var";
      prologue.push_back(
          AllocBuffer(slot, {{attr::kVmiAllocKind,
                              String(scalar ? attr::kVmiAllocKindData
                                            : attr::kVmiAllocKindDataArray)}}));
      if (scalar) {
        PrimExpr zero =
            BroadcastToLanes("zero", make_zero(old->dtype), &prologue);
        prologue.push_back(BufferStore(slot, zero, {Integer(0)}));
      }
    }
    Stmt new_body = VisitStmt(region);
    if (!prologue.empty()) {
      // Keep register values and masks inside the target vecscope.
      const auto *scope = new_body.as<AttrStmtNode>();
      if (scope && scope->attr_key == "tl.simdvf_scope") {
        prologue.push_back(scope->body);
        new_body = AttrStmt(scope->node, scope->attr_key, scope->value,
                            SeqStmt::Flatten(prologue));
      } else {
        prologue.push_back(new_body);
        new_body = SeqStmt::Flatten(prologue);
      }
    }
    unit_mappings_.clear();
    promoted_.clear();
    saved_bits_.clear();
    bit_slots_.clear();
    SBlock block = GetRef<SBlock>(op);
    block.CopyOnWrite()->body = std::move(new_body);
    return RemovePromotedAllocations(block);
  }

  SBlock RemovePromotedAllocations(SBlock block) const {
    Array<Buffer> kept;
    for (const Buffer &b : block->alloc_buffers) {
      if (!storage_.IsPrivate(b->data))
        kept.push_back(b);
    }
    if (kept.size() != block->alloc_buffers.size()) {
      block.CopyOnWrite()->alloc_buffers = std::move(kept);
    }
    return block;
  }

  Stmt VisitStmt_(const AllocBufferNode *op) final {
    if (storage_.IsPrivate(op->buffer->data))
      return Evaluate(0);
    active_allocations_.push_back(op->buffer);
    return GetRef<Stmt>(op);
  }

  Stmt VisitStmt_(const BindNode *op) final {
    if (!unit_mappings_.empty()) {
      if (auto bits = BroadcastBits(op->value)) {
        // Evaluate just once, before any later writes to the input UB.
        // Keep the typed binding for any remaining scalar consumers.
        Var raw(op->var->name_hint + "_bits", bits.value().dtype());
        saved_bits_.Set(op->var, raw);
        return SeqStmt::Flatten(
            Bind(raw, bits.value()),
            Bind(op->var, reinterpret(op->var.dtype(), raw)));
      }
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  // Explicit initializers and resets between units execute in source order.
  Stmt VisitStmt_(const BufferStoreNode *op) final {
    if (!promoted_.count(op->buffer->data)) {
      if (!unit_mappings_.empty() && storage_.IsOrdinary(op->buffer) &&
          BroadcastBits(op->value).defined())
        bit_slots_.insert(op->buffer->data.get());
      return StmtExprMutator::VisitStmt_(op);
    }
    return InitializePrivateSlot(promoted_[op->buffer->data], op->value);
  }

  Stmt InitializePrivateSlot(const Buffer &slot, const PrimExpr &value) {
    // A scalar float join can become an unsupported A5 select even for
    // two constants. Keep loads lazy and join the two vector writes.
    if (const auto *choice = pto::MatchPrivateFloatChoice(value)) {
      Stmt then_case = InitializePrivateSlot(slot, choice->args[1]);
      Stmt else_case = InitializePrivateSlot(slot, choice->args[2]);
      return IfThenElse(choice->args[0], then_case, else_case);
    }
    Array<Stmt> seq;
    PrimExpr vec = BroadcastToLanes("init", value, &seq);
    seq.push_back(BufferStore(slot, vec, {Integer(0)}));
    return SeqStmt::Flatten(seq);
  }

  Stmt VisitStmt_(const ForNode *op) final {
    auto it = unit_mappings_.find(GetRef<For>(op));
    if (it != unit_mappings_.end()) {
      return ConvertUnit(it->first, it->second);
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  // ------------------------------------------------------------------
  // Per-unit conversion
  // ------------------------------------------------------------------
  Stmt ConvertUnit(const For &loop,
                   const pto_analysis::PtoInverseMapping &mapping) {
    // The inverse mapping comes from the region entry: it is the shared
    // source of truth for lanes, the mask plan and the body conversion
    // (see InvertPtoLaneLayout).
    // Reset per-unit conversion state.
    bind_env_.clear();
    value_map_.clear();
    floor_.Reset();
    tmp_counter_ = 0;
    // Keep the complete mapping (2D fields included) for the
    // per-access analysis calls in ConvertBody.
    unit_mapping_ = mapping;

    // For a 2D unit the vectorized coordinate is the selected
    // dimension; the other one stays a serial loop var. The converted
    // body is the innermost compute body.
    const ForNode *inner = nullptr;
    if (const auto *body_for = loop->body.as<ForNode>()) {
      if (body_for->kind == ForKind::kParallel) {
        inner = body_for;
      }
    }
    const Var vector_var =
        mapping.is_2d
            ? (mapping.select_inner ? mapping.inner_var : mapping.outer_var)
            : loop->loop_var;
    loop_var_ = vector_var;
    lanes_ = mapping.lanes;
    // The chunk loop covers the padded chunk count Q = P / L
    // (mapping.chunk_count), which includes the tail chunk of a
    // non-divisible extent.
    nchunks_ = mapping.chunk_count;
    chunk_var_ = Var("q", vector_var.dtype());
    lane_var_ = mapping.lane_var; // analysis placeholder; never escapes
    chunk_analysis_ = mapping.chunk_var;

    // The substitution loop_var -> chunk_analysis_ * L + lane_var_ drives
    // all address/index rewriting (same expression the shared helper
    // uses).
    lane_indexed_expr_ = mapping.index_expr;

    // A divisible extent uses the caller's shared full mask (constant
    // across chunks). A non-divisible extent gets a per-unit scalar
    // `remaining` that starts at the logical extent E and decreases by L
    // per chunk; each chunk binds a dynamic create_mask(remaining, L)
    // before the body and updates remaining at the chunk end. The tail
    // chunk's mask zeroes the lanes past E, which protects the store
    // (loads still read the full padded range — the caller guarantees
    // its readability; the store mask never widens a write past E).
    // The mask var must exist before the body conversion: the
    // converted vstore/vadd reference it while the body is built.
    const bool has_tail = mapping.tail_lanes != 0;
    if (!has_tail) {
      mask_var_ = shared_mask_;
    } else {
      // decl_buffer shapes the Var with a local.var pointer type; the
      // codegen reads the scope from there and emits the scalar
      // local-variable form the PTODSL surface expects.
      remaining_buffer_ =
          tirx::decl_buffer({IntImm(DataType::Int(32), 1)}, DataType::Int(32),
                            "remaining", "local.var");
      // The per-chunk mask bind is emitted inside the chunk loop below;
      // this var is what it binds and what the body references.
      mask_var_ = Var("mask", DataType::Bool(static_cast<int>(lanes_)));
    }
    // The root mask is also the initial active mask of the unit body. A
    // lane-varying conditional narrows it for its own arms only; statements
    // after the conditional (and statements in a serial shell) keep the
    // surrounding active mask.
    active_mask_ = mask_var_;

    // Convert the unit body statements in order. For a 2D unit this is
    // the innermost compute body; the outer (kept) coordinate is
    // re-emitted as a serial loop around the chunk loop.
    Array<Stmt> unit_stmts;
    ConvertBody(inner != nullptr ? static_cast<const Stmt &>(inner->body)
                                 : static_cast<const Stmt &>(loop->body),
                &unit_stmts);

    // Drop binds whose value is never used (address-only aliases and
    // unused source binds strand vci/vbrc/vadd/vload chains) before the
    // chunk loop is built.
    Stmt eliminated = DeadBindElim()(SeqStmt::Flatten(unit_stmts));
    eliminated = ShareFloorDivMod(eliminated);
    Array<Stmt> chunk_seq;
    if (!has_tail) {
      chunk_seq.push_back(std::move(eliminated));
    } else {
      // Per-chunk mask bind + body + remaining update, in that order.
      // mask_var_ was created before the body conversion.
      PrimExpr remaining_load =
          BufferLoad(remaining_buffer_, {make_zero(DataType::Int(32))});
      PrimExpr mask_value =
          Call(DataType::Bool(static_cast<int>(lanes_)), VmiOp("create_mask"),
               {remaining_load},
               {{"size", IntImm(DataType::Int(32), static_cast<int>(lanes_))}});
      chunk_seq.push_back(Bind(mask_var_, mask_value));
      chunk_seq.push_back(std::move(eliminated));
      PrimExpr next_remaining =
          remaining_load -
          IntImm(DataType::Int(32), static_cast<int64_t>(lanes_));
      chunk_seq.push_back(BufferStore(remaining_buffer_, next_remaining,
                                      {make_zero(DataType::Int(32))}));
    }
    Stmt chunk_body = SeqStmt::Flatten(chunk_seq);
    Stmt chunk_loop =
        For(chunk_var_, make_zero(chunk_var_->dtype),
            IntImm(chunk_var_->dtype, static_cast<int64_t>(nchunks_)),
            ForKind::kSerial, chunk_body);
    if (inner == nullptr) {
      if (!has_tail) {
        return chunk_loop;
      }
      // remaining lives across the whole chunk loop: declare it, set it
      // to E once before the loop.
      Stmt init =
          BufferStore(remaining_buffer_,
                      IntImm(DataType::Int(32),
                             static_cast<int64_t>(mapping.logical_extent)),
                      {make_zero(DataType::Int(32))});
      return SeqStmt::Flatten(AllocBuffer(remaining_buffer_),
                              SeqStmt::Flatten(init, chunk_loop));
    }
    // 2D: keep the non-vectorized coordinate as the outer
    // serial loop; the vectorized dimension becomes the chunk loop.
    const Var kept_var =
        mapping.select_inner ? loop->loop_var : inner->loop_var;
    const int64_t kept_extent =
        mapping.select_inner ? mapping.outer_extent : mapping.inner_extent;
    Stmt kept_body = chunk_loop;
    if (has_tail) {
      // remaining resets to E inside the kept loop: every row starts a
      // fresh recursion, so rows are independent and the tail chunk of
      // each row masks exactly that row's tail lanes.
      Stmt init =
          BufferStore(remaining_buffer_,
                      IntImm(DataType::Int(32),
                             static_cast<int64_t>(mapping.logical_extent)),
                      {make_zero(DataType::Int(32))});
      kept_body = SeqStmt::Flatten(init, chunk_loop);
    }
    Stmt kept_loop =
        For(kept_var, make_zero(kept_var->dtype),
            IntImm(kept_var->dtype, static_cast<int64_t>(kept_extent)),
            ForKind::kSerial, kept_body);
    Stmt result =
        has_tail ? SeqStmt::Flatten(AllocBuffer(remaining_buffer_), kept_loop)
                 : kept_loop;
    return result;
  }

  // Substitute the analysis chunk var with the real loop var q (and keep
  // the lane placeholder for lane-binding steps).
  PrimExpr BindChunkToQ(const PrimExpr &expr) const {
    class Replacer : public ExprMutator {
    public:
      Replacer(const VarNode *from, const Var &to) : from_(from), to_(to) {}
      PrimExpr VisitExpr_(const VarNode *op) final {
        if (op == from_) {
          return to_;
        }
        return ffi::GetRef<PrimExpr>(op);
      }

    private:
      const VarNode *from_;
      Var to_;
    };
    return Replacer(chunk_analysis_.get(), chunk_var_)(expr);
  }

  // Rewrite Var references inside metadata objects through value_map_
  // Follows containers (Array/Map) structurally; PrimExprs get a
  // var substitution.
  ObjectRef RemapMetadataVars(const ObjectRef &obj) const {
    if (!obj.defined()) {
      return obj;
    }
    if (const auto *expr = obj.as<PrimExprNode>()) {
      class RemapVars : public ExprMutator {
      public:
        RemapVars(const Map<Var, Var> &vmap) : vmap_(vmap) {}
        PrimExpr VisitExpr_(const BufferLoadNode *op) final {
          auto load = Downcast<BufferLoad>(ExprMutator::VisitExpr_(op));
          if (load->predicate.defined()) {
            // Unit access predicates have already been proved constant true.
            return BufferLoad(load->buffer, load->indices, std::nullopt,
                              load->span);
          }
          return load;
        }
        PrimExpr VisitExpr_(const VarNode *op) final {
          auto it = vmap_.find(GetRef<Var>(op));
          if (it != vmap_.end()) {
            return (*it).second;
          }
          return GetRef<PrimExpr>(op);
        }

      private:
        const Map<Var, Var> &vmap_;
      };
      return RemapVars(value_map_)(GetRef<PrimExpr>(expr));
    }
    // Containers are rejected by Verify (metadata must be a PrimExpr);
    // reaching here with one is an internal error.
    ICHECK(obj.as<PrimExprNode>() == nullptr)
        << "[VectorizeParallelToPTO] internal error: container metadata "
           "passed Verify";
    return obj;
  }

  PrimExpr SubstituteLaneZero(const PrimExpr &expr) const {
    class ZeroLane : public ExprMutator {
    public:
      ZeroLane(const Var &lane) : lane_(lane) {}
      PrimExpr VisitExpr_(const VarNode *op) final {
        if (op == lane_.get()) {
          return make_zero(lane_->dtype);
        }
        return ffi::GetRef<PrimExpr>(op);
      }

    private:
      Var lane_;
    };
    return ZeroLane(lane_var_)(expr);
  }

  // ------------------------------------------------------------------
  // Statement conversion (pre-binds first, then the statement)
  // ------------------------------------------------------------------
  bool HasLocalAllocation(const Var &data) const {
    return std::any_of(
        active_allocations_.begin(), active_allocations_.end(),
        [&](const Buffer &buffer) { return buffer->data.same_as(data); });
  }

  bool TrackFloorOperand(const PrimExpr &expr, size_t *valid_from) const {
    if (const auto *load = expr.as<BufferLoadNode>()) {
      if (!HasLocalAllocation(load->buffer->data) ||
          load->predicate.defined()) {
        return false;
      }
      for (const PrimExpr &offset : load->buffer->ElemOffset(load->indices)) {
        if (SideEffect(offset) != CallEffectKind::kPure) {
          return false;
        }
      }
      *valid_from = std::max(*valid_from, floor_.unknown_write);
      auto it = floor_.writes.find(load->buffer->data);
      if (it != floor_.writes.end()) {
        *valid_from = std::max(*valid_from, it->second);
      }
      return true;
    }
    return SideEffect(expr) == CallEffectKind::kPure;
  }

  static bool SameFloorOperand(const PrimExpr &lhs, const PrimExpr &rhs) {
    if (const auto *lhs_load = lhs.as<BufferLoadNode>()) {
      const auto *rhs_load = rhs.as<BufferLoadNode>();
      // Structural equality can map different Buffer data vars to each other.
      return rhs_load && lhs_load->buffer.same_as(rhs_load->buffer) &&
             StructuralEqual()(lhs_load->indices, rhs_load->indices);
    }
    return StructuralEqual()(lhs, rhs);
  }

  struct FloorKey {
    PrimExpr lhs;
    PrimExpr rhs;

    bool operator==(const FloorKey &other) const {
      return SameFloorOperand(lhs, other.lhs) &&
             SameFloorOperand(rhs, other.rhs);
    }
  };

  struct FloorKeyHash {
    static size_t HashOperand(const PrimExpr &expr) {
      if (const auto *load = expr.as<BufferLoadNode>()) {
        return ffi::details::StableHashCombine(ObjectPtrHash()(load->buffer),
                                               StructuralHash()(load->indices));
      }
      return StructuralHash()(expr);
    }

    size_t operator()(const FloorKey &key) const {
      return ffi::details::StableHashCombine(HashOperand(key.lhs),
                                             HashOperand(key.rhs));
    }
  };

  struct FloorDivModState {
    std::vector<Array<Var>> groups;
    std::unordered_map<FloorKey, size_t, FloorKeyHash> available_groups;
    std::unordered_map<Var, size_t, ObjectPtrHash, ObjectPtrEqual> writes;
    size_t unknown_write = 0;

    void Reset() {
      groups.clear();
      available_groups.clear();
      writes.clear();
      unknown_write = 0;
    }
  };

  void TrackFloorResult(const PrimExpr &lhs, const PrimExpr &rhs,
                        const Var &result) {
    size_t valid_from = 0;
    if (!TrackFloorOperand(lhs, &valid_from) ||
        !TrackFloorOperand(rhs, &valid_from)) {
      return;
    }
    auto [it, inserted] = floor_.available_groups.try_emplace(
        FloorKey{lhs, rhs}, floor_.groups.size());
    if (inserted || it->second < valid_from) {
      it->second = floor_.groups.size();
      floor_.groups.emplace_back();
    }
    floor_.groups[it->second].push_back(result);
  }

  void InvalidateFloorReads(const Var &data) {
    // Group indices are append-only. A write invalidates earlier groups
    // reading this allocation (including views), but never pure SSA operands.
    if (floor_.available_groups.empty()) {
      return;
    }
    if (HasLocalAllocation(data)) {
      floor_.writes[data] = floor_.groups.size();
    } else {
      floor_.unknown_write = floor_.groups.size();
    }
  }

  Stmt ShareFloorDivMod(const Stmt &body) {
    if (std::none_of(
            floor_.groups.begin(), floor_.groups.end(),
            [](const Array<Var> &group) { return group.size() > 1; })) {
      return body;
    }
    using BindMap =
        std::unordered_map<Var, Bind, ObjectPtrHash, ObjectPtrEqual>;
    using Replacements =
        std::unordered_map<Var, Stmt, ObjectPtrHash, ObjectPtrEqual>;
    BindMap live_floors;
    PostOrderVisit(body, [&](const ObjectRef &node) {
      const auto *bind = node.as<BindNode>();
      const auto *call = bind ? bind->value.as<CallNode>() : nullptr;
      if (call && (call->op.same_as(VmiOp("vfloordiv")) ||
                   call->op.same_as(VmiOp("vfloormod")))) {
        live_floors.emplace(bind->var, GetRef<Bind>(bind));
      }
    });

    Replacements replacements;
    for (const Array<Var> &group : floor_.groups) {
      std::vector<Bind> binds;
      bool has_quotient = false;
      bool has_remainder = false;
      for (const Var &result : group) {
        auto it = live_floors.find(result);
        if (it == live_floors.end()) {
          continue;
        }
        const auto *call = it->second->value.as<CallNode>();
        has_quotient |= call->op.same_as(VmiOp("vfloordiv"));
        has_remainder |= call->op.same_as(VmiOp("vfloormod"));
        binds.push_back(it->second);
      }
      if (!has_quotient || !has_remainder) {
        continue;
      }
      const auto *first = binds.front()->value.as<CallNode>();
      Var pair("divmod_" + std::to_string(tmp_counter_++), first->dtype);
      Bind compute(pair,
                   Call(first->dtype, VmiOp("vfloordivmod"), first->args));
      for (const Bind &bind : binds) {
        const auto *call = bind->value.as<CallNode>();
        const bool is_mod = call->op.same_as(VmiOp("vfloormod"));
        Bind project(bind->var, Call(call->dtype, VmiOp("pair_get"),
                                     {pair, Integer(is_mod ? 1 : 0)}));
        replacements.emplace(bind->var, bind.same_as(binds.front())
                                            ? SeqStmt::Flatten(compute, project)
                                            : Stmt(project));
      }
    }
    if (replacements.empty()) {
      return body;
    }
    Stmt shared = IRTransform(
        body, nullptr,
        ffi::Function::FromTyped([&](const ObjectRef &node) -> ObjectRef {
          const auto *bind = node.as<BindNode>();
          auto it = replacements.find(bind->var);
          return it == replacements.end() ? node : it->second;
        }),
        Array<String>{"tirx.Bind"});
    return DeadBindElim()(shared);
  }

  void ConvertBody(const Stmt &body, Array<Stmt> *out) {
    if (const auto *alloc = body.as<AllocBufferNode>()) {
      ICHECK(storage_.IsPrivate(alloc->buffer->data));
      return;
    }
    if (const auto *seq = body.as<SeqStmtNode>()) {
      for (const auto &s : seq->seq) {
        ConvertBody(s, out);
      }
      return;
    }
    if (const auto *bind = body.as<BindNode>()) {
      // Whitelist is Verify's job; defensive check here.
      Array<Stmt> pre;
      PrimExpr value = ConvertExpr(bind->value, &pre);
      // Pre-binds first, then the Bind itself.
      for (const auto &s : pre) {
        out->push_back(s);
      }
      Var new_var(bind->var->name_hint, value.dtype());
      bind_env_.Set(bind->var, bind->value); // analysis environment
      value_map_.Set(bind->var, new_var);    // value environment
      out->push_back(Bind(new_var, value));
      return;
    }
    if (const auto *store = body.as<BufferStoreNode>()) {
      // Verify admits only absent or expression-local constant-true predicates.
      // The access is unconditional within the current branch's active mask.
      Array<Stmt> pre;
      PrimExpr value = ConvertExpr(store->value, &pre);
      if (promoted_.count(store->buffer->data)) {
        Buffer slot = promoted_[store->buffer->data];
        if (value.dtype().is_scalar())
          value = BroadcastToLanes("brc", value, &pre);
        ICHECK_EQ(value.dtype(), slot->dtype);
        if (unit_mapping_.tail_lanes || !active_mask_.same_as(mask_var_)) {
          // A branch or a partial chunk must preserve inactive lanes even
          // when this is the last assignment in the unit.
          PrimExpr old = BufferLoad(slot, {Integer(0)});
          value = EmitSelectValues(active_mask_, value, old, &pre);
        }
        for (const auto &s : pre)
          out->push_back(s);
        InvalidateFloorReads(store->buffer->data);
        out->push_back(BufferStore(slot, value, {Integer(0)}));
        return;
      }
      auto access = pto_analysis::AnalyzeBufferAccess(
          store->buffer, store->indices, /*is_write=*/true, loop_var_,
          CurrentMapping(), &analyzer_, bind_env_);
      if (access.pattern == pto_analysis::AccessPattern::kContinuous ||
          (access.pattern == pto_analysis::AccessPattern::kLaneUniform &&
           unit_mapping_.logical_extent == 1)) {
        if (value.dtype().lanes() == 1) {
          value = BroadcastToLanes("vbrc_val", value, &pre);
        }
        Array<PrimExpr> start_idx;
        for (const auto &idx : access.start_indices) {
          start_idx.push_back(
              analyzer_.Simplify(BindChunkToQ(SubstituteLaneZero(idx))));
        }
        PrimExpr ptr =
            Call(DataType::Handle(), tl::access_ptr(),
                 {BufferLoad(store->buffer, start_idx),
                  IntImm(DataType::Int(32), static_cast<int>(lanes_)),
                  IntImm(DataType::Int(32), 2)});
        for (const auto &s : pre) {
          out->push_back(s);
        }
        InvalidateFloorReads(store->buffer->data);
        // The store writes exactly the lanes the current statement region
        // executes: the root chunk/tail mask, narrowed by every enclosing
        // lane-varying conditional. No destination read-back is needed.
        out->push_back(Evaluate(
            Call(DataType::Void(), VmiOp("vstore"),
                 {value, ptr, IntImm(DataType::Int(32), 0), active_mask_})));
      } else {
        ICHECK(false)
            << "[VectorizeParallelToPTO] multiple lanes store to the same "
               "address in buffer "
            << store->buffer->name;
      }
      return;
    }
    if (const auto *attr = body.as<AttrStmtNode>()) {
      // Verify guarantees the metadata has no lane-dependent semantics
      // (direct or via bind aliases). Rewrite its Var references through
      // value_map_ so already-converted binds are not left dangling.
      Array<Stmt> stmts;
      // A statement scope: keep the source-bind and value maps scoped with it,
      // so a bind defined inside cannot remap a later sibling's reference.
      ConvertScoped(attr->body, active_mask_, &stmts);
      Stmt inner = SeqStmt::Flatten(stmts);
      // Default to the *original* node. Only PrimExpr metadata is
      // remapped; a non-object Any (int/str atom metadata) must forward
      // unchanged — the old code wrote back a default-constructed (empty)
      // node when the try_cast failed.
      ffi::Any node = attr->node;
      if (auto ne = attr->node.try_cast<ObjectRef>()) {
        if (const auto *pe = ne.value().as<PrimExprNode>()) {
          node = RemapMetadataVars(GetRef<PrimExpr>(pe));
        }
      }
      PrimExpr value = attr->value;
      if (const auto *ve = attr->value.as<PrimExprNode>()) {
        value = RemapMetadataVars(GetRef<PrimExpr>(ve)).as<PrimExpr>().value();
      }
      out->push_back(AttrStmt(node, attr->attr_key, value, inner));
      return;
    }
    if (const auto *eval = body.as<EvaluateNode>()) {
      // Convert the expression with the same machinery so no stale loop
      // variable survives; the whitelist is Verify's job.
      Array<Stmt> pre;
      PrimExpr value = ConvertExpr(eval->value, &pre);
      for (const auto &s : pre) {
        out->push_back(s);
      }
      out->push_back(Evaluate(value));
      return;
    }
    if (const auto *loop = body.as<ForNode>()) {
      ConvertSerial(loop, out);
      return;
    }
    if (const auto *ite = body.as<IfThenElseNode>()) {
      ConvertIf(ite, out);
      return;
    }
    LOG(FATAL) << "[VectorizeParallelToPTO] internal error: unsupported "
                  "statement passed Verify: "
               << body->GetTypeKey();
  }

  // Convert one nested statement region (an If arm, an AttrStmt body or a
  // Serial body) with a fixed active mask. The source-bind and value
  // environments are scoped to the region, so a Bind defined inside cannot
  // remap a sibling outside it. Emitted statements and buffer stores are not
  // rolled back, and `tmp_counter_` keeps increasing for the whole unit.
  void ConvertScoped(const Stmt &stmt, const Var &mask, Array<Stmt> *out) {
    Map<Var, PrimExpr> saved_env = bind_env_;
    Map<Var, Var> saved_map = value_map_;
    Var saved_mask = active_mask_;
    // A shared divmod result must dominate both uses under the same mask.
    floor_.available_groups.clear();
    active_mask_ = mask;
    ConvertBody(stmt, out);
    floor_.available_groups.clear();
    active_mask_ = saved_mask;
    bind_env_ = std::move(saved_env);
    value_map_ = std::move(saved_map);
  }

  // Copy a scalar serial shell through and convert only its body. The bounds
  // are copied verbatim: Verify already rejected a negative constant extent and
  // a non-positive or non-constant step, while a runtime extent is the
  // program's own contract, so the source min/extent/step are kept (a zero trip
  // count is an empty shell). The induction variable keeps its original Var:
  // it is lane-uniform, so it needs no value-map entry, and a scalar reference
  // to it survives unchanged. The active mask is preserved: every iteration
  // executes the same lanes.
  void ConvertSerial(const ForNode *loop, Array<Stmt> *out) {
    ICHECK(loop->kind == ForKind::kSerial)
        << "[VectorizeParallelToPTO] internal error: non-serial loop "
           "passed Verify";
    analyzer_.Bind(loop->loop_var,
                   Range::FromMinExtent(loop->min, loop->extent),
                   /*allow_override=*/true);
    Array<Stmt> inner;
    ConvertScoped(loop->body, active_mask_, &inner);
    // Keep the shell's step (and annotations): the step only changes the
    // sequence of values the induction variable takes, and the shell stays
    // lane-uniform either way.
    out->push_back(For(loop->loop_var, loop->min, loop->extent,
                       ForKind::kSerial, SeqStmt::Flatten(inner), std::nullopt,
                       loop->annotations, loop->step, loop->span));
  }

  // Convert a conditional. The condition is converted once at the original If
  // entry: its temporary Binds (vloads/vci/...) are emitted before any branch
  // store, which is exactly the source entry snapshot even when an arm
  // overwrites the condition's source.
  //
  // A scalar bool condition keeps a scalar IfThenElse; both arms run under the
  // parent active mask. A lane-mask condition narrows the parent into branch
  // masks and the two arms are emitted as flat statements in source order:
  //
  //     M_then = parent & cond
  //     M_else = parent & ~M_then      (only when an else arm exists)
  //
  // Statements after the If continue under the parent mask (restored by
  // ConvertScoped). The root/chunk mask itself is never modified.
  void ConvertIf(const IfThenElseNode *node, Array<Stmt> *out) {
    const Var parent = active_mask_;
    Array<Stmt> pre;
    PrimExpr cond = ConvertExpr(node->condition, &pre);
    for (const auto &s : pre) {
      out->push_back(s);
    }
    ICHECK(cond.dtype().is_bool())
        << "[VectorizeParallelToPTO] internal error: If condition passed "
           "Verify without a bool dtype: "
        << cond.dtype();
    if (IsScalarBool(cond)) {
      Array<Stmt> then_stmts;
      ConvertScoped(node->then_case, parent, &then_stmts);
      Stmt then_body = SeqStmt::Flatten(then_stmts);
      Optional<Stmt> else_body;
      if (node->else_case.defined()) {
        Array<Stmt> else_stmts;
        ConvertScoped(node->else_case.value(), parent, &else_stmts);
        else_body = SeqStmt::Flatten(else_stmts);
      }
      out->push_back(IfThenElse(cond, then_body, else_body, node->span));
      return;
    }
    // A lane-varying condition: intersect with the parent so a child branch can
    // never activate a lane its parent does not execute.
    DataType mask_ty = DataType::Bool(static_cast<int>(lanes_));
    Var then_mask =
        EmitBind("m_then", Call(mask_ty, VmiOp("vand"), {parent, cond}), out);
    // Both masks are materialised before any branch write, so every store of
    // the conditional uses a mask whose definition dominates it.
    Var else_mask;
    if (node->else_case.defined()) {
      // ~M_then is intersected with the parent: the complement of M_then
      // alone would also activate lanes outside the parent's region.
      Var not_then =
          EmitBind("m_not", Call(mask_ty, VmiOp("vnot"), {then_mask}), out);
      else_mask = EmitBind(
          "m_else", Call(mask_ty, VmiOp("vand"), {parent, not_then}), out);
    }
    Array<Stmt> then_stmts;
    ConvertScoped(node->then_case, then_mask, &then_stmts);
    for (const auto &s : then_stmts) {
      out->push_back(s);
    }
    if (!node->else_case.defined()) {
      return;
    }
    Array<Stmt> else_stmts;
    ConvertScoped(node->else_case.value(), else_mask, &else_stmts);
    for (const auto &s : else_stmts) {
      out->push_back(s);
    }
  }

  pto_analysis::PtoInverseMapping CurrentMapping() const {
    // Return the *complete* inverse mapping saved for this unit.
    // Rebuilding a 1D-only mapping here dropped is_2d, the two loop vars,
    // their extents and select_inner, so the shared access proof lost the
    // kept coordinate's range and Vectorize rejected units Verify had
    // accepted. The analysis placeholders (chunk/lane vars) are exactly
    // the ones saved from InvertPtoLaneLayout; only the emitted chunk
    // loop var q is separate (see BindChunkToQ).
    return unit_mapping_;
  }

  // ------------------------------------------------------------------
  // Expression conversion (index vars resolve through bind_env_)
  // ------------------------------------------------------------------
  PrimExpr ConvertExpr(const PrimExpr &expr, Array<Stmt> *pre) {
    if (const auto *load = expr.as<BufferLoadNode>()) {
      if (storage_.IsOrdinary(load->buffer)) {
        Buffer slot = promoted_.count(load->buffer->data)
                          ? promoted_[load->buffer->data]
                          : load->buffer;
        // ConvertIf fixes both masks before either arm writes. A source
        // binding such as old = x already captures its value in ConvertBody.
        return BufferLoad(slot, {Integer(0)});
      }
      auto access = pto_analysis::AnalyzeBufferAccess(
          load->buffer, load->indices, /*is_write=*/false, loop_var_,
          CurrentMapping(), &analyzer_, bind_env_);
      if (access.pattern == pto_analysis::AccessPattern::kContinuous) {
        Array<PrimExpr> start_idx;
        for (const auto &idx : access.start_indices) {
          start_idx.push_back(
              analyzer_.Simplify(BindChunkToQ(SubstituteLaneZero(idx))));
        }
        PrimExpr ptr =
            Call(DataType::Handle(), tl::access_ptr(),
                 {BufferLoad(load->buffer, start_idx),
                  IntImm(DataType::Int(32), static_cast<int>(lanes_)),
                  IntImm(DataType::Int(32), 1)});
        // VMI with a return value goes through EmitBind.
        return EmitBind("vload",
                        Call(VectorDType(load->dtype, lanes_), VmiOp("vload"),
                             {ptr, IntImm(DataType::Int(32), 0)},
                             {{"size", IntImm(DataType::Int(32),
                                              static_cast<int>(lanes_))}}),
                        pre);
      }
      // lane-uniform scalar load: keep the BufferLoad (lane bound to 0,
      // chunk bound to q — indices resolve through the bind env
      // inside the shared helper already) and bind it to a scalar Var in
      // the current chunk; later uses (vbrc broadcast, scalar arithmetic,
      // store values) reference that Var. Each textual occurrence binds
      // separately — no cross-access load reuse. The Var dtype is the
      // buffer's own scalar dtype.
      Array<PrimExpr> indices;
      for (const auto &idx : access.indices_after_inverse) {
        indices.push_back(
            analyzer_.Simplify(BindChunkToQ(SubstituteLaneZero(idx))));
      }
      // PTO has no masked scalar load or mask-any check. Keep this element
      // readable even when the branch mask is empty. An enclosing scalar If
      // can guard a runtime index before entering the lane-varying branch.
      return EmitBind("sload", BufferLoad(load->buffer, indices), pre);
    }
    if (const auto *var = expr.as<VarNode>()) {
      auto it = value_map_.find(GetRef<Var>(var));
      if (it != value_map_.end()) {
        return (*it).second;
      }
      if (var == loop_var_.get()) {
        // lane_indexed used as a value: explicit vci vector.
        PrimExpr base = analyzer_.Simplify(
            BindChunkToQ(SubstituteLaneZero(lane_indexed_expr_)));
        return EmitBind(
            "vci",
            Call(VectorDType(var->dtype, lanes_), VmiOp("vci"), {base},
                 {{"size",
                   IntImm(DataType::Int(32), static_cast<int>(lanes_))}}),
            pre);
      }
      return GetRef<PrimExpr>(var);
    }
    if (expr.as<IntImmNode>() || expr.as<FloatImmNode>()) {
      return expr;
    }
    if (const auto *add = expr.as<AddNode>()) {
      return ConvertBinary(add->a, add->b, "vadd", pre);
    }
    if (const auto *sub = expr.as<SubNode>()) {
      return ConvertBinary(sub->a, sub->b, "vsub", pre);
    }
    if (const auto *mul = expr.as<MulNode>()) {
      return ConvertBinary(mul->a, mul->b, "vmul", pre);
    }
    if (const auto *div = expr.as<DivNode>()) {
      return ConvertBinary(div->a, div->b, "vdiv", pre);
    }
    if (const auto *div = expr.as<FloorDivNode>()) {
      return ConvertFloor(div->a, div->b, false, pre);
    }
    if (const auto *mod = expr.as<FloorModNode>()) {
      return ConvertFloor(mod->a, mod->b, true, pre);
    }
    if (const auto *call = expr.as<CallNode>()) {
      Call value = GetRef<Call>(call);
      auto bit_op = pto_analysis::GetPtoBitOp(value);
      if (bit_op != pto_analysis::PtoBitOp::kNone) {
        return ConvertBitOp(value, bit_op, pre);
      }
      // Lane-mask boolean combinations come first. They are not unary
      // math, so the strict unary-math mapping below must not see them
      // (it only covers fabs/exp/log/sqrt).
      std::string name;
      if (const auto *op_node = call->op.as<OpNode>()) {
        name = op_node->name;
      }
      // The frontend infinity() sentinel is a compile-time +inf constant of
      // its dtype. Convert it to FloatImm here, before the unary-math lookup:
      // a negation or a broadcast around it then follows the ordinary
      // arithmetic/constant handling. Only expressions inside a converting
      // unit reach this point.
      if (name == "tl.infinity" || name == "tir.infinity") {
        return FloatImm(expr.dtype(), std::numeric_limits<double>::infinity());
      }
      if (const char *mask_op = pto_analysis::MaskLogicVmiOpName(name)) {
        const bool is_not = std::string_view(mask_op) == "vnot";
        ICHECK_EQ(call->args.size(), is_not ? 1U : 2U);
        // Convert each operand exactly once, then dispatch on the converted
        // shape. The call itself carries the spelling the frontend used
        // (tirx.bitwise_and / tir.And / ...), so rebuilding it keeps the
        // scalar form faithful instead of substituting our own node.
        PrimExpr a = ConvertExpr(call->args[0], pre);
        if (is_not) {
          return CombineNot(
              a,
              [&](const PrimExpr &x) {
                return Call(expr.dtype(), call->op, {x});
              },
              pre);
        }
        PrimExpr b = ConvertExpr(call->args[1], pre);
        return CombineBool(
            a, b,
            [&](const PrimExpr &x, const PrimExpr &y) {
              return Call(expr.dtype(), call->op, {x, y});
            },
            mask_op, pre);
      }
      // Unary math preserves the operand's lanes.
      auto call_op = call->op.as<Op>();
      ICHECK(call_op.has_value())
          << "[VectorizeParallelToPTO] internal error: non-Op call passed "
             "Verify: "
          << expr;
      PrimExpr a = ConvertExpr(call->args[0], pre);
      if (a.dtype().lanes() == 1) {
        return Call(expr.dtype(), call->op, {a});
      }
      const char *unary =
          pto_analysis::VectorUnaryVmiOpName(call_op.value()->name);
      ICHECK(unary != nullptr)
          << "[VectorizeParallelToPTO] internal error: call passed Verify "
             "without a VMI mapping: "
          << call_op.value()->name;
      return EmitBind(unary,
                      Call(VectorDType(expr.dtype().element_of(), lanes_),
                           VmiOp(unary), {a, active_mask_}),
                      pre);
    }
    if (const auto *cast = expr.as<CastNode>()) {
      // Convert the input exactly once, then plan from the explicit shape of
      // that converted input (the original Cast carries the element types).
      PrimExpr value = ConvertExpr(cast->value, pre);
      return EmitCast(cast, value, pre);
    }
    if (const auto *andn = expr.as<AndNode>()) {
      PrimExpr a = ConvertExpr(andn->a, pre);
      PrimExpr b = ConvertExpr(andn->b, pre);
      return CombineBool(
          a, b, [](const PrimExpr &x, const PrimExpr &y) { return And(x, y); },
          "vand", pre);
    }
    if (const auto *orn = expr.as<OrNode>()) {
      PrimExpr a = ConvertExpr(orn->a, pre);
      PrimExpr b = ConvertExpr(orn->b, pre);
      return CombineBool(
          a, b, [](const PrimExpr &x, const PrimExpr &y) { return Or(x, y); },
          "vor", pre);
    }
    if (const auto *notn = expr.as<NotNode>()) {
      PrimExpr a = ConvertExpr(notn->a, pre);
      return CombineNot(a, [](const PrimExpr &x) { return Not(x); }, pre);
    }
    if (const auto *sel = expr.as<SelectNode>()) {
      // Select has two lowerings. When the condition and both arms are
      // lane-uniform it stays a scalar Select (codegen emits pto.select), which
      // keeps scalar-only operations such as int8 multiply legal. Otherwise the
      // condition becomes a lane mask, scalar arms are broadcast, and it lowers
      // to one vsel.
      PrimExpr cond = ConvertExpr(sel->condition, pre);
      PrimExpr tval = ConvertExpr(sel->true_value, pre);
      PrimExpr fval = ConvertExpr(sel->false_value, pre);
      return EmitSelectValues(cond, tval, fval, pre);
    }
    if (const auto *minn = expr.as<MinNode>()) {
      // Strict mode uses ordered LT: ties and unordered comparisons select
      // the original right operand, preserving its NaN and signed-zero bits.
      return ConvertMinMax(minn->a, minn->b, "lt", pre);
    }
    if (const auto *maxn = expr.as<MaxNode>()) {
      return ConvertMinMax(maxn->a, maxn->b, "gt", pre);
    }
    PrimExpr rel_a;
    PrimExpr rel_b;
    if (const pto::RelationalKind *rel =
            pto::MatchRelational(expr, &rel_a, &rel_b)) {
      PrimExpr a = ConvertExpr(rel_a, pre);
      PrimExpr b = ConvertExpr(rel_b, pre);
      return EmitCompareValues(a, b, rel->cmp, pre);
    }
    LOG(FATAL) << "[VectorizeParallelToPTO] internal error: unsupported "
                  "expression passed Verify: "
               << expr->GetTypeKey();
  }

  PrimExpr EmitCast(const CastNode *cast, const PrimExpr &value,
                    Array<Stmt> *pre) {
    pto_analysis::CastContext context;
    if (value.dtype().lanes() == 1) {
      context.value_kind = pto_analysis::CastValueKind::kScalar;
      context.logical_lanes = 1;
    } else {
      ICHECK_EQ(value.dtype().lanes(), lanes_)
          << "[VectorizeParallelToPTO] internal error: Cast input has "
             "unexpected lanes "
          << value.dtype().lanes() << " (current VL " << lanes_ << ")";
      context.value_kind = pto_analysis::CastValueKind::kVectorVmi;
      context.logical_lanes = lanes_;
    }
    ICHECK_EQ(value.dtype().element_of(), cast->value.dtype())
        << "[VectorizeParallelToPTO] internal error: converted Cast input "
           "element type "
        << value.dtype().element_of() << " does not match the original "
        << cast->value.dtype();
    std::string plan_why;
    auto plan = pto_analysis::PlanValueCast(cast, context, &plan_why);
    ICHECK(plan.has_value())
        << "[VectorizeParallelToPTO] internal error: Cast passed Verify "
           "without a conversion plan: "
        << plan_why;
    if (const auto *scalar =
            std::get_if<pto_analysis::ScalarCastPlan>(&plan.value())) {
      ICHECK_EQ(value.dtype().lanes(), 1)
          << "[VectorizeParallelToPTO] internal error: scalar Cast plan "
             "for a vector input";
      if (scalar->action == pto_analysis::ScalarCastAction::kKeepInput) {
        return value;
      }
      // Rebuild the ordinary scalar Cast with the validated annotations and
      // the original span; the scalar lowering itself is unchanged.
      return Cast(cast->dtype, value, scalar->annotations, cast->span);
    }
    const auto &vector = std::get<pto_analysis::VectorCastPlan>(plan.value());
    PrimExpr current = value;
    for (const auto &step : vector.steps) {
      ICHECK_EQ(current.dtype().element_of(), step.from)
          << "[VectorizeParallelToPTO] internal error: Cast step expects "
          << step.from << ", got " << current.dtype().element_of();
      if (step.op == pto_analysis::VectorCastOp::kClampToInt8) {
        auto bound = [&](const char *op, int value) {
          return EmitBind(
              op,
              Call(current.dtype(), VmiOp(op),
                   {current, IntImm(step.from, value), active_mask_}),
              pre);
        };
        current = bound("vmaxs", -128);
        current = bound("vmins", 127);
        continue;
      }
      Map<String, ObjectRef> attrs;
      attrs.Set("to_dtype", StringImm(TvmDtypeName(step.to)));
      PrimExpr call;
      if (step.op == pto_analysis::VectorCastOp::kIntegerReinterpret) {
        call = Call(VectorDType(step.to, lanes_), VmiOp("vinterpret_cast"),
                    {current}, attrs);
      } else {
        if (!step.saturate.empty()) {
          attrs.Set("saturate", StringImm(step.saturate));
        }
        if (!step.rounding.empty()) {
          attrs.Set("rounding", StringImm(step.rounding));
        }
        call =
            Call(VectorDType(step.to, lanes_), VmiOp("vcvt"), {current}, attrs);
      }
      current = EmitBind("cast", call, pre);
    }
    // Zero steps is the proven identity; a final type check keeps every
    // multi-step chain honest (source convert once, dtype/VL continuous).
    ICHECK_EQ(current.dtype(), VectorDType(cast->dtype, lanes_))
        << "[VectorizeParallelToPTO] internal error: Cast plan ended at "
        << current.dtype() << ", expected " << VectorDType(cast->dtype, lanes_);
    return current;
  }

  // A bool with no lanes: a kernel parameter, a value read from a 1-element
  // buffer, or the result of scalar-only arithmetic. It is a valid scalar
  // Select condition; a mask consumer lifts it via ScalarBoolToMask.
  static bool IsScalarBool(const PrimExpr &e) {
    return e.dtype().is_bool() && e.dtype().lanes() == 1;
  }

  // Materialise a scalar bool as a lane mask that is either all-true or
  // all-false, which is exactly the semantics of applying one scalar
  // predicate to a whole vector. A VMI mask must be produced by
  // pto.vmi.create_mask, so the flag becomes the active-lane count: all lanes
  // when it is true, none when it is false. The mask therefore stays in the
  // VMI domain from the start, with no vector operand and no carrier dtype.
  PrimExpr ScalarBoolToMask(const PrimExpr &flag, Array<Stmt> *pre) {
    DataType mask_ty = DataType::Bool(static_cast<int>(lanes_));
    PrimExpr active = EmitBind(
        "pcount",
        Select(flag, IntImm(DataType::Int(32), static_cast<int>(lanes_)),
               IntImm(DataType::Int(32), 0)),
        pre);
    return EmitBind(
        "cmask",
        Call(mask_ty, VmiOp("create_mask"), {active},
             {{"size", IntImm(DataType::Int(32), static_cast<int>(lanes_))}}),
        pre);
  }

  // Boolean EQ/NE over lane masks (a mask with a scalar bool included):
  // vcmp/vcmps take vregs and the VMI element type set has no one-bit bool,
  // so build the truth table out of vand/vor/vnot instead.
  PrimExpr BoolCompareToMask(const PrimExpr &a, const PrimExpr &b,
                             const char *cmp, Array<Stmt> *pre) {
    DataType mask_ty = DataType::Bool(static_cast<int>(lanes_));
    PrimExpr am = AsLaneMask(a, pre);
    PrimExpr bm = AsLaneMask(b, pre);
    PrimExpr na = EmitBind("mnot", Call(mask_ty, VmiOp("vnot"), {am}), pre);
    PrimExpr nb = EmitBind("mnot", Call(mask_ty, VmiOp("vnot"), {bm}), pre);
    if (std::string(cmp) == "eq") {
      PrimExpr keep =
          EmitBind("vand", Call(mask_ty, VmiOp("vand"), {am, bm}), pre);
      PrimExpr drop =
          EmitBind("vand", Call(mask_ty, VmiOp("vand"), {na, nb}), pre);
      return EmitBind("vor", Call(mask_ty, VmiOp("vor"), {keep, drop}), pre);
    }
    PrimExpr left =
        EmitBind("vand", Call(mask_ty, VmiOp("vand"), {am, nb}), pre);
    PrimExpr right =
        EmitBind("vand", Call(mask_ty, VmiOp("vand"), {na, bm}), pre);
    return EmitBind("vor", Call(mask_ty, VmiOp("vor"), {left, right}), pre);
  }

  // Turn a value that may still be a scalar bool into a lane mask. Anything
  // that is already a lane vector (a real mask) passes through untouched.
  PrimExpr AsLaneMask(const PrimExpr &value, Array<Stmt> *pre) {
    if (value.dtype().lanes() > 1) {
      return value;
    }
    if (IsScalarBool(value)) {
      return ScalarBoolToMask(value, pre);
    }
    return value;
  }

  // One dispatch for every boolean combination, over operands that were each
  // converted exactly once. Verify admits the scalar domain, so a fully
  // lane-uniform combination must stay scalar.
  PrimExpr
  CombineBool(const PrimExpr &a, const PrimExpr &b,
              const std::function<PrimExpr(const PrimExpr &, const PrimExpr &)>
                  &scalar_form,
              const char *mask_op, Array<Stmt> *pre) {
    if (a.dtype().lanes() == 1 && b.dtype().lanes() == 1) {
      return scalar_form(a, b);
    }
    PrimExpr am = AsLaneMask(a, pre);
    PrimExpr bm = AsLaneMask(b, pre);
    DataType mask_ty = DataType::Bool(static_cast<int>(lanes_));
    ICHECK(am.dtype().lanes() > 1 && bm.dtype().lanes() > 1)
        << "[VectorizeParallelToPTO] " << mask_op
        << " expects lane masks (a non-bool scalar operand has no lane mask)";
    return EmitBind(mask_op, Call(mask_ty, VmiOp(mask_op), {am, bm}), pre);
  }

  // The unary counterpart of CombineBool (same scalar/mask rule).
  PrimExpr
  CombineNot(const PrimExpr &a,
             const std::function<PrimExpr(const PrimExpr &)> &scalar_form,
             Array<Stmt> *pre) {
    if (a.dtype().lanes() == 1) {
      return scalar_form(a);
    }
    PrimExpr am = AsLaneMask(a, pre);
    DataType mask_ty = DataType::Bool(static_cast<int>(lanes_));
    ICHECK(am.dtype().lanes() > 1)
        << "[VectorizeParallelToPTO] vnot expects a lane mask";
    return EmitBind("vnot", Call(mask_ty, VmiOp("vnot"), {am}), pre);
  }

  // The single compare dispatch over *already converted* operands. Every entry
  // point (an expression compare, a Select condition, a Min/Max) reaches it, so
  // the scalar/mask choice cannot diverge: two lane-uniform operands keep the
  // scalar relation, and only a lane-varying operand becomes vcmp/vcmps. The
  // vector form is seeded with the current active mask, so a compare inside a
  // branch only activates the lanes that branch executes.
  PrimExpr EmitCompareValues(const PrimExpr &a, const PrimExpr &b,
                             const char *cmp, Array<Stmt> *pre) {
    const pto::RelationalKind *kind = pto::RelationalByName(cmp);
    ICHECK(kind != nullptr)
        << "[VectorizeParallelToPTO] internal error: unknown cmp " << cmp;
    if (a.dtype().lanes() == 1 && b.dtype().lanes() == 1) {
      // Two lane-uniform operands: fold to the scalar bool with the shared
      // relational table's semantics. This is the domain Verify admitted, so a
      // uniform compare must not be promoted to a one-bit vector.
      return kind->fold(a, b);
    }
    // Boolean EQ/NE over masks (a mask with a scalar bool included):
    // vcmp/vcmps take vregs and the VMI element set has no one-bit bool, so
    // build the truth table out of vand/vor/vnot.
    if ((std::string(cmp) == "eq" || std::string(cmp) == "ne") &&
        a.dtype().is_bool() && b.dtype().is_bool()) {
      return BoolCompareToMask(a, b, cmp, pre);
    }
    DataType mask_ty = DataType::Bool(static_cast<int>(lanes_));
    const bool a_vec = a.dtype().lanes() > 1;
    const bool b_vec = b.dtype().lanes() > 1;
    if (a_vec && !b_vec) {
      return EmitBind(
          "vcmps",
          Call(mask_ty, VmiOp("vcmps"), {a, b, active_mask_, StringImm(cmp)}),
          pre);
    }
    PrimExpr lhs = a;
    if (!a_vec && b_vec) {
      lhs = BroadcastToLanes("brc", lhs, pre);
    }
    return EmitBind(
        "vcmp",
        Call(mask_ty, VmiOp("vcmp"), {lhs, b, active_mask_, StringImm(cmp)}),
        pre);
  }

  // The single value-select dispatch over already converted operands:
  // lane-uniform inputs keep a scalar Select (the codegen emits pto.select),
  // otherwise a scalar condition becomes an all-lanes mask (or none), scalar
  // arms are broadcast and the result is one vsel.
  PrimExpr EmitSelectValues(const PrimExpr &condition,
                            const PrimExpr &true_value,
                            const PrimExpr &false_value, Array<Stmt> *pre) {
    PrimExpr cond = condition;
    PrimExpr tval = true_value;
    PrimExpr fval = false_value;
    if (IsScalarBool(cond) && tval.dtype().lanes() == 1 &&
        fval.dtype().lanes() == 1) {
      // A vector consumer broadcasts this at the combination point.
      return Select(cond, tval, fval);
    }
    if (IsScalarBool(cond)) {
      cond = ScalarBoolToMask(cond, pre);
    }
    if (tval.dtype().lanes() == 1) {
      tval = BroadcastToLanes("brc", tval, pre);
    }
    if (fval.dtype().lanes() == 1) {
      fval = BroadcastToLanes("brc", fval, pre);
    }
    ICHECK(cond.dtype().lanes() > 1)
        << "[VectorizeParallelToPTO] internal error: Select condition has "
           "neither a scalar bool nor a lane mask: "
        << cond.dtype();
    ICHECK_EQ(tval.dtype(), fval.dtype())
        << "[VectorizeParallelToPTO] internal error: Select arms disagree: "
        << tval.dtype() << " vs " << fval.dtype();
    // A5 selects bytes directly. Use the same bit-preserving path for
    // FP8 expression arms and for masked writes to a local register.
    const DataType elem = tval.dtype().element_of();
    const bool fp8 = pto::IsSupportedFloat8(elem);
    if (fp8) {
      tval = ReinterpretVector(tval, DataType::UInt(8), pre);
      fval = ReinterpretVector(fval, DataType::UInt(8), pre);
    }
    auto selected = EmitBind(
        "vsel", Call(tval.dtype(), VmiOp("vsel"), {cond, tval, fval}), pre);
    return fp8 ? ReinterpretVector(selected, elem, pre) : selected;
  }

  // Strict floating-point Min/Max compares and selects the same operands.
  // Integers and relaxed floating-point Min/Max use direct instructions.
  // The comparison only produces a mask, so false lanes still select `b` and
  // the enclosing store mask decides which lanes are written; `active_mask_`
  // is not modified. A converted operand that is neither a Var nor a constant
  // (a compound scalar expression) is materialised through EmitBind first, so
  // the compare and the select cannot duplicate its computation.
  PrimExpr ConvertMinMax(const PrimExpr &lhs, const PrimExpr &rhs,
                         const char *cmp, Array<Stmt> *pre) {
    PrimExpr a = ConvertExpr(lhs, pre);
    if (!IsReusableOperand(a)) {
      a = EmitBind("minmax_a", a, pre);
    }
    PrimExpr b = ConvertExpr(rhs, pre);
    if (!IsReusableOperand(b)) {
      b = EmitBind("minmax_b", b, pre);
    }
    const bool a_vec = a.dtype().lanes() > 1;
    const bool b_vec = b.dtype().lanes() > 1;
    const bool is_min = std::string_view(cmp) == "lt";
    if (a.dtype().is_int() || a.dtype().is_uint() || relaxed_minmax_) {
      if (!a_vec && !b_vec) {
        return is_min ? PrimExpr(Min(a, b)) : PrimExpr(Max(a, b));
      }
      if (!a_vec) {
        std::swap(a, b);
      }
      const bool scalar_rhs = b.dtype().lanes() == 1;
      const std::string op = is_min ? (scalar_rhs ? "vmins" : "vmin")
                                    : (scalar_rhs ? "vmaxs" : "vmax");
      return EmitBind(op, Call(a.dtype(), VmiOp(op), {a, b, active_mask_}),
                      pre);
    }
    PrimExpr choice = EmitCompareValues(a, b, cmp, pre);
    return EmitSelectValues(choice, a, b, pre);
  }

  static bool IsReusableOperand(const PrimExpr &e) {
    return e.as<VarNode>() != nullptr || e.as<IntImmNode>() != nullptr ||
           e.as<FloatImmNode>() != nullptr;
  }

  PrimExpr ReinterpretVector(const PrimExpr &value, DataType dtype,
                             Array<Stmt> *pre) {
    return EmitBind("reinterpret",
                    Call(VectorDType(dtype, lanes_), VmiOp("vinterpret_cast"),
                         {value},
                         {{"to_dtype", StringImm(TvmDtypeName(dtype))}}),
                    pre);
  }

  PrimExpr ConvertBitOp(const Call &call, pto_analysis::PtoBitOp op,
                        Array<Stmt> *pre) {
    using pto_analysis::PtoBitOp;
    PrimExpr value = ConvertExpr(call->args[0], pre);
    const bool vector = value.dtype().lanes() > 1;
    const DataType dtype = call->dtype;
    if (op == PtoBitOp::kReinterpret) {
      if (dtype == call->args[0].dtype()) {
        return value;
      }
      if (!vector) {
        return Call(dtype, call->op, {value}, call->span);
      }
      return ReinterpretVector(value, dtype, pre);
    }
    if (op == PtoBitOp::kNot) {
      if (!vector) {
        return Call(dtype, call->op, {value}, call->span);
      }
      return EmitBind("vnot",
                      Call(VectorDType(dtype, lanes_), VmiOp("vnot"),
                           {value, active_mask_}),
                      pre);
    }
    PrimExpr rhs = ConvertExpr(call->args[1], pre);
    const bool rhs_vector = rhs.dtype().lanes() > 1;
    if (!vector && !rhs_vector) {
      return Call(dtype, call->op, {value, rhs}, call->span);
    }
    if (op == PtoBitOp::kXor) {
      return EmitBinary(value, rhs, "vxor", pre);
    }
    if (op == PtoBitOp::kAnd || op == PtoBitOp::kOr) {
      return EmitBinary(value, rhs, op == PtoBitOp::kAnd ? "vand" : "vor", pre);
    }
    if (rhs_vector) {
      return EmitBinary(value, rhs,
                        op == PtoBitOp::kShiftLeft ? "vshl" : "vshr", pre);
    }
    const char *name = op == PtoBitOp::kShiftLeft ? "vshls" : "vshrs";
    return EmitBind(name,
                    Call(VectorDType(dtype, lanes_), VmiOp(name),
                         {value, cast(DataType::Int(16), rhs), active_mask_}),
                    pre);
  }

  PrimExpr ConvertFloor(const PrimExpr &lhs, const PrimExpr &rhs, bool is_mod,
                        Array<Stmt> *pre) {
    PrimExpr a = ConvertExpr(lhs, pre);
    PrimExpr b = ConvertExpr(rhs, pre);
    if (a.dtype().is_scalar() && b.dtype().is_scalar()) {
      if (!is_mod) {
        return floordiv(a, b);
      }
      // Match the Ascend SIMD FloorMod result for a runtime zero divisor.
      DataType dtype = a.dtype();
      PrimExpr all_ones =
          dtype.is_uint() ? max_value(dtype) : make_const(dtype, -1);
      return if_then_else(b == make_zero(dtype), all_ones, floormod(a, b));
    }
    int shift = 0;
    if (is_const_power_of_two_integer(b, &shift)) {
      if (is_mod) {
        return EmitBinary(
            a, make_const(a.dtype().element_of(), (int64_t{1} << shift) - 1),
            "vand", pre);
      }
      return EmitBind("floordiv",
                      Call(a.dtype(), VmiOp("vshrs"),
                           {a, IntImm(DataType::Int(16), shift), active_mask_}),
                      pre);
    }
    Var result = Downcast<Var>(
        EmitBinary(a, b, is_mod ? "vfloormod" : "vfloordiv", pre));
    TrackFloorResult(lhs, rhs, result);
    return result;
  }

  PrimExpr ConvertBinary(const PrimExpr &lhs, const PrimExpr &rhs,
                         const std::string &vmi_name, Array<Stmt> *pre) {
    PrimExpr a = ConvertExpr(lhs, pre);
    PrimExpr b = ConvertExpr(rhs, pre);
    bool a_vec = a.dtype().lanes() > 1;
    bool b_vec = b.dtype().lanes() > 1;
    if (!a_vec && !b_vec) {
      // Lane-uniform folds stay scalar with the TIR semantics of the node.
      if (vmi_name == "vadd") {
        return a + b;
      }
      if (vmi_name == "vsub") {
        return a - b;
      }
      if (vmi_name == "vmul") {
        return a * b;
      }
      if (vmi_name == "vdiv") {
        return div(a, b);
      }
      ICHECK(false) << "[VectorizeParallelToPTO] internal error: unknown "
                       "binary op "
                    << vmi_name;
    }
    return EmitBinary(a, b, vmi_name, pre);
  }

  PrimExpr EmitBinary(PrimExpr a, PrimExpr b, const std::string &vmi_name,
                      Array<Stmt> *pre) {
    const bool a_vec = a.dtype().lanes() > 1;
    const bool b_vec = b.dtype().lanes() > 1;
    if (a_vec && !b_vec) {
      b = BroadcastToLanes("brc", b, pre);
    } else if (!a_vec && b_vec) {
      a = BroadcastToLanes("brc", a, pre);
    }
    return EmitBind(vmi_name,
                    Call(VectorDType(a.dtype().element_of(), lanes_),
                         VmiOp(vmi_name), {a, b, active_mask_}),
                    pre);
  }

  // TVM dtype name identical to Python str(dtype) (vmi.py ABI):
  // float32 -> "float32", bfloat16 -> "bfloat16", int8 -> "int8", ...
  static std::string TvmDtypeName(DataType dtype) {
    std::ostringstream os;
    if (dtype.is_bfloat16()) {
      return "bfloat16";
    }
    // The FP8 spellings the PTO dtype parser recognizes; both are the TIR
    // dtype names, not the PTO target names.
    if (dtype.is_float8_e4m3fn()) {
      return "float8_e4m3fn";
    }
    if (dtype.is_float8_e5m2()) {
      return "float8_e5m2";
    }
    if (dtype.is_float()) {
      os << "float" << dtype.bits();
    } else if (dtype.is_int()) {
      os << "int" << dtype.bits();
    } else if (dtype.is_uint()) {
      os << "uint" << dtype.bits();
    } else if (dtype.is_bool()) {
      return "bool";
    } else {
      os << dtype;
    }
    return os.str();
  }

  // A5 can lose the sign of BF16 zero when folding two floating broadcasts.
  // It also cannot broadcast a scalar bitcast of a computed integer. In
  // both cases keep the integer bits until after the broadcast.
  Optional<PrimExpr> BroadcastBits(const PrimExpr &value) const {
    DataType dtype = value.dtype();
    if (!dtype.is_scalar() || !pto::IsFloatFamily(dtype))
      return std::nullopt;
    if (const auto *imm = value.as<FloatImmNode>()) {
      if (dtype.is_bfloat16() && imm->value == 0.0)
        return IntImm(DataType::Int(16), std::signbit(imm->value) ? -32768 : 0);
    }
    if (const auto *call = value.as<CallNode>()) {
      if (call->op.same_as(builtin::reinterpret()) && call->args.size() == 1 &&
          call->annotations.empty()) {
        DataType from = call->args[0].dtype();
        if (from.is_scalar() && (from.is_int() || from.is_uint()) &&
            from.bits() == dtype.bits())
          return call->args[0];
      }
    }
    if (const auto *var = value.as<VarNode>())
      return saved_bits_.Get(GetRef<Var>(var));
    if (const auto *load = value.as<BufferLoadNode>()) {
      // A scalar slot can be reassigned. Read its current bits at the use
      // instead of replaying a previous store's right-hand side.
      if (bit_slots_.count(load->buffer->data.get()))
        return reinterpret(DataType::Int(dtype.bits()), value);
    }
    return std::nullopt;
  }

  // Broadcast a lane-uniform scalar to the current lane count (vbrc).
  PrimExpr BroadcastToLanes(const char *tag, const PrimExpr &scalar,
                            Array<Stmt> *pre) {
    if (auto bits = BroadcastBits(scalar)) {
      PrimExpr raw = BroadcastToLanes(tag, bits.value(), pre);
      return ReinterpretVector(raw, scalar.dtype(), pre);
    }
    if (pto::IsSupportedFloat8(scalar.dtype())) {
      // PTODSL has no scalar FP8 constructor or FP8 vbrc. A folded
      // literal can use the regular FP32 broadcast and vector cast plan.
      const auto *literal = scalar.as<FloatImmNode>();
      ICHECK(literal) << "Verify must reject runtime FP8 broadcasts";
      FloatImm fp32(DataType::Float(32), literal->value);
      Cast cast(scalar.dtype(), fp32);
      return EmitCast(cast.get(), BroadcastToLanes(tag, fp32, pre), pre);
    }
    return EmitBind(
        tag,
        Call(VectorDType(scalar.dtype(), lanes_), VmiOp("vbrc"), {scalar},
             {{"size", IntImm(DataType::Int(32), static_cast<int>(lanes_))}}),
        pre);
  }

  Var EmitBind(const std::string &name, const PrimExpr &value,
               Array<Stmt> *pre) {
    Var result(name + "_" + std::to_string(tmp_counter_++), value.dtype());
    pre->push_back(Bind(result, value));
    return result;
  }

  pto::ParallelStorageQuery storage_;
  Map<Var, Buffer> promoted_;
  Map<Var, PrimExpr> saved_bits_;
  std::set<const VarNode *> bit_slots_;
  arith::Analyzer analyzer_;
  std::unordered_map<For, pto_analysis::PtoInverseMapping, ObjectPtrHash,
                     ObjectPtrEqual>
      unit_mappings_;
  Var shared_mask_; // one full mask per VF, shared by all units

  // Per-unit state.
  Var loop_var_;
  Var chunk_var_;      // real emitted loop var (q)
  Var chunk_analysis_; // analysis placeholder from the inverse mapping
  Var lane_var_;       // analysis placeholder; never escapes
  PrimExpr lane_indexed_expr_;
  /*! The complete inverse mapping of the unit being converted
   * (2D fields included), consumed by CurrentMapping(). */
  pto_analysis::PtoInverseMapping unit_mapping_;
  int64_t lanes_ = 0;
  int64_t nchunks_ = 0;
  Var mask_var_;
  /*! The mask of the statement region currently being converted: the unit's
   * root chunk/tail mask, narrowed by every enclosing lane-varying
   * conditional. Restored on every branch/shell exit. */
  Var active_mask_;
  /*! Per-unit scalar buffer holding `remaining` for a non-divisible
   * extent (invalid for divisible units). */
  tirx::Buffer remaining_buffer_{};
  bool relaxed_minmax_ = true;
  int tmp_counter_ = 0;
  Map<Var, PrimExpr> bind_env_; // analysis env: original var -> def expr
  Map<Var, Var> value_map_;     // value env: original var -> converted var
  std::vector<Buffer> active_allocations_;
  FloorDivModState floor_;
};

} // namespace

namespace transform {

tvm::transform::Pass VectorizeParallelToPTO() {
  auto pass_func = [](PrimFunc f, const IRModule &m,
                      const tvm::transform::PassContext &ctx) {
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.defined() || !TargetIsPTO(target.value())) {
      return f;
    }
    const bool relaxed_minmax =
        ctx->GetConfig<Bool>("tl.pto.relaxed_minmax", Bool(true)).value();
    return VectorizeParallelToPTOImpl::Substitute(std::move(f), relaxed_minmax);
  };
  return tvm::tirx::transform::CreatePrimFuncPass(
      pass_func, 0, "tl.VectorizeParallelToPTO", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.VectorizeParallelToPTO",
                        VectorizeParallelToPTO);
}

} // namespace transform

} // namespace tl
} // namespace tvm

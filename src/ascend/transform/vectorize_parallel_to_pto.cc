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
 *   3. classify every access via the shared MemoryAccess analysis
 *      (continuous -> vload/vstore via tl.access_ptr(start, L, rw);
 *      lane-uniform -> scalar BufferLoad with lane bound to 0, or
 *      vload(size=1) for FP8 and single-element VMI consumers);
 *   4. convert the structured source statements recursively: If becomes
 *      either a scalar IfThenElse (scalar condition) or a pair of branch
 *      masks derived from the current active mask, and Serial is copied
 *      through as a scalar shell with only its body converted;
 *   5. convert values using dtype and one-lane register provenance;
 *      every VMI with a return value is bound through EmitBind before use;
 *   6. delete the consumed layout annotation, keep the SIMD_VF block
 *      annotations, and leave no unconverted Parallel behind.
 *
 * Mask model. The converter tracks SSA references to runtime VMI masks; no
 * runtime mask stack is emitted. The unit's chunk/tail root mask is
 * mask_var_ (`shared_mask_` when the extent is divisible, a per-chunk
 * create_mask(remaining) otherwise). Every statement region has an active
 * mask (`active_mask_`), initialized to the root mask and narrowed at each
 * mask-valued conditional, including a runtime float comparison:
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
 * A point float load reads only one element. A point result can use an
 * unmasked point store unless a surrounding lane mask guards the write.
 * Other non-divisible extents emit a tail chunk whose vload reads the full L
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
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "parallel_to_pto_utils.h"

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
    if (op->name_hint != "SIMD_VF" || in_region_) {
      return StmtExprMutator::VisitStmt_(op);
    }
    // Shared region scan: the same implementation Verify uses, so
    // skip/reject/convert decisions cannot drift apart.
    const Stmt &region = op->body;
    pto_analysis::PtoRegionScan scan = pto_analysis::ScanPtoRegion(region);
    if (!scan.NeedsConversion()) {
      // Pure hand-written VMI region (possibly with control flow): skipped
      // by both passes; no lanes annotation needed.
      return StmtExprMutator::VisitStmt_(op);
    }
    ICHECK(!scan.has_unsupported_wrapper)
        << "[VectorizeParallelToPTO] internal error: unsupported wrapper "
           "structure passed Verify: "
        << scan.issue;
    in_region_ = true;
    lanes_ = op->annotations.at("tl.simdvf_lanes").as<IntImmNode>()->value;
    point_values_.clear();
    point_mask_ = std::nullopt;

    // Compute each inverse once for both mask planning and conversion.
    bool any_divisible = false;
    for (const For &unit : scan.units) {
      auto mapping = pto_analysis::InvertPtoLaneLayout(unit);
      any_divisible |= mapping.tail_lanes == 0;
      unit_mappings_.emplace(unit, std::move(mapping));
    }

    // The generated mask binds are already VMI. Only visit source statements.
    if (any_divisible)
      shared_mask_ = Var("mask", DataType::Bool(static_cast<int>(lanes_)));
    Stmt new_body = VisitStmt(region);
    Array<Stmt> masks;
    if (any_divisible) {
      IntImm size(DataType::Int(32), lanes_);
      masks.push_back(
          Bind(shared_mask_, Call(shared_mask_.dtype(), VmiOp("create_mask"),
                                  {size}, {{"size", size}})));
    }
    if (point_mask_.has_value())
      masks.push_back(
          Bind(*point_mask_, Call(DataType::Bool(), VmiOp("create_mask"),
                                  {Integer(1)}, {{"size", Integer(1)}})));
    // VPTO requires mask definitions inside the vecscope.
    if (!masks.empty()) {
      if (const auto *scope = new_body.as<AttrStmtNode>();
          scope && scope->attr_key == "tl.simdvf_scope")
        new_body = AttrStmt(scope->node, scope->attr_key, scope->value,
                            SeqStmt::Flatten(masks, scope->body));
      else
        new_body = SeqStmt::Flatten(masks, new_body);
    }
    in_region_ = false;
    unit_mappings_.clear();
    SBlock block = GetRef<SBlock>(op);
    block.CopyOnWrite()->body = std::move(new_body);
    return block;
  }

  // Ordinary scalar and one-lane register values have identical TIR dtypes.
  // Keep SSA provenance at each definition, including Bind aliases.
  bool IsPoint(const PrimExpr &value) const {
    auto var = value.as<VarNode>();
    return var && point_values_.count(GetRef<Var>(var));
  }

  Var PointMask() {
    if (!point_mask_.has_value())
      point_mask_ = Var("point_mask", DataType::Bool());
    return *point_mask_;
  }

  PrimExpr ToPoint(const PrimExpr &value, Array<Stmt> *pre) {
    if (IsPoint(value))
      return value;
    ICHECK(value.dtype().is_scalar());
    if (const auto *load = value.as<BufferLoadNode>();
        load && !load->predicate.defined() &&
        pto::UsePointLoad(load->buffer,
                          in_unit_ ? unit_mapping_.logical_extent : 1))
      return PointLoad(load->buffer, load->indices, pre);
    return EmitBind(
        "point",
        Call(value.dtype(), VmiOp("vbrc"), {value}, {{"size", Integer(1)}}),
        pre);
  }

  PrimExpr PointLoad(const Buffer &buffer, const Array<PrimExpr> &indices,
                     Array<Stmt> *pre) {
    PrimExpr ptr = Call(DataType::Handle(), tl::access_ptr(),
                        {BufferLoad(buffer, indices), Integer(1), Integer(1)});
    return EmitBind("point_load",
                    Call(buffer->dtype, VmiOp("vload"), {ptr, Integer(0)},
                         {{"size", Integer(1)}}),
                    pre);
  }

  Stmt PointStore(const Buffer &buffer, const Array<PrimExpr> &indices,
                  const PrimExpr &value) {
    auto ptr = Call(DataType::Handle(), tl::access_ptr(),
                    {BufferLoad(buffer, indices), Integer(1), Integer(2)});
    return Evaluate(
        Call(DataType::Void(), VmiOp("vstore"), {value, ptr, Integer(0)}));
  }

  // Region-level expressions are visited at the original statement, so a
  // guarded UB read is never hoisted past its scalar guard.
  Stmt VisitStmt_(const BindNode *op) final {
    if (!in_region_ || pto::IsExplicitSIMDCall(op->value))
      return StmtExprMutator::VisitStmt_(op);
    Array<Stmt> pre;
    PrimExpr value = ConvertExpr(op->value, &pre);
    if (IsPoint(value))
      point_values_.insert(op->var);
    return SeqStmt::Flatten(pre, Bind(op->var, value));
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    if (!in_region_ || op->predicate.defined())
      return StmtExprMutator::VisitStmt_(op);
    Array<Stmt> pre;
    PrimExpr value = ConvertExpr(op->value, &pre);
    if (!region_mask_.has_value()) {
      if (IsPoint(value))
        return SeqStmt::Flatten(pre,
                                PointStore(op->buffer, op->indices, value));
      return SeqStmt::Flatten(pre, BufferStore(op->buffer, value, op->indices));
    }
    // A three-argument point store is unconditional. Under Mask1 use a
    // masked store only at a proven block boundary. For other addresses
    // the scalar pointer carries the whole displacement (including high bits).
    value = ToPoint(value, &pre);
    auto ptr =
        Call(DataType::Handle(), tl::access_ptr(),
             {BufferLoad(op->buffer, op->indices), Integer(1), Integer(2)});
    int bits = op->buffer->dtype.bits();
    auto index = op->buffer->ElemOffset(op->indices)[0];
    PrimExpr write;
    if (analyzer_.CanProveEqual(floormod(index, 256 / bits), 0)) {
      write = Call(DataType::Void(), VmiOp("vstore"),
                   {value, ptr, Integer(0), *region_mask_});
    } else {
      auto zero =
          ToPoint(make_zero(DataType::UInt(bits == 32 ? 32 : 16)), &pre);
      write = Call(DataType::Void(), VmiOp("vscatter"),
                   {value, ptr, Integer(0), zero, *region_mask_});
    }
    return SeqStmt::Flatten(pre, Evaluate(write));
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    if (!in_region_ || pto::IsExplicitSIMDCall(op->value))
      return StmtExprMutator::VisitStmt_(op);
    Array<Stmt> pre;
    auto value = ConvertExpr(op->value, &pre);
    return SeqStmt::Flatten(pre, Evaluate(value));
  }

  Stmt VisitStmt_(const IfThenElseNode *op) final {
    if (!in_region_)
      return StmtExprMutator::VisitStmt_(op);
    Array<Stmt> pre;
    auto cond = ConvertExpr(op->condition, &pre);
    if (IsScalarBool(cond)) {
      Stmt yes = VisitStmt(op->then_case);
      Optional<Stmt> no;
      if (op->else_case.defined())
        no = VisitStmt(op->else_case.value());
      return SeqStmt::Flatten(pre, IfThenElse(cond, yes, no));
    }
    // Snapshot both predicates before either arm writes. Keep the condition
    // at width one across units, then expand under each unit's own root mask.
    auto parent = region_mask_;
    Var root = parent.has_value() ? *parent : PointMask();
    auto intersect = [&](PrimExpr predicate) {
      return EmitBind("point_branch",
                      Call(DataType::Bool(), VmiOp("vand"), {root, predicate}),
                      &pre);
    };
    Var yes = intersect(cond);
    Var no;
    if (op->else_case.defined())
      no = intersect(EmitBind(
          "point_not", Call(DataType::Bool(), VmiOp("vnot"), {cond}), &pre));
    region_mask_ = yes;
    pre.push_back(VisitStmt(op->then_case));
    if (op->else_case.defined()) {
      region_mask_ = no;
      pre.push_back(VisitStmt(op->else_case.value()));
    }
    region_mask_ = parent;
    return SeqStmt::Flatten(pre);
  }

  Stmt VisitStmt_(const AllocBufferNode *op) final {
    active_allocations_.push_back(op->buffer);
    return GetRef<Stmt>(op);
  }

  Stmt VisitStmt_(const ForNode *op) final {
    if (in_region_ && op->kind == ForKind::kParallel &&
        pto::UsesExplicitSIMD(op->body))
      return GetRef<Stmt>(op);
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
    // Start each unit with its root mask and any outer predicate. A
    // lane-varying conditional narrows it for its own arms only; statements
    // after the conditional (and statements in a serial shell) keep the
    // surrounding active mask.
    active_mask_ = mask_var_;

    in_unit_ = true;
    // Convert the unit body statements in order. For a 2D unit this is
    // the innermost compute body; the outer (kept) coordinate is
    // re-emitted as a serial loop around the chunk loop.
    Array<Stmt> unit_stmts;
    if (region_mask_.has_value())
      active_mask_ = Downcast<Var>(ExpandPredicate(*region_mask_, &unit_stmts));
    ConvertBody(inner != nullptr ? static_cast<const Stmt &>(inner->body)
                                 : static_cast<const Stmt &>(loop->body),
                &unit_stmts);

    in_unit_ = false;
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

  // Materialize the chunk base. Keep the lazy condition intact and expose
  // any common alignment factor to both the final UB check and PTOAS.
  PrimExpr BindChunkToQ(const PrimExpr &expr, int store_bits = 0) {
    class Replacer : public ExprMutator {
    public:
      Replacer(const VarNode *from, const Var &to, arith::Analyzer *analyzer,
               int store_bits)
          : from_(from), to_(to), analyzer_(analyzer), store_bits_(store_bits) {
      }

      PrimExpr VisitExpr_(const VarNode *op) final {
        if (op == from_) {
          return to_;
        }
        return ffi::GetRef<PrimExpr>(op);
      }

      PrimExpr VisitExpr_(const CallNode *op) final {
        auto call = Downcast<Call>(ExprMutator::VisitExpr_(op));
        if (!op->op.same_as(builtin::if_then_else()) || !op->dtype.is_int() ||
            op->dtype.bits() < 32)
          return call;

        auto a = call->args[1], b = call->args[2];
        // e.g. (p ? (8 // k) * 8 : 0) -> (p ? 8 // k : 0) * 8.
        // Neither arm is speculated. The physical base and any remaining
        // offsets still have to pass the final alignment check.
        int factor = 1;
        if (store_bits_) {
          auto scale = IntImm(op->dtype, 32 * 8 / store_bits_);
          if (analyzer_->CanProveEqual(floormod(a, scale), 0) &&
              analyzer_->CanProveEqual(floormod(b, scale), 0)) {
            factor = scale->value;
            a = analyzer_->Simplify(floordiv(a, scale));
            b = analyzer_->Simplify(floordiv(b, scale));
          }
        }
        // FlattenBuffer may widen the whole address to int64. A VF cannot
        // divide at that width. Extend the *results* of the guarded arms
        // and preserve the original type of surrounding index arithmetic.
        auto divides = [](const PrimExpr &e) {
          return e.as<FloorDivNode>() || e.as<FloorModNode>() ||
                 e.as<DivNode>() || e.as<ModNode>();
        };
        if (op->dtype == DataType::Int(32) && (divides(a) || divides(b))) {
          a = cast(DataType::Int(64), a);
          b = cast(DataType::Int(64), b);
        }
        return cast(op->dtype, if_then_else(call->args[0], a, b)) * factor;
      }

    private:
      const VarNode *from_;
      Var to_;
      arith::Analyzer *analyzer_;
      int store_bits_;
    };
    return Replacer(chunk_analysis_.get(), chunk_var_, &analyzer_,
                    store_bits)(expr);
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
      if (IsPoint(value))
        point_values_.insert(new_var);
      out->push_back(Bind(new_var, value));
      return;
    }
    if (const auto *store = body.as<BufferStoreNode>()) {
      // Verify admits only absent or expression-local constant-true predicates.
      // The access is unconditional within the current branch's active mask.
      Array<Stmt> pre;
      PrimExpr value = ConvertExpr(store->value, &pre);
      const bool single = unit_mapping_.logical_extent == 1;
      auto indices = store->indices;
      if (single && !unit_mapping_.is_2d) {
        // Verify permits a scalar Bind as a point destination. Reference
        // the converted SSA value even if its source has since changed.
        indices = tirx::Substitute(
            indices, [&](const Var &var) -> Optional<PrimExpr> {
              auto bound = value_map_.Get(var);
              if (bound && bound.value().dtype().is_scalar() &&
                  !IsPoint(bound.value()))
                return bound.value();
              return std::nullopt;
            });
      }
      auto access = pto_analysis::AnalyzeBufferAccess(
          store->buffer, indices, /*is_write=*/true, loop_var_,
          CurrentMapping(), &analyzer_, bind_env_);
      Array<PrimExpr> start_idx;
      const int bits = store->buffer->dtype.bits();
      for (const auto &idx : access.start_indices)
        start_idx.push_back(
            analyzer_.Simplify(BindChunkToQ(SubstituteLaneZero(idx), bits)));
      InvalidateFloorReads(store->buffer->data);
      // A scalar If still guards a point store. Under a vector branch only
      // the current lane mask can suppress it, even for Parallel(1).
      if (single && value.as<BufferLoadNode>() &&
          pto::IsPointFloat(value.dtype()))
        value = ToPoint(value, &pre);
      if (single && active_mask_.same_as(mask_var_) && IsPoint(value)) {
        out->push_back(
            SeqStmt::Flatten(pre, PointStore(store->buffer, start_idx, value)));
        return;
      }
      if (value.dtype().lanes() == 1)
        value = BroadcastToLanes("vbrc_val", value, &pre);
      Stmt write;
      // Ordinary masked stores require 32-byte alignment. Parallel(1)
      // has a single chunk, hence q == 0 even for a dynamic point address.
      if (single && !analyzer_.CanProveEqual(
                        floormod(access.start_offset, 32 * 8 / bits), 0)) {
        Array<PrimExpr> origin;
        for (const auto &idx : start_idx)
          origin.push_back(make_zero(idx.dtype()));
        PrimExpr ptr =
            Call(DataType::Handle(), tl::access_ptr(),
                 {BufferLoad(store->buffer, origin), Integer(1), Integer(2)});
        PrimExpr offset = analyzer_.Simplify(
            pto::SubstituteVar(access.start_offset, chunk_analysis_.get(),
                               make_zero(chunk_analysis_.dtype())) -
            store->buffer->ElemOffset(origin)[0]);
        // For B8/B16 the index register is only 16 bits. Leave high bits in
        // the scalar base so a large point address cannot silently wrap.
        PrimExpr base = make_zero(offset.dtype());
        const int index_bits = bits == 32 ? 32 : 16;
        if (offset.dtype().bits() > index_bits) {
          const auto window = IntImm(offset.dtype(), int64_t{1} << index_bits);
          base = analyzer_.Simplify(floordiv(offset, window) * window);
          offset = analyzer_.Simplify(floormod(offset, window));
        }
        PrimExpr offsets = BroadcastToLanes(
            "point_offset", cast(DataType::UInt(index_bits), offset), &pre);
        write = Evaluate(Call(DataType::Void(), VmiOp("vscatter"),
                              {value, ptr, base, offsets, active_mask_}));
      } else {
        PrimExpr ptr = Call(DataType::Handle(), tl::access_ptr(),
                            {BufferLoad(store->buffer, start_idx),
                             Integer(single ? 1 : lanes_), Integer(2)});
        write = Evaluate(Call(DataType::Void(), VmiOp("vstore"),
                              {value, ptr, Integer(0), active_mask_}));
      }
      for (const auto &s : pre)
        out->push_back(s);
      out->push_back(write);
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
    // Only an immediate comparison may use the active mask directly.
    // A saved predicate must retain its definition even if lane 0 is off.
    PrimExpr cond = ConvertExpr(node->condition, &pre, /*branch=*/true);
    if (IsPoint(cond))
      cond = ExpandPredicate(cond, &pre);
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
  PrimExpr ConvertExpr(const PrimExpr &expr, Array<Stmt> *pre,
                       bool branch = false) {
    if (const auto *load = expr.as<BufferLoadNode>()) {
      if (!in_unit_) {
        if (pto::IsSupportedFloat8(load->dtype))
          return PointLoad(load->buffer, load->indices, pre);
        return expr;
      }
      auto access = pto_analysis::AnalyzeBufferAccess(
          load->buffer, load->indices, /*is_write=*/false, loop_var_,
          CurrentMapping(), &analyzer_, bind_env_);
      if (pto::UsePointLoad(load->buffer, unit_mapping_.logical_extent)) {
        Array<PrimExpr> start;
        for (const auto &idx : access.start_indices)
          start.push_back(
              analyzer_.Simplify(BindChunkToQ(SubstituteLaneZero(idx))));
        return BufferLoad(load->buffer, start);
      }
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
      if (pto::IsSupportedFloat8(load->dtype))
        return PointLoad(load->buffer, indices, pre);
      return EmitBind("sload", BufferLoad(load->buffer, indices), pre);
    }
    if (const auto *var = expr.as<VarNode>()) {
      if (!in_unit_)
        return expr;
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
      if (call->op.same_as(builtin::if_then_else()))
        return ConvertLazyChoice(value, pre);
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
      if (a.dtype().lanes() == 1 && !pto::IsFloatFamily(a.dtype()))
        return Call(expr.dtype(), call->op, {a});
      const char *unary =
          pto_analysis::VectorUnaryVmiOpName(call_op.value()->name);
      ICHECK(unary != nullptr)
          << "[VectorizeParallelToPTO] internal error: call passed Verify "
             "without a VMI mapping: "
          << call_op.value()->name;
      if (a.dtype().lanes() == 1) {
        PrimExpr input = ToPoint(a, pre);
        return EmitBind(
            unary, Call(expr.dtype(), VmiOp(unary), {input, PointMask()}), pre);
      }
      return EmitBind(unary,
                      Call(VectorDType(expr.dtype().element_of(), lanes_),
                           VmiOp(unary), {a, active_mask_}),
                      pre);
    }
    if (const auto *cast = expr.as<CastNode>()) {
      return EmitCast(cast, ConvertExpr(cast->value, pre), pre);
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
      return EmitCompareValues(a, b, rel->cmp, pre, branch);
    }
    LOG(FATAL) << "[VectorizeParallelToPTO] internal error: unsupported "
                  "expression passed Verify: "
               << expr->GetTypeKey();
  }

  // Keep loads, division and width promotion inside their own lazy arm.
  // The PTODSL code generator emits Let chains inside the selected callback.
  PrimExpr ConvertLazyChoice(const Call &call, Array<Stmt> *pre) {
    auto cond = ConvertExpr(call->args[0], pre);
    Array<Stmt> then_defs, else_defs;
    auto yes = ConvertExpr(call->args[1], &then_defs);
    auto no = ConvertExpr(call->args[2], &else_defs);
    const bool wide = !yes.dtype().is_scalar() || !no.dtype().is_scalar();
    const bool point = !wide && (IsPoint(yes) || IsPoint(no) ||
                                 pto::IsPointFloat(call.dtype()));
    auto arm = [&](PrimExpr result, Array<Stmt> *defs) {
      if (result.dtype().is_bool() && (wide || point))
        result = AsMask(result, wide ? lanes_ : 1, defs);
      else if (wide && result.dtype().is_scalar())
        result = BroadcastToLanes("choice_brc", result, defs);
      else if (point)
        result = ToPoint(result, defs);
      for (size_t i = defs->size(); i > 0; --i) {
        auto bind = Downcast<Bind>((*defs)[i - 1]);
        result = Let(bind->var, bind->value, result);
      }
      return result;
    };
    yes = arm(yes, &then_defs);
    no = arm(no, &else_defs);
    auto result =
        EmitBind("choice", Call(yes.dtype(), call->op, {cond, yes, no}), pre);
    if (point)
      point_values_.insert(result);
    return result;
  }

  PrimExpr EmitCast(const CastNode *cast, PrimExpr value, Array<Stmt> *pre) {
    if (value.dtype().is_bool() && !cast->dtype.is_bool())
      return EmitSelectValues(value, make_const(cast->dtype, 1),
                              make_zero(cast->dtype), pre);
    const auto input =
        IsPoint(value) ? pto::LaneUse::kOneLane
                       : (value.dtype().is_scalar() ? pto::LaneUse::kUniform
                                                    : pto::LaneUse::kVarying);
    auto context = pto::GetCastContext(cast, input, lanes_);
    if (context.value_kind == pto::CastValueKind::kVectorVmi &&
        context.logical_lanes == 1)
      value = ToPoint(value, pre);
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
                   {current, IntImm(step.from, value),
                    context.logical_lanes == 1 ? PointMask() : active_mask_}),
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
        call = Call(VectorDType(step.to, context.logical_lanes),
                    VmiOp("vinterpret_cast"), {current}, attrs);
      } else {
        if (!step.saturate.empty()) {
          attrs.Set("saturate", StringImm(step.saturate));
        }
        if (!step.rounding.empty()) {
          attrs.Set("rounding", StringImm(step.rounding));
        }
        call = Call(VectorDType(step.to, context.logical_lanes), VmiOp("vcvt"),
                    {current}, attrs);
      }
      current = EmitBind("cast", call, pre);
    }
    // Zero steps is the proven identity; a final type check keeps every
    // multi-step chain honest (source convert once, dtype/VL continuous).
    ICHECK_EQ(current.dtype(), VectorDType(cast->dtype, context.logical_lanes))
        << "[VectorizeParallelToPTO] internal error: Cast plan ended at "
        << current.dtype() << ", expected "
        << VectorDType(cast->dtype, context.logical_lanes);
    return current;
  }

  PrimExpr ExpandPoint(const PrimExpr &e, Array<Stmt> *pre) {
    return IsPoint(e) ? BroadcastToLanes("brc", e, pre) : e;
  }

  bool IsScalarBool(const PrimExpr &e) const {
    return e.dtype().is_bool() && e.dtype().is_scalar() && !IsPoint(e);
  }

  // A predicate has no direct broadcast. Encode its saved bit as FP32
  // data, broadcast that element, then compare under the consumer's mask.
  PrimExpr ExpandPredicate(const PrimExpr &predicate, Array<Stmt> *pre) {
    const auto f32 = DataType::Float(32);
    PrimExpr one = ToPoint(make_const(f32, 1.0), pre);
    PrimExpr zero = ToPoint(make_zero(f32), pre);
    PrimExpr flag =
        EmitBind("flag", Call(f32, VmiOp("vsel"), {predicate, one, zero}), pre);
    PrimExpr wide = BroadcastToLanes("flag_vl", flag, pre);
    return EmitBind("predicate",
                    Call(DataType::Bool(lanes_), VmiOp("vcmps"),
                         {wide, make_zero(f32), active_mask_, StringImm("ne")}),
                    pre);
  }

  PrimExpr AsMask(const PrimExpr &value, int width, Array<Stmt> *pre) {
    if (IsScalarBool(value)) {
      PrimExpr count =
          EmitBind("pcount", Select(value, Integer(width), Integer(0)), pre);
      return EmitBind("cmask",
                      Call(DataType::Bool(width), VmiOp("create_mask"), {count},
                           {{"size", Integer(width)}}),
                      pre);
    }
    if (IsPoint(value) && width != 1)
      return ExpandPredicate(value, pre);
    ICHECK_EQ(value.dtype(), DataType::Bool(width));
    return value;
  }

  // Boolean EQ/NE over lane masks (a mask with a scalar bool included):
  // vcmp/vcmps take vregs and the VMI element type set has no one-bit bool,
  // so build the truth table out of vand/vor/vnot instead.
  PrimExpr BoolCompareToMask(const PrimExpr &a, const PrimExpr &b,
                             const char *cmp, Array<Stmt> *pre) {
    const int width = std::max(a.dtype().lanes(), b.dtype().lanes());
    DataType mask_ty = DataType::Bool(width);
    PrimExpr am = AsMask(a, width, pre);
    PrimExpr bm = AsMask(b, width, pre);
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

  // Combine two saved predicates at width one until a wide user needs them.
  PrimExpr
  CombineBool(const PrimExpr &a, const PrimExpr &b,
              const std::function<PrimExpr(const PrimExpr &, const PrimExpr &)>
                  &scalar_form,
              const char *mask_op, Array<Stmt> *pre) {
    if (IsScalarBool(a) && IsScalarBool(b))
      return scalar_form(a, b);
    const int width = std::max(a.dtype().lanes(), b.dtype().lanes());
    PrimExpr am = AsMask(a, width, pre);
    PrimExpr bm = AsMask(b, width, pre);
    DataType mask_ty = DataType::Bool(width);
    return EmitBind(mask_op, Call(mask_ty, VmiOp(mask_op), {am, bm}), pre);
  }

  // The unary counterpart of CombineBool (same scalar/mask rule).
  PrimExpr
  CombineNot(const PrimExpr &a,
             const std::function<PrimExpr(const PrimExpr &)> &scalar_form,
             Array<Stmt> *pre) {
    if (IsScalarBool(a))
      return scalar_form(a);
    return EmitBind("vnot", Call(a.dtype(), VmiOp("vnot"), {a}), pre);
  }

  // The single compare dispatch over *already converted* operands. Every entry
  // point (an expression compare, a Select condition, a Min/Max) reaches it, so
  // the scalar/mask choice cannot diverge. Native integer comparisons and
  // folded constants stay scalar. Runtime float comparisons and one-lane
  // registers use a full one-element mask for a shared comparison.
  PrimExpr EmitCompareValues(const PrimExpr &a, const PrimExpr &b,
                             const char *cmp, Array<Stmt> *pre,
                             bool branch = false) {
    const pto::RelationalKind *kind = pto::RelationalByName(cmp);
    ICHECK(kind != nullptr)
        << "[VectorizeParallelToPTO] internal error: unknown cmp " << cmp;
    if (a.dtype().is_scalar() && b.dtype().is_scalar() && !IsPoint(a) &&
        !IsPoint(b) &&
        (!pto::IsPointFloat(a.dtype()) ||
         (!pto::ContainsRuntimeValue(a) && !pto::ContainsRuntimeValue(b))))
      return kind->fold(a, b);
    // Boolean EQ/NE over masks (a mask with a scalar bool included):
    // vcmp/vcmps take vregs and the VMI element set has no one-bit bool, so
    // build the truth table out of vand/vor/vnot.
    if ((std::string(cmp) == "eq" || std::string(cmp) == "ne") &&
        a.dtype().is_bool() && b.dtype().is_bool()) {
      return BoolCompareToMask(a, b, cmp, pre);
    }
    if (!branch && a.dtype().is_scalar() && b.dtype().is_scalar()) {
      PrimExpr lhs = ToPoint(a, pre);
      return EmitBind("point_cmp",
                      Call(DataType::Bool(),
                           VmiOp(IsPoint(b) ? "vcmp" : "vcmps"),
                           {lhs, b, PointMask(), StringImm(cmp)}),
                      pre);
    }
    DataType mask_ty = DataType::Bool(static_cast<int>(lanes_));
    PrimExpr lhs = a.dtype().is_scalar() ? BroadcastToLanes("brc", a, pre) : a;
    PrimExpr rhs = ExpandPoint(b, pre);
    const char *name = rhs.dtype().is_scalar() ? "vcmps" : "vcmp";
    return EmitBind(
        name,
        Call(mask_ty, VmiOp(name), {lhs, rhs, active_mask_, StringImm(cmp)}),
        pre);
  }

  // Integer scalar selects stay native. A floating-point result needs
  // vsel even when its condition is a native integer comparison.
  PrimExpr EmitSelectValues(const PrimExpr &condition,
                            const PrimExpr &true_value,
                            const PrimExpr &false_value, Array<Stmt> *pre) {
    const bool point = condition.dtype().is_scalar() &&
                       true_value.dtype().is_scalar() &&
                       false_value.dtype().is_scalar();
    if (point && IsScalarBool(condition) && !IsPoint(true_value) &&
        !IsPoint(false_value) && !pto::IsPointFloat(true_value.dtype()))
      return Select(condition, true_value, false_value);
    PrimExpr cond = AsMask(condition, point ? 1 : lanes_, pre);
    auto prepare = [&](const PrimExpr &value) {
      if (point)
        return ToPoint(value, pre);
      return value.dtype().is_scalar() ? BroadcastToLanes("brc", value, pre)
                                       : value;
    };
    PrimExpr tval = prepare(true_value);
    PrimExpr fval = prepare(false_value);
    ICHECK_EQ(tval.dtype(), fval.dtype());
    return EmitBind("vsel",
                    Call(tval.dtype(), VmiOp("vsel"), {cond, tval, fval}), pre);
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
    if (!IsReusableOperand(a))
      a = EmitBind("minmax_a", a, pre);
    PrimExpr b = ConvertExpr(rhs, pre);
    if (!IsReusableOperand(b))
      b = EmitBind("minmax_b", b, pre);
    const bool is_min = std::string_view(cmp) == "lt";
    if (a.dtype().is_int() || a.dtype().is_uint() || relaxed_minmax_) {
      bool point = a.dtype().is_scalar() && b.dtype().is_scalar();
      if (point) {
        if (!IsPoint(a) && !IsPoint(b) && !pto::IsPointFloat(a.dtype()))
          return is_min ? PrimExpr(Min(a, b)) : PrimExpr(Max(a, b));
        a = ToPoint(a, pre);
      } else {
        a = ExpandPoint(a, pre);
        b = ExpandPoint(b, pre);
        if (a.dtype().is_scalar())
          std::swap(a, b);
      }
      const bool scalar_rhs = b.dtype().is_scalar() && !IsPoint(b);
      const std::string op = is_min ? (scalar_rhs ? "vmins" : "vmin")
                                    : (scalar_rhs ? "vmaxs" : "vmax");
      return EmitBind(op,
                      Call(a.dtype(), VmiOp(op),
                           {a, b, point ? PointMask() : active_mask_}),
                      pre);
    }
    PrimExpr choice = EmitCompareValues(a, b, cmp, pre);
    return EmitSelectValues(choice, a, b, pre);
  }

  static bool IsReusableOperand(const PrimExpr &e) {
    return e.as<VarNode>() != nullptr || e.as<IntImmNode>() != nullptr ||
           e.as<FloatImmNode>() != nullptr;
  }

  PrimExpr ConvertBitOp(const Call &call, pto_analysis::PtoBitOp op,
                        Array<Stmt> *pre) {
    using pto_analysis::PtoBitOp;
    PrimExpr value = ConvertExpr(call->args[0], pre);
    const DataType dtype = call->dtype;
    if (op == PtoBitOp::kReinterpret) {
      if (dtype == call->args[0].dtype()) {
        return value;
      }
      if (value.dtype().is_scalar() && !IsPoint(value))
        return Call(dtype, call->op, {value}, call->span);
      return EmitBind("reinterpret",
                      Call(VectorDType(dtype, value.dtype().lanes()),
                           VmiOp("vinterpret_cast"), {value},
                           {{"to_dtype", StringImm(TvmDtypeName(dtype))}}),
                      pre);
    }
    const bool vector = !value.dtype().is_scalar() || IsPoint(value);
    if (op == PtoBitOp::kNot) {
      if (!vector) {
        return Call(dtype, call->op, {value}, call->span);
      }
      return EmitBind(
          "vnot",
          Call(value.dtype(), VmiOp("vnot"),
               {value, IsPoint(value) ? PointMask() : active_mask_}),
          pre);
    }
    PrimExpr rhs = ConvertExpr(call->args[1], pre);
    const bool rhs_vector = !rhs.dtype().is_scalar() || IsPoint(rhs);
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
                    Call(value.dtype(), VmiOp(name),
                         {value, cast(DataType::Int(16), rhs),
                          IsPoint(value) ? PointMask() : active_mask_}),
                    pre);
  }

  PrimExpr ConvertFloor(const PrimExpr &lhs, const PrimExpr &rhs, bool is_mod,
                        Array<Stmt> *pre) {
    PrimExpr a = ConvertExpr(lhs, pre);
    PrimExpr b = ConvertExpr(rhs, pre);
    if (a.dtype().is_scalar() && b.dtype().is_scalar() && !IsPoint(a) &&
        !IsPoint(b)) {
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
                           {a, IntImm(DataType::Int(16), shift),
                            IsPoint(a) ? PointMask() : active_mask_}),
                      pre);
    }
    Var result = Downcast<Var>(
        EmitBinary(a, b, is_mod ? "vfloormod" : "vfloordiv", pre));
    if (result.dtype().lanes() > 1)
      TrackFloorResult(lhs, rhs, result);
    return result;
  }

  PrimExpr ConvertBinary(const PrimExpr &lhs, const PrimExpr &rhs,
                         const std::string &vmi_name, Array<Stmt> *pre) {
    PrimExpr a = ConvertExpr(lhs, pre);
    PrimExpr b = ConvertExpr(rhs, pre);
    if (a.dtype().is_scalar() && b.dtype().is_scalar() && !IsPoint(a) &&
        !IsPoint(b) && !pto::IsPointFloat(a.dtype())) {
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
    if (!a_vec && !b_vec) {
      auto lhs = ToPoint(a, pre);
      auto rhs = ToPoint(b, pre);
      return EmitBind(vmi_name,
                      Call(a.dtype(), VmiOp(vmi_name), {lhs, rhs, PointMask()}),
                      pre);
    }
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

  // vbrc accepts both a native scalar and a register. A one-element
  // register requires group=1 to replicate its only valid element.
  PrimExpr BroadcastToLanes(const char *tag, const PrimExpr &scalar,
                            Array<Stmt> *pre) {
    Map<String, ObjectRef> attrs{{"size", Integer(lanes_)}};
    if (IsPoint(scalar))
      attrs.Set("group", Integer(1));
    return EmitBind(tag,
                    Call(VectorDType(scalar.dtype(), lanes_), VmiOp("vbrc"),
                         {scalar}, attrs),
                    pre);
  }

  Var EmitBind(const std::string &name, const PrimExpr &value,
               Array<Stmt> *pre) {
    Var result(name + "_" + std::to_string(tmp_counter_++), value.dtype());
    if (value.dtype().is_scalar()) {
      if (const auto *call = value.as<CallNode>()) {
        if (const auto *op = call->op.as<OpNode>();
            op && std::string(op->name).rfind("tl.vmi.", 0) == 0)
          point_values_.insert(result);
      }
    }
    pre->push_back(Bind(result, value));
    return result;
  }

  arith::Analyzer analyzer_;
  std::unordered_map<For, pto_analysis::PtoInverseMapping, ObjectPtrHash,
                     ObjectPtrEqual>
      unit_mappings_;
  bool in_region_ = false;
  bool in_unit_ = false;
  std::optional<Var> point_mask_;
  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> point_values_;
  Optional<Var> region_mask_; // Outer conditional, independent of chunk tails.
  Var shared_mask_;           // one full mask per VF, shared by all units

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

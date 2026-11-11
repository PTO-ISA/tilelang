// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file verify_parallel_to_pto.cc
 * \brief Read-only input-contract verification for the PTO Parallel
 * vectorize path. Runs on the PTO target only.
 *
 * The pass checks every SIMD_VF block with T.Parallel, reduce or fill for
 * the *conversion capability* of its structured source TIR: lanes validity,
 * loop structure/ranges, lane fragment presence and invertibility,
 * per-access patterns (continuous / lane-uniform / indexed), the
 * value-expression whitelist, element dtype constraints, nested If/Serial
 * structure and region-level rules (no GM access, no mixed hand-written VMI, no
 * threadIdx binding). Only trivial access predicates are admitted in units. TIR
 * legality (defined references, scope correctness) belongs to the frontend/TIR
 * checks; this pass only tracks the definitions the PTO lane/metadata
 * classification needs. Symbolic analysis environments (bind classification,
 * serial loop variables, metadata lane use) are saved and restored per
 * statement scope so the two arms of an If start from their parent environment.
 * The first error terminates compilation with a `[VerifyParallelToPTO]`
 * diagnostic.
 *
 * Pure hand-written VMI regions without high-level operations and SIMT_VF
 * blocks are skipped entirely. Direct tile operations use the VF lanes
 * annotation independently of any neighboring Parallel unit.
 */

#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <optional>
#include <set>
#include <sstream>
#include <vector>

#include "../../transform/common/attr.h"
#include "op/builtin.h"
#include "parallel_to_pto_utils.h"
#include "vmi_alloc.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;
namespace pto_analysis = ::tvm::tl::pto;

namespace {

class VerifyParallelToPTOImpl : public StmtExprVisitor {
public:
  VerifyParallelToPTOImpl(const PrimFunc &f, bool relaxed_minmax,
                          bool force_let_inline)
      : context_(f), relaxed_minmax_(relaxed_minmax),
        force_let_inline_(force_let_inline) {}

  void Verify(const PrimFunc &f) {
    context_.storage.ValidateUses(f->body);
    CollectVolatileAllocs(f->body);
    pto::CollectHandleBindTargets(f->body, &handle_bind_targets_);
    try {
      VisitStmt(f->body);
    } catch (const pto::ValueError &err) {
      Fail(err.category, err.what());
    } catch (const pto::PtoAnalysisError &err) {
      Fail("memory access", err.what());
    }
  }

private:
  // Function-level pre-scan for AllocBuffer nodes carrying the
  // tirx.volatile annotation. Presence of the annotation marks the
  // allocation volatile (PTO codegen semantics:
  // `annotations.count(tirx::attr::kVolatile)`); a False value is NOT
  // interpreted as opt-out. The buffer *data Var* identity is recorded,
  // so any other Buffer view over the same data is covered as well.
  // Lexical visibility of the var stays with the existing definition
  // checks — this set only answers "is this data volatile".
  void CollectVolatileAllocs(const Stmt &body) {
    PostOrderVisit(body, [&](const ObjectRef &n) {
      if (const auto *alloc = n.as<AllocBufferNode>()) {
        if (alloc->annotations.count(tirx::attr::kVolatile)) {
          volatile_allocs_.insert(alloc->buffer->data.get());
        }
      }
    });
  }

private:
  [[noreturn]] void Fail(const std::string &category,
                         const std::string &message) {
    std::ostringstream oss;
    oss << "[VerifyParallelToPTO] " << category << ": " << message;
    // Diagnostics carry the SIMD_VF/Parallel position. The prefix format
    // above is unchanged; the position is appended so existing
    // category/detail matching keeps working.
    if (!unit_context_.empty()) {
      oss << " [at " << unit_context_ << "]";
    }
    LOG(FATAL) << oss.str();
  }

  // Region-level context — failures between/around units report
  // at least the region (and the lane count once it is known).
  void SetRegionContext() {
    std::ostringstream oss;
    oss << "region #" << current_region_;
    if (current_lanes_ > 0) {
      oss << " (lanes " << current_lanes_ << ")";
    }
    unit_context_ = oss.str();
  }

  // ------------------------------------------------------------------
  // Unified unit discovery — same rules as the vectorize pass:
  // sequential units are allowed; each unit is a 1D Parallel or a
  // two-layer adjacent Parallel nest (2D). A third parallel
  // layer, a Parallel under While, and other unsupported
  // structures are rejected explicitly.
  // ------------------------------------------------------------------
  int64_t ReadLanes(const SBlockNode *block) {
    auto anno = block->annotations.Get("tl.simdvf_lanes");
    if (!anno.has_value()) {
      Fail("lanes", "SIMD_VF block with high-level operations must carry the "
                    "tl.simdvf_lanes annotation (written by "
                    "T.SimdVF(lanes=...))");
    }
    auto imm = anno.value().try_cast<IntImm>();
    if (!imm.has_value() || imm.value()->dtype != DataType::Int(64)) {
      Fail("lanes", "tl.simdvf_lanes must be an Int64 constant");
    }
    int64_t lanes = imm.value()->value;
    if (lanes != 64 && lanes != 128 && lanes != 256) {
      std::ostringstream oss;
      oss << "T.SimdVF lanes must be one of {64, 128, 256}, got " << lanes;
      Fail("lanes", oss.str());
    }
    return lanes;
  }

  // ------------------------------------------------------------------
  // Region-level checks: everything inside a converting SIMD_VF region
  // must obey the region rules, not just the parallel body.
  // ------------------------------------------------------------------
  class RegionVisitor : public StmtExprVisitor {
  public:
    RegionVisitor(VerifyParallelToPTOImpl *parent, bool has_parallel)
        : parent_(parent), has_parallel_(has_parallel) {}

    void VisitStmt_(const BindNode *op) final {
      if (!in_parallel_)
        binds_.Set(op->var, op->value);
      StmtExprVisitor::VisitStmt_(op);
    }
    bool writes_local = false;

    void VisitStmt_(const BufferStoreNode *op) final {
      CheckScope(op->buffer);
      writes_local |= parent_->context_.storage.IsOrdinary(op->buffer);
      if (!in_parallel_ && parent_->context_.storage.IsOrdinary(op->buffer)) {
        parent_->context_.storage.CheckSlot(op->buffer, op->indices,
                                            parent_->context_.analyzer, binds_);
        if (!op->value.dtype().is_scalar())
          parent_->Fail("memory access",
                        "expected scalar initialization of a Parallel local");
      }
      // The base visitor skips the optional predicate; accesses inside it
      // must obey the same region rules.
      if (op->predicate.defined()) {
        VisitExpr(op->predicate.value());
      }
      StmtExprVisitor::VisitStmt_(op);
    }
    void VisitExpr_(const BufferLoadNode *op) final {
      CheckScope(op->buffer);
      if (!in_parallel_ && parent_->context_.storage.IsOrdinary(op->buffer)) {
        parent_->context_.storage.CheckSlot(op->buffer, op->indices,
                                            parent_->context_.analyzer, binds_);
      }
      if (op->predicate.defined()) {
        VisitExpr(op->predicate.value());
      }
      StmtExprVisitor::VisitExpr_(op);
    }
    void VisitStmt_(const AttrStmtNode *op) final {
      if (op->attr_key == tirx::attr::thread_extent) {
        // Name the binding that triggered the rejection: a region can carry
        // several thread_extent scopes and the message must say which one.
        // The prefix says "thread bindings" — this branch also rejects
        // blockIdx bindings, not only threadIdx.
        std::ostringstream oss;
        oss << "thread bindings are not allowed inside a converting "
               "SIMD_VF block (found `thread_extent` on binding `";
        if (const auto *iv = op->node.as<IterVarNode>()) {
          oss << iv->var->name_hint;
        } else {
          oss << op->node;
        }
        oss << "`)";
        parent_->Fail("region", oss.str());
      }
      // The legacy volatile_scope marker declares volatile access
      // semantics that are not currently supported; reject it under the
      // same rule instead of letting it pass as ordinary metadata. Scope
      // note: only markers *inside a converting region* are covered here
      // — a volatile_scope wrapping a whole SIMD_VF block from outside
      // never reaches this visitor and stays accepted.
      if (op->attr_key == tl::attr::volatile_scope) {
        parent_->Fail("memory access",
                      "volatile_scope attribute inside a converting region "
                      "marks accesses volatile; volatile accesses are not "
                      "yet supported");
      }
      // The base visitor only descends into value/body. A
      // PrimExpr held by `node` (metadata) can itself contain buffer
      // accesses (a bare BufferLoad or a composite Add/Cast over one, a
      // view over the same volatile data Var); run the same admission
      // walk over the full expression so those loads reach CheckScope.
      // Non-PrimExpr markers keep the existing contract (the unit-level
      // metadata check rejects containers).
      if (auto ne = op->node.try_cast<ObjectRef>()) {
        if (const auto *pe = ne.value().as<PrimExprNode>()) {
          VisitExpr(GetRef<PrimExpr>(pe));
        }
      }
      StmtExprVisitor::VisitStmt_(op);
    }
    void VisitStmt_(const ForNode *op) final {
      // A For-form thread binding (the public T.thread_binding API
      // constructs exactly this shape) must obey the same region-wide ban
      // as the thread_extent AttrStmt form above — the shared unit scan
      // only rejects wrappers *around* a Parallel, not sibling bindings.
      // This visitor only runs on regions that contain a Parallel, so
      // hand-written VMI regions without one are unaffected. Vectorized
      // sibling loops are intentionally NOT rejected here (out of scope).
      if (op->kind == ForKind::kThreadBinding) {
        std::ostringstream oss;
        oss << "thread bindings are not allowed inside a converting "
               "SIMD_VF block (found ThreadBinding loop on `"
            << op->loop_var->name_hint << "`";
        if (op->thread_binding.defined()) {
          oss << " bound to " << op->thread_binding.value()->thread_tag;
        }
        oss << ")";
        parent_->Fail("region", oss.str());
      }
      bool saved = in_parallel_;
      in_parallel_ |=
          op->kind == ForKind::kParallel && !pto::UsesExplicitSIMD(op->body);
      StmtExprVisitor::VisitStmt_(op);
      in_parallel_ = saved;
    }

  private:
    bool in_parallel_ = false;
    Map<Var, PrimExpr> binds_;

    void CheckScope(const Buffer &buffer) {
      // A buffer declared over a pointer a handle Bind produced (Bind(q,
      // A.data); DeclBuffer(B, data=q)) is a view whose storage the lane
      // analysis cannot follow: q may be an external pointer, a reinterpret
      // cast or a laundered copy, and the origin says nothing about where the
      // view really lives. Reject the access itself instead of letting the
      // ordering analysis guess -- a conservative ordering cannot repair an
      // access that should never have been admitted (a volatile read or a
      // cast the ISA cannot perform, for instance).
      if (parent_->handle_bind_targets_.count(buffer->data.get()) != 0) {
        std::ostringstream oss;
        oss << "buffer `" << buffer->name
            << "` is declared over a data pointer bound by a handle Bind, "
               "which is not supported inside a converting region; access the "
               "buffer the pointer came from instead";
        parent_->Fail("memory access", oss.str());
      }
      // Volatile accesses are outside the supported contract
      // (an unused volatile read must not be DCE-deleted, and a live
      // uniform volatile read must not change its read count through the
      // sload+broadcast lowering). The data-Var identity is matched, so
      // any Buffer view over a volatile allocation is covered.
      if (parent_->volatile_allocs_.count(buffer->data.get()) != 0) {
        std::ostringstream oss;
        oss << "buffer `" << buffer->name
            << "` is allocated with the tirx.volatile annotation; volatile "
               "accesses are not yet supported";
        parent_->Fail("memory access", oss.str());
      }
      const std::string &scope = buffer.scope();
      if (scope == "global") {
        std::ostringstream oss;
        oss << "SIMD_VF block must not access GM directly (buffer `"
            << buffer->name << "` has scope global); stage through UB first";
        parent_->Fail("memory access", oss.str());
      }
      // Direct reduce/fill without automatic Parallel retains its UB-only
      // contract. Only a Parallel region admits ordinary local storage.
      if (scope != "shared" && scope != "shared.dyn" &&
          !(has_parallel_ && parent_->context_.storage.IsOrdinary(buffer))) {
        std::ostringstream oss;
        oss << "buffer `" << buffer->name << "` has scope `" << scope
            << (has_parallel_
                    ? "`; expected UB or an ordinary Parallel local"
                    : "`; only UB (shared/shared.dyn) accesses are supported");
        parent_->Fail("memory access", oss.str());
      }
      if (buffer->dtype.is_bool() &&
          parent_->context_.storage.IsOrdinary(buffer))
        return; // Mutable masks are rejected when checking promoted slots.
      if (!pto::IsSupportedScalarDType(buffer->dtype)) {
        std::ostringstream oss;
        oss << "buffer `" << buffer->name << "` element dtype " << buffer->dtype
            << " is not supported by the unified element "
               "addressing (no sub-byte packed types, no "
               "pre-vectorized elements, no FP64, 8/16/32-bit widths only)";
        parent_->Fail("dtype", oss.str());
      }
    }
    VerifyParallelToPTOImpl *parent_;
    bool has_parallel_;
  };

  void VisitStmt(const Stmt &stmt) final {
    pto::ParallelContext::Scope scope(context_, stmt);
    StmtExprVisitor::VisitStmt(stmt);
  }

  void VisitStmt_(const BindNode *op) final {
    StmtExprVisitor::VisitStmt_(op);
    context_.Define(op);
  }

  void VisitStmt_(const SBlockNode *op) final {
    if (op->name_hint != "SIMD_VF")
      return StmtExprVisitor::VisitStmt_(op);
    // Shared region scan: same implementation as Vectorize.
    const Stmt &region = op->body;
    pto_analysis::PtoRegionScan scan = pto_analysis::ScanPtoRegion(region);
    if (!scan.NeedsConversion()) {
      // Leave scalar and hand-written VMI regions on their original path.
      return;
    }
    // Number the converting region for diagnostics. The lane count is
    // reset to unknown first: a failure before this region's own lanes
    // are read must not inherit the previous region's value.
    current_region_ = region_seq_++;
    current_lanes_ = 0;
    SetRegionContext();
    if (scan.has_unsupported_wrapper) {
      Fail("loop structure", scan.issue);
    }
    if (scan.has_tile_op_in_expression) {
      Fail("tileop position", "direct reduce and fill/clear must appear as a "
                              "direct Evaluate(Call) statement");
    }
    const std::vector<For> &units = scan.units;

    // Only now is the lanes annotation required.
    int64_t lanes = ReadLanes(op);
    current_lanes_ = lanes;
    SetRegionContext(); // refresh the region context with the lane count

    if (scan.has_any_parallel && scan.has_simd_op)
      Fail("mixing", "hand-written tl.simd.* calls cannot be mixed with "
                     "T.Parallel inside a converting SIMD_VF block");
    if (scan.has_vmi_op) {
      const char *operation =
          scan.has_any_parallel ? "T.Parallel" : "direct reduce";
      Fail("mixing",
           std::string("hand-written tl.vmi.* calls cannot be mixed with ") +
               operation + " inside a converting SIMD_VF block");
    }
    try {
      context_.storage.Infer(op, context_.values, lanes);
    } catch (const pto::PtoAnalysisError &error) {
      Fail("expression", error.what());
    }
    for (const Buffer &buffer : context_.storage.Allocations(op)) {
      if (!context_.storage.IsPromoted(buffer->data))
        continue;
      context_.storage.CheckSlot(buffer, {Integer(0)}, context_.analyzer);
      if (buffer->dtype.is_bool())
        Fail("dtype",
             "mutable local cannot store Mask1 or MaskVL: " + buffer->name);
      if (buffer.scope() == "local.var")
        pto::CheckBroadcastDType(buffer->dtype,
                                 "default zero initialization of " +
                                     std::string(buffer->name));
      auto width =
          context_.storage.Kind(buffer->data) == pto::ValueKind::kOneLaneVmi
              ? 1
              : lanes;
      Buffer promoted =
          decl_buffer(buffer->shape, buffer->dtype.with_lanes(width),
                      buffer->name, "local.var");
      vmi::ValidateDataSlot(promoted.get(), "PTO Parallel private allocation");
    }

    // Region-level checks across the whole converting region.
    RegionVisitor region_visitor(this, scan.has_any_parallel);
    region_visitor(region);

    // Per-unit checks in order (multiple sequential units OK) against the
    // lexical definition snapshot at each unit's position.
    masked_ = false;
    size_t next_unit = 0;
    WalkRegion(region, units, lanes, &next_unit);
    // The optional frontend inliner runs before PTO lowering. Once it has
    // replaced a saved read by a later load we cannot recover the original
    // read point. Never compile a potentially stale value as a fresh one.
    if (force_let_inline_ && scan.has_any_parallel &&
        region_visitor.writes_local)
      Fail("configuration",
           "tl.force_let_inline cannot preserve saved reads of mutable "
           "PTO Parallel locals. Use the default tl.force_let_inline=False");
    ICHECK(next_unit == units.size())
        << "[VerifyParallelToPTO] internal error: region walk and unit "
           "scan disagree on the unit count";
  }

  // ------------------------------------------------------------------
  // Per-unit checks (structure, ranges, layout)
  // ------------------------------------------------------------------
  void VerifyUnit(const For &unit, int64_t lanes, size_t unit_index) {
    // Full per-unit context for diagnostics.
    {
      std::ostringstream oss;
      oss << "region #" << current_region_ << ", unit #" << unit_index
          << " (loop var `" << unit->loop_var->name_hint << "`, extent "
          << unit->extent << ", lanes " << lanes << ")";
      unit_context_ = oss.str();
    }
    if (!is_zero(unit->min)) {
      std::ostringstream oss;
      oss << "loop min must be 0, got " << unit->min;
      Fail("loop range", oss.str());
    }
    // The lane layout assumes unit stride; a non-unit step
    // changes the set of iteration points and has no supported
    // lowering.
    if (unit->step.defined() &&
        !is_one(context_.analyzer->Simplify(unit->step.value()))) {
      std::ostringstream oss;
      oss << "T.Parallel step must be 1, got " << unit->step;
      Fail("loop range", oss.str());
    }
    const int64_t *extent = as_const_int(unit->extent);
    if (extent == nullptr || *extent <= 0) {
      std::ostringstream oss;
      oss << "loop extent must be a positive compile-time constant, got "
          << unit->extent;
      Fail("loop range", oss.str());
    }
    if (!unit->annotations.count(attr::kPtoParallelLoopLayout)) {
      Fail("layout", "pto_parallel_loop_layout is missing on the "
                     "outermost T.Parallel");
    }

    // Identify the full loop nest and check every member loop
    // *before* the inversion helper (which relies on constant extents) so
    // an illegal inner loop gets its loop-range diagnostic instead of a
    // raw assertion.
    const ForNode *inner_probe = nullptr;
    if (const auto *body_for = unit->body.as<ForNode>()) {
      if (body_for->kind == ForKind::kParallel) {
        inner_probe = body_for;
      }
    }
    if (inner_probe != nullptr) {
      if (!is_zero(inner_probe->min)) {
        std::ostringstream oss;
        oss << "inner loop min must be 0, got " << inner_probe->min;
        Fail("loop range", oss.str());
      }
      if (inner_probe->step.defined() &&
          !is_one(context_.analyzer->Simplify(inner_probe->step.value()))) {
        std::ostringstream oss;
        oss << "inner T.Parallel step must be 1, got " << inner_probe->step;
        Fail("loop range", oss.str());
      }
      if (as_const_int(inner_probe->extent) == nullptr) {
        std::ostringstream oss;
        oss << "inner loop extent must be a compile-time constant, got "
            << inner_probe->extent;
        Fail("loop range", oss.str());
      } else if (*as_const_int(inner_probe->extent) <= 0) {
        std::ostringstream oss;
        oss << "inner loop extent must be a positive compile-time constant, "
               "got "
            << inner_probe->extent;
        Fail("loop range", oss.str());
      }
      if (inner_probe->loop_var.dtype() != DataType::Int(32)) {
        std::ostringstream oss;
        oss << "inner loop variable must be int32 (the dtype "
               "LayoutInference produces), got "
            << inner_probe->loop_var.dtype();
        Fail("loop range", oss.str());
      }
    }

    pto_analysis::PtoInverseMapping mapping = [&] {
      try {
        return pto_analysis::InvertPtoLaneLayout(unit);
      } catch (const pto_analysis::PtoAnalysisError &err) {
        Fail("layout", err.what());
      }
    }();
    if (mapping.lanes != lanes) {
      std::ostringstream oss;
      oss << "layout lanes (" << mapping.lanes
          << ") disagree with tl.simdvf_lanes (" << lanes << ")";
      Fail("lanes", oss.str());
    }

    // A 2D unit is the outermost For of a two-layer adjacent
    // Parallel nest; the unit visitor runs on the innermost compute body
    // (the layout annotation only sits on the outer For). The
    // inner loop's range contract was already enforced by the
    // pre-inversion block above (min/step/extent/dtype), so no per-loop
    // check is repeated here.
    const ForNode *inner = nullptr;
    if (const auto *body_for = unit->body.as<ForNode>()) {
      if (body_for->kind == ForKind::kParallel) {
        inner = body_for;
      }
    }

    // The vectorized coordinate is the selected dimension of a 2D mapping
    // and the single loop var in 1D (the other 2D coordinate stays a
    // serial loop var and classifies as uniform).
    const Var vector_var =
        mapping.is_2d
            ? (mapping.select_inner ? mapping.inner_var : mapping.outer_var)
            : unit->loop_var;
    // The definition snapshot at the unit's lexical position.
    const Stmt &body_to_verify = inner != nullptr ? inner->body : unit->body;
    context_.Checks(relaxed_minmax_).Check(body_to_verify, vector_var, mapping);
  }

  void CheckRegionAddress(const Buffer &buffer,
                          const Array<PrimExpr> &indices) {
    auto checks = context_.Checks(relaxed_minmax_);
    for (const auto &index : indices)
      checks.RequireScalar(index, "region-level buffer address",
                           context_.values);
    for (const auto &field : pto::PtoAddressMetadata(buffer, indices))
      checks.RequireScalar(field, "region-level buffer address",
                           context_.values);
  }

  // Outside a parallel unit all ordinary loads have a single address.
  // Reuse the exact same expression admission, conversion and operand checks.
  pto::ValueInfo CheckRegionValue(const PrimExpr &expr) {
    if (pto::IsExplicitSIMDCall(expr)) {
      if (masked_)
        Fail("expression",
             "explicit SIMD cannot execute under a dynamic Mask1");
      return {expr.dtype()};
    }
    return context_.Checks(relaxed_minmax_)
        .CheckRegionValue(expr, current_lanes_);
  }

  // Keep Bind provenance in the same lexical scope as its definition.
  void WalkRegion(const Stmt &stmt, const std::vector<For> &units,
                  int64_t lanes, size_t *next_unit) {
    pto::ParallelContext::Scope scope(context_, stmt);
    WalkRegionStmt(stmt, units, lanes, next_unit);
  }

  void WalkRegionStmt(const Stmt &stmt, const std::vector<For> &units,
                      int64_t lanes, size_t *next_unit) {
    auto checks = context_.Checks(relaxed_minmax_);
    if (const auto *for_node = stmt.as<ForNode>()) {
      if (for_node->kind == ForKind::kParallel) {
        ICHECK(*next_unit < units.size() && units[*next_unit].get() == for_node)
            << "[VerifyParallelToPTO] internal error: region walk and "
               "unit scan disagree on unit order";
        VerifyUnit(units[*next_unit], lanes, *next_unit);
        ++*next_unit;
        return;
      }
      checks.RequireScalar(for_node->min, "serial loop min", context_.values);
      checks.RequireScalar(for_node->extent, "serial loop extent",
                           context_.values);
      if (for_node->step)
        checks.RequireScalar(for_node->step.value(), "serial loop step",
                             context_.values);
      WalkRegion(for_node->body, units, lanes, next_unit);
      return;
    }
    if (const auto *assertion = stmt.as<AssertStmtNode>()) {
      if (masked_)
        Fail("loop structure", "assert cannot execute under a dynamic Mask1");
      checks.RequireScalar(assertion->condition,
                           "region-level assert condition", context_.values);
      return;
    }
    if (const auto *seq = stmt.as<SeqStmtNode>()) {
      for (const auto &s : seq->seq) {
        WalkRegion(s, units, lanes, next_unit);
      }
      return;
    }
    if (const auto *attr = stmt.as<AttrStmtNode>()) {
      if (auto expr = attr->node.try_cast<PrimExpr>())
        checks.RequireScalar(expr.value(), "region-level AttrStmt metadata",
                             context_.values);
      checks.RequireScalar(attr->value, "region-level AttrStmt metadata",
                           context_.values);
      WalkRegion(attr->body, units, lanes, next_unit);
      return;
    }
    if (const auto *block = stmt.as<SBlockNode>()) {
      WalkRegion(block->body, units, lanes, next_unit);
      return;
    }
    if (const auto *realize = stmt.as<SBlockRealizeNode>()) {
      WalkRegion(realize->block, units, lanes, next_unit);
      return;
    }
    if (const auto *bind = stmt.as<BindNode>()) {
      auto info = CheckRegionValue(bind->value);
      context_.Define(bind, info.kind);
      return;
    }
    if (const auto *store = stmt.as<BufferStoreNode>()) {
      if (context_.storage.IsOrdinary(store->buffer))
        pto::CheckAccessPredicate(store->buffer, store->predicate,
                                  context_.values);
      CheckRegionAddress(store->buffer, store->indices);
      auto use = CheckRegionValue(store->value);
      if (context_.storage.IsOrdinary(store->buffer)) {
        if (context_.storage.IsPromoted(store->buffer->data)) {
          pto::CheckBroadcastValue(use, "Parallel local initialization");
        } else {
          ICHECK(!masked_ && use.IsScalar())
              << "PTO Parallel storage inference missed a promoted write: "
              << store->buffer->name;
        }
        return;
      }
      if (use.kind == pto::ValueKind::kVectorVmi)
        Fail("memory access",
             "single-element UB write cannot consume VectorVmi: " +
                 store->buffer->name);
      if (masked_ || use.IsPoint()) {
        if (store->buffer->dtype.is_bool())
          pto::RejectBoolAccess(store->buffer, true);
        if (!pto::IsSupportedElementDType(store->buffer->dtype))
          Fail("dtype", "a masked or one-lane write requires a supported UB "
                        "element type");
        if (masked_ && pto::IsSupportedFloat8(store->buffer->dtype) &&
            use.IsScalar())
          Fail("dtype", "masked FP8 write requires a VMI value");
        if (store->predicate.defined())
          Fail("memory access", "predicated one-lane stores are unsupported");
      }
      return;
    }
    if (const auto *eval = stmt.as<EvaluateNode>()) {
      if (const auto *call_node = eval->value.as<CallNode>()) {
        auto call = GetRef<Call>(call_node);
        if (pto_analysis::IsPtoDirectReduce(call)) {
          SetRegionContext();
          try {
            for (const BufferRegion &region :
                 pto_analysis::CheckPtoDirectReduce(call, context_.analyzer,
                                                    context_.buffer_versions)) {
              CheckRegionAddress(region->buffer,
                                 region->region.Map([](const Range &range) {
                                   return range->min;
                                 }));
            }
          } catch (const pto_analysis::PtoAnalysisError &error) {
            Fail("reduce", error.what());
          }
          return;
        }
        if (pto_analysis::IsPtoFill(call)) {
          SetRegionContext();
          PrimExpr value;
          try {
            value = pto_analysis::CheckPtoFill(call, context_.analyzer,
                                               context_.buffer_versions);
          } catch (const pto_analysis::PtoAnalysisError &error) {
            Fail("fill/clear", error.what());
          }
          if (CheckRegionValue(value).kind == pto::ValueKind::kVectorVmi)
            Fail("fill/clear", "fill value must be uniform, got VectorVmi");
          return;
        }
      }
      CheckRegionValue(eval->value);
      return;
    }
    if (const auto *ite = stmt.as<IfThenElseNode>()) {
      const bool parent = masked_;
      auto condition = CheckRegionValue(ite->condition);
      if (condition.kind == pto::ValueKind::kVectorVmi)
        Fail("expression",
             "region-level if requires Scalar Bool or Mask1, got MaskVL");
      masked_ = parent || condition.IsPoint();
      WalkRegion(ite->then_case, units, lanes, next_unit);
      if (ite->else_case.defined())
        WalkRegion(*ite->else_case, units, lanes, next_unit);
      masked_ = parent;
      return;
    }
    if (const auto *while_node = stmt.as<WhileNode>()) {
      if (masked_)
        Fail("loop structure",
             "while cannot execute under an outer dynamic Mask1");
      auto condition = CheckRegionValue(while_node->condition);
      if (!condition.IsScalar())
        Fail("expression",
             "region-level While condition requires a scalar "
             "(Scalar Bool), got " +
                 std::string(condition.IsPoint() ? "Mask1" : "MaskVL") +
                 ". Store numeric data to UB and reload it as a scalar of the "
                 "same type");
      WalkRegion(while_node->body, units, lanes, next_unit);
      return;
    }
  }

  pto::ParallelContext context_;
  bool relaxed_minmax_;
  bool force_let_inline_;
  bool masked_ = false;
  // Target Vars of the handle-valued Binds seen anywhere in the function
  // (collected function-wide by CollectHandleBindTargets). A buffer declared
  // over one of these pointers is a view the lane analysis cannot follow, so
  // every access to it is rejected (see CheckScope).
  std::set<const VarNode *> handle_bind_targets_;
  // Data Vars of AllocBuffers annotated tirx.volatile (collected
  // function-wide by CollectVolatileAllocs; identity-matched at every
  // access inside a converting region).
  std::set<const VarNode *> volatile_allocs_;
  // Position of the converting region/unit being checked, for
  // diagnostics.
  int region_seq_ = 0;
  int current_region_ = -1;
  std::string unit_context_;
  // Lane count of the converting region under check (0 when unknown); part of
  // the region/unit diagnostic context.
  int64_t current_lanes_ = 0;
};

} // namespace

namespace transform {

tvm::transform::Pass VerifyParallelToPTO() {
  auto pass_func = [](PrimFunc f, const IRModule &m,
                      const tvm::transform::PassContext &ctx) {
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.defined() || !TargetIsPTO(target.value())) {
      return f;
    }
    VerifyParallelToPTOImpl verifier(
        f, ctx->GetConfig<Bool>("tl.pto.relaxed_minmax", Bool(true)).value(),
        ctx->GetConfig<Bool>(kForceLetInline, Bool(false)).value());
    verifier.Verify(f);
    return f;
  };
  return tvm::tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                                  "tl.VerifyParallelToPTO", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.VerifyParallelToPTO",
                        VerifyParallelToPTO);
}

} // namespace transform

} // namespace tl

} // namespace tvm

/*!
 * \file pto_parallel_layout.cc
 * \brief PTO lane-layout construction for T.Parallel units.
 */

#include "pto_parallel_layout.h"

#include <tvm/runtime/logging.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>

#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../transform/parallel_to_pto_utils.h"
#include "pto_index_analysis.h"

namespace tvm {
namespace tl {
namespace pto {

using namespace tirx;
using ffi::Array;

namespace {

// Collect the T.Parallel loop variables in the same traversal order used by
// the generic parallel operator: outermost first, descending through the whole
// body (including serial loops between parallel layers).
class PtoParallelLoopCollector : public tirx::StmtExprVisitor {
public:
  Array<IterVar> loop_vars;

  void VisitStmt_(const ForNode *op) final {
    if (op->kind == ForKind::kParallel) {
      loop_vars.push_back(IterVar(Range(op->min, op->extent), op->loop_var,
                                  IterVarType::kDataPar));
    }
    tirx::StmtExprVisitor::VisitStmt_(op);
  }
};

// Layout-inference code reports construct-time failures as
// LoopLayoutInjectiveException (the type LayoutInference catches to discard
// an attempt), while the shared padding helper speaks PtoAnalysisError;
// translate here so all three call sites share one helper.
std::pair<int64_t, int64_t> CheckedPaddingForInference(int64_t extent,
                                                       int64_t lanes) {
  try {
    return CheckedPtoPadding(extent, lanes);
  } catch (const PtoAnalysisError &err) {
    throw LoopLayoutInjectiveException(err.what());
  }
}

bool ShouldVectorizeInnerAxis(const For &root, const Var &iv, const Var &jv,
                              int64_t M, int64_t N, int64_t lanes,
                              const ParallelUnitChecks &checks) {
  // The outer Parallel carries the annotation for the adjacent pair.
  const auto *inner_loop = root->body.as<ForNode>();
  if (!inner_loop || inner_loop->kind != ForKind::kParallel)
    throw LoopLayoutInjectiveException(
        "[PTO layout inference] the two Parallel loops must be adjacent");

  PtoInverseMapping common_mapping;
  common_mapping.lanes = lanes;
  common_mapping.is_2d = true;
  common_mapping.outer_var = iv;
  common_mapping.inner_var = jv;
  common_mapping.outer_extent = M;
  common_mapping.inner_extent = N;

  struct Candidate {
    ParallelUnitCost cost;
    int64_t chunk_count = 0;
    std::string rejection_reason;
  };
  auto analyze_candidate = [&](bool select_inner) {
    Candidate candidate;
    const int64_t selected_extent = select_inner ? N : M;
    const Var &selected_var = select_inner ? jv : iv;
    const int64_t kept_extent = select_inner ? M : N;
    const int64_t padded =
        CheckedPaddingForInference(selected_extent, lanes).second;
    candidate.chunk_count = padded / lanes;
    if (kept_extent > std::numeric_limits<int32_t>::max() / padded) {
      candidate.rejection_reason =
          "padded flattened extent overflows the int32 index space";
      return candidate;
    }
    const DataType dtype = selected_var.dtype();
    Var lane("probe_lane", dtype);
    Var q("probe_q", dtype);
    PrimExpr inverse = q * IntImm(dtype, lanes) + lane;
    PtoInverseMapping mapping = common_mapping;
    mapping.lane_var = lane;
    mapping.chunk_var = q;
    mapping.logical_extent = selected_extent;
    mapping.padded_extent = padded;
    mapping.chunk_count = candidate.chunk_count;
    mapping.tail_lanes = selected_extent % lanes;
    mapping.index_expr = inverse;
    mapping.select_inner = select_inner;
    try {
      candidate.cost = checks.Check(inner_loop->body, selected_var, mapping);
    } catch (const PtoAnalysisError &err) {
      candidate.rejection_reason = err.what();
    }
    return candidate;
  };

  Candidate inner = analyze_candidate(true);
  Candidate outer = analyze_candidate(false);
  if (inner.rejection_reason.empty() && outer.rejection_reason.empty()) {
    const auto inner_cost =
        std::make_tuple(inner.cost.one_lane_ops, M * inner.chunk_count,
                        inner.cost.indexed_loads + inner.cost.indexed_stores,
                        inner.cost.indexed_stores);
    const auto outer_cost =
        std::make_tuple(outer.cost.one_lane_ops, N * outer.chunk_count,
                        outer.cost.indexed_loads + outer.cost.indexed_stores,
                        outer.cost.indexed_stores);
    if (inner_cost != outer_cost) {
      return inner_cost < outer_cost;
    }
    return N != 1 || M == 1;
  }
  if (inner.rejection_reason.empty()) {
    return true;
  }
  if (outer.rejection_reason.empty()) {
    return false;
  }
  std::ostringstream oss;
  oss << "[PTO layout inference] the 2D unit has no vectorizable dimension (M="
      << M << ", N=" << N << ", L=" << lanes << "): inner (j) -> "
      << inner.rejection_reason << "; outer (i) -> " << outer.rejection_reason;
  throw LoopLayoutInjectiveException(oss.str());
}

} // namespace

// PTO SIMD lane layout: logical points of the parallel loop are distributed
// over [0, L) lanes. The flattened logical index is
//   1D:      t = i
//   2D:      t = i * N + j (j vectorized) or t = j * M + i (i vectorized)
// with lane = t % L and per-lane chunk position p = t // L; forward_index
// holds p. vectorize_size is fixed at 1 — the per-thread SIMT vector-width
// selection does not apply.
//
// Check each 2D mapping against the same unit contract as Verify. A 1D
// mapping has no alternative axis and is validated by Verify alone.
Fragment InferPtoParallelLayout(const For &root, const Range &lane_bounds,
                                const ParallelUnitChecks &checks) {
  PtoParallelLoopCollector loop_collector;
  loop_collector(root);
  const Array<IterVar> &loop_vars = loop_collector.loop_vars;

  const int64_t *lanes_ptr = as_const_int(lane_bounds->extent);
  ICHECK(lanes_ptr != nullptr && *lanes_ptr > 0)
      << "[PTO layout inference] lane count must be a positive compile-time "
         "constant, got "
      << lane_bounds->extent;
  int64_t lanes = *lanes_ptr;

  // Loop extents must be compile-time constants. Keep the
  // int64 value: narrowing here would silently truncate large static
  // extents.
  std::vector<int64_t> extents;
  for (const auto &iv : loop_vars) {
    const int64_t *ext = as_const_int(iv->dom->extent);
    ICHECK(ext != nullptr && *ext > 0)
        << "[PTO layout inference] requires positive compile-time constant "
           "loop "
           "extents, got "
        << iv->dom->extent << " for loop " << iv->var->name_hint;
    ICHECK(is_zero(iv->dom->min))
        << "[PTO layout inference] requires loop min = 0, got " << iv->dom->min
        << " for loop " << iv->var->name_hint;
    extents.push_back(*ext);
  }
  ICHECK(loop_vars.size() == 1u || loop_vars.size() == 2u)
      << "[PTO layout inference] supports a 1D T.Parallel or a two-layer "
         "Parallel nest; got "
      << loop_vars.size() << " layers";

  // 1D mapping: t = i, lane = i % L,
  // forward_index = [i // L]. A non-divisible extent E is padded to
  // P = ceil(E/L)*L in the *fragment input space only* — the IterVar extent
  // below is the padded one, while buffer addresses keep using the real
  // extents/strides (the tail's readable range is a caller precondition).
  DataType idx_dtype = loop_vars[0]->var.dtype();
  PrimExpr flattened;
  // The forward vars handed to the Fragment constructor: the selected
  // dimension's IterVar is padded up to P so the thread extent L times the
  // chunk extent P/L covers the padded input space bijectively; the kept
  // dimension keeps its original extent.
  Array<IterVar> frag_vars;
  if (loop_vars.size() == 1u) {
    const int64_t E = extents[0];
    const auto [pad, P] = CheckedPaddingForInference(E, lanes);
    frag_vars = loop_vars;
    if (pad != 0) {
      // Reuse the loop var; only the input-space extent is padded.
      frag_vars.Set(0, IterVar(Range::FromMinExtent(make_zero(idx_dtype),
                                                    IntImm(idx_dtype, P)),
                               loop_vars[0]->var, IterVarType::kDataPar));
    }
    flattened = frag_vars[0]->var;
  } else {
    // 2D mapping: the vectorized dimension is
    // chosen from the buffer accesses (indices + strides), then the
    // logical space is flattened as t = i * P_N + j (j vectorized) or
    // t = j * P_M + i (i vectorized), where P_* is the *padded* selected
    // extent — the flattened global position p lives in [0, K*Q*L) over the
    // padded input space. Both extents stay compile-time constants.
    const int64_t M = extents[0];
    const int64_t N = extents[1];
    const Var &i_var = loop_vars[0]->var;
    const Var &j_var = loop_vars[1]->var;
    const bool select_inner =
        ShouldVectorizeInnerAxis(root, i_var, j_var, M, N, lanes, checks);
    const int64_t sel_extent = select_inner ? N : M;
    // Shared checked padding for the selected dimension.
    const auto [pad, P_sel] = CheckedPaddingForInference(sel_extent, lanes);
    frag_vars = loop_vars;
    if (pad != 0) {
      frag_vars.Set(select_inner ? 1 : 0,
                    IterVar(Range::FromMinExtent(make_zero(idx_dtype),
                                                 IntImm(idx_dtype, P_sel)),
                            select_inner ? j_var : i_var,
                            IterVarType::kDataPar));
    }
    flattened = select_inner ? i_var * IntImm(idx_dtype, P_sel) + j_var
                             : j_var * IntImm(idx_dtype, P_sel) + i_var;
  }
  PrimExpr lane = FloorMod(flattened, IntImm(idx_dtype, lanes));
  PrimExpr chunk = FloorDiv(flattened, IntImm(idx_dtype, lanes));
  Var rep_var;
  IterVar rep_iter =
      IterVar(Range::FromMinExtent(make_zero(idx_dtype), IntImm(idx_dtype, 1)),
              rep_var, IterVarType::kDataPar);
  auto fragment = Fragment(frag_vars, {chunk}, lane, rep_iter)
                      ->BindThreadRange(lane_bounds);

  // The fragment must not only be forward-injective: Vectorize consumes it
  // through Fragment::InverseWithLevel, so a layout that cannot be inverted
  // with the expected level has to fail here, closest to its construction,
  // not deep inside the vectorize pass.
  try {
    auto inverse_info = fragment->InverseWithLevel(
        /*require_padding_guard=*/false);
    ICHECK(inverse_info.second == arith::IterMapLevel::Bijective)
        << "[PTO layout inference] PTO lane layout must invert at "
           "Bijective level, got "
        << static_cast<int>(inverse_info.second) << " for "
        << fragment->DebugOutput();
  } catch (const ffi::Error &err) {
    std::ostringstream oss;
    oss << "[PTO layout inference] lane layout cannot be inverted by "
           "InverseWithLevel: "
        << fragment->DebugOutput() << "\n  error: " << err.what()
        << "\n  loop AST: " << root;
    throw LoopLayoutInjectiveException(oss.str());
  }

  return fragment;
}

} // namespace pto
} // namespace tl
} // namespace tvm

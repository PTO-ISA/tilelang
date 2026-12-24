/*!
 * \file pto_index_analysis.h
 * \brief Low-level read-only index/address analysis shared by PTO lane-layout
 * planning and the PTO Verify/Vectorize consumers.
 *
 * These helpers are the single implementation of the bind-alias resolution
 * rules (cycle/depth failure, expression-size budget, loaded-value identity)
 * and the address-node whitelist; planning and consuming code must not
 * re-derive their own variants.
 */

#ifndef TVM_TL_ASCEND_LAYOUT_PTO_INDEX_ANALYSIS_H_
#define TVM_TL_ASCEND_LAYOUT_PTO_INDEX_ANALYSIS_H_

#include <tvm/tirx/expr.h>
#include <tvm/tirx/stmt.h>

#include <functional>
#include <stdexcept>
#include <string>
#include <utility>

namespace tvm {
namespace tl {
namespace pto {

using ffi::Map;
using ffi::Optional;
using tirx::Var;
using tirx::VarNode;

// Layout checks the candidate in its loop. Verify and Vectorize also
// require a proven ordinary scalar allocation in the enclosing VF.
using ScalarSlotPredicate = std::function<bool(const tirx::Buffer &)>;
// Layout checks the resolved RHS against the candidate axis. The consumers
// check the saved value's representation in their lexical ValueScope.
using ScalarOffsetPredicate =
    std::function<bool(const Var &, const PrimExpr &)>;

/*! Error type thrown by the shared analysis on unsupported input; both
 * passes translate it into their own diagnostics. */
class PtoAnalysisError : public std::runtime_error {
public:
  explicit PtoAnalysisError(const std::string &msg) : std::runtime_error(msg) {}
};

/*! Substitute `from` -> `to` inside an expression tree. */
PrimExpr SubstituteVar(const PrimExpr &expr, const VarNode *from, PrimExpr to);

/*! Resolve Bind aliases inside an index expression recursively with a
 * visited set (cycle-safe) and a depth guard that *rejects* instead of
 * silently stopping. Returns nullopt when a chain exceeds the
 * resolution limit; the caller must reject the access. */
Optional<PrimExpr>
ResolveIndexAliases(const PrimExpr &index, const Map<Var, PrimExpr> &bind_env,
                    const ScalarSlotPredicate &is_scalar_slot = {},
                    const ScalarOffsetPredicate &is_scalar_offset = {});

// Only the view fields used to compute this address. For example, [0, j]
// does not use stride[0] or the trailing shape of a compact 2D view.
ffi::Array<PrimExpr> PtoAddressMetadata(const tirx::Buffer &buffer,
                                        const ffi::Array<PrimExpr> &indices);

// Locally admissible pure calls in scalar indices and loop bounds. Callers
// still check every operand, its lane use and any underlying memory access.
bool IsSupportedScalarCall(const tirx::CallNode *op);

/*! Check whether an address/index expression only uses supported
 * nodes: coordinate arithmetic over loop/bound vars, constants,
 * casts and pure intrinsics are allowed. A verified ordinary integer slot
 * that is immutable in this unit may supply a uniform offset. Other loads
 * (data-dependent addresses) and opaque or side-effecting calls
 * (call_extern etc.) are rejected because collapsing them to one
 * evaluation per chunk changes the program's evaluation behavior. */
bool IsSupportedAddressExpr(const PrimExpr &expr,
                            const ScalarSlotPredicate &is_scalar_slot = {});

/*! Compute the padded fragment-input extent P = ceil(E / lanes) * lanes with
 * the shared overflow guard. The final execution space is int32-bounded
 * (the PTO lane loop uses int32 indices), so an extent above the int32
 * range is rejected before the padding addition could overflow int64.
 * Returns the pair (pad, padded); throws PtoAnalysisError with a
 * classified reason on rejection. The callers translate the error into
 * their own diagnostics. */
std::pair<int64_t, int64_t> CheckedPtoPadding(int64_t extent, int64_t lanes);

} // namespace pto
} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_LAYOUT_PTO_INDEX_ANALYSIS_H_

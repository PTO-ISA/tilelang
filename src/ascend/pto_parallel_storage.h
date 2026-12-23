/*!
 * \file pto_parallel_storage.h
 * \brief Classify ordinary local storage across all units of a PTO SIMD_VF.
 */
#ifndef TVM_TL_ASCEND_PTO_PARALLEL_STORAGE_H_
#define TVM_TL_ASCEND_PTO_PARALLEL_STORAGE_H_

#include <tvm/arith/analyzer.h>
#include <tvm/tirx/stmt.h>
#include <unordered_map>
#include <unordered_set>

namespace tvm::tl::pto {

class ValueScope;
enum class ValueKind { kScalar, kOneLaneVmi, kVectorVmi };

// Layout needs only ownership. Verify and Vectorize independently refine
// the same allocation facts using the lexical scope at each VF entry.
class ParallelStorageQuery {
public:
  void Build(const tirx::Stmt &body);
  void Infer(const tirx::SBlockNode *vf, const ValueScope &entry,
             int64_t lanes);
  ValueKind Kind(const tirx::Var &data) const {
    auto it = locals_.find(data.get());
    return it == locals_.end() ? ValueKind::kScalar : it->second.kind;
  }
  bool IsPromoted(const tirx::Var &data) const {
    return Kind(data) != ValueKind::kScalar;
  }
  bool IsOrdinary(const tirx::Buffer &buffer) const;
  const ffi::Array<tirx::Buffer> &Allocations(const tirx::SBlockNode *vf) const;
  void CheckSlot(const tirx::Buffer &buffer,
                 const ffi::Array<PrimExpr> &indices, arith::Analyzer *analyzer,
                 const ffi::Map<tirx::Var, PrimExpr> &binds = {}) const;
  void ValidateUses(const tirx::Stmt &body) const;

private:
  struct Local {
    tirx::Buffer buffer;
    const tirx::SBlockNode *vf;
    ValueKind kind = ValueKind::kScalar;
  };
  std::unordered_map<const tirx::VarNode *, Local> locals_;
  std::unordered_set<const tirx::SBlockNode *> automatic_;
  std::unordered_map<const tirx::SBlockNode *, ffi::Array<tirx::Buffer>>
      allocations_;
};
} // namespace tvm::tl::pto
#endif

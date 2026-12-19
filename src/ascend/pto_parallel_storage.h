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

// Compute from the current TIR in each pass. A slot written in any automatic
// Parallel has a lane value even in units which only read it.
class ParallelStorageQuery {
public:
  void Build(const tirx::Stmt &body);
  bool IsPrivate(const tirx::Var &data) const {
    return written_.count(data.get());
  }
  bool IsOrdinary(const tirx::Buffer &buffer) const;
  const ffi::Array<tirx::Buffer> &
  PrivateAllocations(const tirx::SBlockNode *vf) const;
  void CheckSlot(const tirx::Buffer &buffer,
                 const ffi::Array<PrimExpr> &indices, arith::Analyzer *analyzer,
                 const ffi::Map<tirx::Var, PrimExpr> &binds = {}) const;
  void ValidateUses(const tirx::Stmt &body) const;

private:
  struct Local {
    tirx::Buffer buffer;
    const tirx::SBlockNode *vf;
  };
  std::unordered_map<const tirx::VarNode *, Local> locals_;
  std::unordered_set<const tirx::VarNode *> written_;
  std::unordered_map<const tirx::SBlockNode *, ffi::Array<tirx::Buffer>>
      private_;
};
} // namespace tvm::tl::pto
#endif

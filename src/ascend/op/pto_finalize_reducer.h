// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.
#ifndef TVM_TL_ASCEND_OP_PTO_FINALIZE_REDUCER_H_
#define TVM_TL_ASCEND_OP_PTO_FINALIZE_REDUCER_H_
#include "op/reducer.h"
#include <tvm/tirx/op.h>
namespace tvm {
namespace tl {

// Both inference and materialization derive the compact result order from
// the solved contribution layout. Buffer addresses are checked at use sites.
struct PtoReducerLayoutPlan {
  int64_t combine;
  int64_t batch;
  Layout results;
};

inline PtoReducerLayoutPlan PlanPtoReducerLayout(const PartialFragment &layout,
                                                 int64_t lanes) {
  arith::Analyzer analyzer;
  ICHECK_EQ(layout->InputDim(), 1);
  auto combine = as_const_int(layout->CombineSize());
  ICHECK(combine && *combine > 0 && lanes % *combine == 0)
      << "PTO reducer contribution width must divide VL";
  int64_t batch = lanes / *combine;
  PrimExpr outputs = layout->InputShape()[0];
  Var output("output", DataType::Int(32));
  Var replica("contribution", DataType::Int(32));
  analyzer.Bind(output, Range::FromMinExtent(Integer(0), outputs));
  analyzer.Bind(replica, Range::FromMinExtent(Integer(0), Integer(*combine)));
  auto slot = layout->Forward({output});
  ICHECK(slot.size() == 1 &&
         analyzer.CanProveEqual(slot[0], floordiv(output, Integer(batch))) &&
         analyzer.CanProveEqual(layout->ReplicateExtent(), Integer(*combine)) &&
         analyzer.CanProveEqual(
             layout->ForwardThread({output}, replica),
             floormod(output, Integer(batch)) * Integer(*combine) + replica))
      << "PTO reducer contribution layout does not map to compact result "
         "groups";
  PrimExpr slots = analyzer.Simplify(ceildiv(outputs, Integer(batch)));
  Layout results({slots, Integer(batch)},
                 {InputPlaceholder(0) * Integer(batch) + InputPlaceholder(1)});
  return {*combine, batch, results};
}

class PtoFinalizeReducerOpNode : public TileOperatorNode {
public:
  BufferRegion accumulator;
  BufferRegion result;
  ffi::Optional<BufferRegion> seed;
  ReducerV2OpType op;
  ffi::Array<Integer> plan_steps;
  PartialFragment contribution_layout;
  Layout result_layout;
  Stmt Lower(const LowerArgs &, arith::Analyzer *) const override;
  LayoutMap InferLayout(const LayoutInferArgs &, InferLevel) const override;
  TileOperator Clone() const override;
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.PtoFinalizeReducerOp",
                                    PtoFinalizeReducerOpNode, TileOperatorNode);
  static void RegisterReflection() {
    namespace refl = tvm::ffi::reflection;
    refl::ObjectDef<PtoFinalizeReducerOpNode>()
        .def_ro("accumulator", &PtoFinalizeReducerOpNode::accumulator)
        .def_ro("result", &PtoFinalizeReducerOpNode::result)
        .def_ro("seed", &PtoFinalizeReducerOpNode::seed)
        .def_ro("plan_steps", &PtoFinalizeReducerOpNode::plan_steps)
        .def_ro("contribution_layout",
                &PtoFinalizeReducerOpNode::contribution_layout)
        .def_ro("result_layout", &PtoFinalizeReducerOpNode::result_layout);
  }
};
class PtoFinalizeReducerOp : public TileOperator {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(PtoFinalizeReducerOp, TileOperator,
                                             PtoFinalizeReducerOpNode);
  PtoFinalizeReducerOp(ffi::Array<PrimExpr> args,
                       ffi::Map<ffi::String, ffi::ObjectRef> annotations);
  static const Op &Get();
};
} // namespace tl
} // namespace tvm
#endif

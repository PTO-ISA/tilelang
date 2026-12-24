#include "ascend/pto_parallel_storage.h"

#include "ascend/layout/pto_index_analysis.h"
#include "ascend/transform/parallel_to_pto_utils.h"
#include "ascend/transform/vmi_alloc.h"
#include "op/builtin.h"
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>

namespace tvm::tl::pto {
using namespace tirx;
using namespace ffi;

bool ParallelStorageQuery::IsOrdinary(const Buffer &buffer) const {
  return locals_.count(buffer->data.get());
}

void ParallelStorageQuery::Build(const Stmt &body) {
  locals_.clear();
  automatic_.clear();
  allocations_.clear();
  vmi::AllocMarkers markers;
  vmi::CollectAllocMarkers(body, &markers, "PTO Parallel storage");

  class Collector : public StmtVisitor {
  public:
    Collector(ParallelStorageQuery *query, const vmi::AllocMarkers &markers)
        : query(query), markers(markers) {}

    void Add(const Buffer &buffer) {
      if ((buffer.scope() != "local.var" && buffer.scope() != "local") ||
          !buffer->dtype.is_scalar() || markers.kinds.count(buffer->data))
        return;
      auto [it, inserted] =
          query->locals_.emplace(buffer->data.get(), Local{buffer, vf});
      if (inserted) {
        if (vf)
          query->allocations_[vf].push_back(buffer);
      } else
        ICHECK(it->second.vf == vf && it->second.buffer.same_as(buffer))
            << "PTO Parallel conflicting allocations for " << buffer->name;
    }
    void VisitStmt_(const SBlockNode *op) final {
      auto saved = vf;
      if (op->name_hint == "SIMD_VF") {
        vf = op;
        if (ScanPtoRegion(op->body).has_any_parallel)
          query->automatic_.insert(vf);
      }
      for (const Buffer &b : op->alloc_buffers)
        Add(b);
      StmtVisitor::VisitStmt_(op);
      vf = saved;
    }
    void VisitStmt_(const AllocBufferNode *op) final { Add(op->buffer); }
    void VisitStmt_(const ForNode *op) final {
      bool saved = parallel;
      if (vf && !parallel && op->kind == ForKind::kParallel &&
          !UsesExplicitSIMD(op->body))
        parallel = true;
      StmtVisitor::VisitStmt_(op);
      parallel = saved;
    }
    void VisitStmt_(const BufferStoreNode *op) final {
      if (!parallel)
        return;
      auto it = query->locals_.find(op->buffer->data.get());
      if (it != query->locals_.end() && it->second.vf == vf)
        it->second.kind = ValueKind::kVectorVmi;
    }
    ParallelStorageQuery *query;
    const vmi::AllocMarkers &markers;
    const SBlockNode *vf = nullptr;
    bool parallel = false;
  };
  Collector collector(this, markers);
  collector(body);
}

const Array<Buffer> &
ParallelStorageQuery::Allocations(const SBlockNode *vf) const {
  static const Array<Buffer> empty;
  auto it = allocations_.find(vf);
  return it == allocations_.end() ? empty : it->second;
}

void ParallelStorageQuery::Infer(const SBlockNode *vf, const ValueScope &entry,
                                 int64_t lanes) {
  if (!automatic_.count(vf) || Allocations(vf).empty())
    return;
  // Parallel stores were seeded at full width by Build. Revisit only the
  // surrounding statements: a loop back edge can widen an earlier read.
  class Scan : public StmtVisitor {
  public:
    Scan(ParallelStorageQuery *storage, const SBlockNode *vf,
         const ValueScope &entry, int64_t lanes)
        : storage(storage), vf(vf), scope(entry) {
      region.lanes = lanes;
    }
    bool changed = false;

  private:
    ValueKind Kind(const PrimExpr &expr) {
      return InferValueKind(
          expr, {scope, no_axis, region, &analyzer, {}, false, storage});
    }
    void VisitStmt(const Stmt &stmt) final {
      auto saved = scope;
      bool flat = scope.Enter(stmt);
      StmtVisitor::VisitStmt(stmt);
      if (!flat)
        scope = std::move(saved);
    }
    void VisitStmt_(const ForNode *op) final {
      if (op->kind != ForKind::kParallel)
        VisitStmt(op->body);
    }
    void VisitStmt_(const BindNode *op) final {
      scope.Define(op->var, Kind(op->value));
    }
    void VisitStmt_(const IfThenElseNode *op) final {
      auto parent = control;
      control = std::max(parent, Kind(op->condition));
      auto before = scope;
      VisitStmt(op->then_case);
      scope = std::move(before);
      if (op->else_case.defined())
        VisitStmt(op->else_case.value());
      control = parent;
    }
    void VisitStmt_(const BufferStoreNode *op) final {
      auto it = storage->locals_.find(op->buffer->data.get());
      if (it == storage->locals_.end() || it->second.vf != vf)
        return;
      auto &current = it->second.kind;
      if (current == ValueKind::kVectorVmi)
        return;
      auto next = std::max(control, Kind(op->value));
      if (next > current) {
        current = next;
        changed = true;
      }
    }
    ParallelStorageQuery *storage;
    const SBlockNode *vf;
    ValueScope scope;
    ValueKind control = ValueKind::kScalar;
    PtoInverseMapping region;
    Var no_axis;
    arith::Analyzer analyzer;
  };
  // Each mutable slot can only rise twice in this finite ordering.
  while (true) {
    Scan scan(this, vf, entry, lanes);
    scan(vf->body);
    if (!scan.changed)
      break;
  }
}

void ParallelStorageQuery::CheckSlot(const Buffer &b,
                                     const Array<PrimExpr> &indices,
                                     arith::Analyzer *analyzer,
                                     const Map<Var, PrimExpr> &binds) const {
  const Buffer &a = locals_.at(b->data.get()).buffer;
  ICHECK(a->shape.size() == 1 && analyzer->CanProveEqual(a->shape[0], 1))
      << "PTO Parallel ordinary storage requires shape (1,): " << b->name
      << " has shape " << a->shape;
  ICHECK(indices.size() == 1 && b->shape.size() == 1 &&
         analyzer->CanProveEqual(b->shape[0], 1) && a->dtype.is_scalar() &&
         a->dtype == b->dtype && a.scope() == b.scope() &&
         analyzer->CanProveEqual(a->elem_offset, b->elem_offset) &&
         a->strides.size() == b->strides.size() &&
         (a->strides.empty() ||
          analyzer->CanProveEqual(a->strides[0], b->strides[0])))
      << "PTO Parallel incompatible ordinary access view: " << b->name;
  auto idx = ResolveIndexAliases(indices[0], binds);
  ICHECK(idx.defined() && IsSupportedAddressExpr(idx.value()) &&
         is_zero(analyzer->Simplify(idx.value())))
      << "PTO Parallel ordinary slot must be constant zero: " << b->name;
}

// Only converting VFs restrict external writes. Check escapes across all VFs.
// A private address cannot escape the replacement of its scalar allocation.
void ParallelStorageQuery::ValidateUses(const Stmt &body) const {
  if (locals_.empty())
    return;
  class Uses : public StmtExprVisitor {
  public:
    explicit Uses(const ParallelStorageQuery *query) : query(query) {}
    void VisitStmt_(const SBlockNode *op) final {
      auto saved = vf;
      if (op->name_hint == "SIMD_VF")
        vf = op;
      StmtExprVisitor::VisitStmt_(op);
      vf = saved;
    }
    void Check(const VarNode *data, bool write) {
      auto it = query->locals_.find(data);
      if (it == query->locals_.end())
        return;
      const auto *owner = it->second.vf;
      if (write && query->automatic_.count(vf) && !owner) {
        LOG(FATAL) << "[VerifyParallelToPTO] memory access: "
                   << "external ordinary storage write: "
                   << it->second.buffer->name;
      }
      if (owner) {
        ICHECK(owner == vf) << "PTO Parallel local used outside its SIMD_VF: "
                            << it->second.buffer->name;
      }
    }
    void VisitStmt_(const BufferStoreNode *op) final {
      Check(op->buffer->data.get(), /*write=*/true);
      StmtExprVisitor::VisitStmt_(op);
      if (op->predicate.defined())
        VisitExpr(op->predicate.value());
    }
    void VisitExpr_(const BufferLoadNode *op) final {
      Check(op->buffer->data.get(), /*write=*/false);
      StmtExprVisitor::VisitExpr_(op);
      if (op->predicate.defined())
        VisitExpr(op->predicate.value());
    }
    void VisitExpr_(const CallNode *op) final {
      // Region destinations and writable pointers encode a write without
      // a BufferStore. Their access masks use bit 1 for write permission.
      auto may_write = [&](size_t index) {
        const auto *mask = op->args[index].as<IntImmNode>();
        return !mask || (mask->value & 2);
      };
      if (op->op.same_as(builtin::tvm_access_ptr()) && op->args.size() == 5) {
        Check(op->args[1].as<VarNode>(), may_write(4));
      } else if (!op->args.empty() && (op->op.same_as(tl::region()) ||
                                       op->op.same_as(tl::access_ptr()) ||
                                       op->op.same_as(builtin::address_of()))) {
        if (const auto *load = op->args[0].as<BufferLoadNode>()) {
          ICHECK(!IsProtected(load->buffer->data.get()))
              << "PTO Parallel private address escape: " << load->buffer->name;
          // address_of has no read-only contract.
          size_t index = op->op.same_as(tl::region()) ? 1 : 2;
          Check(load->buffer->data.get(),
                op->args.size() <= index || may_write(index));
        }
      }
      StmtExprVisitor::VisitExpr_(op);
    }
    bool IsProtected(const VarNode *data) const {
      auto it = query->locals_.find(data);
      return it != query->locals_.end() &&
             query->automatic_.count(it->second.vf);
    }
    void VisitExpr_(const VarNode *op) final {
      ICHECK(!IsProtected(op))
          << "PTO Parallel private address escape: " << op->name_hint;
    }
    const ParallelStorageQuery *query;
    const SBlockNode *vf = nullptr;
  };
  Uses(this)(body);
}
} // namespace tvm::tl::pto

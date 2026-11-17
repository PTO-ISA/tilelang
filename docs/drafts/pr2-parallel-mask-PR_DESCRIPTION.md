# PR2 Parallel mask PR 描述草稿

## 正式提交 PR 前必须删除

**临时交付材料：正式上库提交 PR 前，必须从最终 PR 差异中删除本交付报告和 PR 描述草稿。** 两份文件随本地代码提交保存，供交付检查和准备 PR 使用。先将草稿正文复制到 PR 描述，再删除以下文件，并将删除操作纳入后续提交：

- `docs/drafts/pr2-parallel-mask-DELIVERY.md`
- `docs/drafts/pr2-parallel-mask-PR_DESCRIPTION.md`

在仓库根目录执行：

```bash
git rm docs/drafts/pr2-parallel-mask-DELIVERY.md \
  docs/drafts/pr2-parallel-mask-PR_DESCRIPTION.md
```

发布前检查最终 PR 差异，确认不再包含这两份文件。

## 建议标题

feat(pto-parallel): lower structured control flow with masks

## PR 描述正文

Structured `if` statements inside PTO `T.Parallel` now retain their source order and use branch masks for stores. This removes destination readbacks for missing branches and supports nested `if`/runtime `T.serial`, while preserving condition and Bind snapshots. Scalar conditions retain scalar control flow. The pipeline is now `VerifyParallelToPTO → VectorizeParallelToPTO`; the Legalize pass and obsolete Select pairing, alias snapshot planning and predicate proof helpers are removed.

Min/Max retain ordered comparison and value-selection semantics, including NaN and signed zero. The change remains within the existing scalar/VL and continuous UB support. Private storage, one-lane values, indexed access and reducers remain separate integrations.

Validation: rebuilt TileLang; 162 host tests passed; selected device tests finished with 14 passed and 1 expected failure (#1766), with no other skips or failures. Pre-commit passed. The 11 successful generated PTODSL kernels match the previous run byte for byte. Host structure/diagnostic tests and device numerical tests cover branch masks, snapshots, Serial nesting, tail sentinels, routing and existing Parallel behavior. Tests use a locally built PTOAS whose vector object compilation disables BiSheng UBDSE (`-mllvm -cce-vf-enable-ub-dead-st-elimination=false`). The underlying BiSheng bug and PTOAS workaround are tracked in https://github.com/hw-native-sys/PTOAS/issues/1762. A CI toolchain containing that workaround or a verified BiSheng fix is required.

Shared-root comparisons with different mask granularities remain under discussion in https://github.com/hw-native-sys/PTOAS/issues/1766. The numerical regression is retained with strict xfail limited to the known b16/b32 compiler diagnostic; other errors fail, and a fully passing test produces strict XPASS to request removal of the marker.

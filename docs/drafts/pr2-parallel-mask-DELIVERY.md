# PR2 Parallel mask 交付报告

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

## 当前状态

交付分支为 `feat/pto-parallel-mask-control-flow`（原名 `codex/pr3900-mask`），推送目标为 `pto` 远端的 `PTO-ISA/tilelang` 仓库，代码基线为 `ea571d8fd859f55eb93f500f6e7840888b07a185`。本次提交包含 PR2 mask 改造、回归测试及两份临时文档，保留此前工作区改动。实现范围按《T.Parallel 对接 PTO：基于 mask 的控制流实现方案》第 1.4、3.1 节限定，完成第 3 章对应修改和旧代码清理，按第 4.1、4.3、4.4 节验证；第 4.2 节留待后续专项集成。

原始日志、测试脚本、代码差异快照及审计文件保存在本机 `/home/qukelin/projects/local_notes/parallel-mask-delivery-20261116`。下文未注明目录的产物文件名均相对此目录；它们没有随本次代码提交入库。

PR2 在现有 scalar/VL、连续 UB 访问范围内使用 mask 支持控制流。PTOAS 混合粒度需求由 [#1766](https://github.com/hw-native-sys/PTOAS/issues/1766) 跟踪，待讨论确定需求及方案；本次不实现 PTOAS 粒度修复。

用户已确认：混合粒度回归仅在已知 b16/b32 编译诊断下记为预期失败；其他错误正常失败，完整编译、执行与数值验证通过时严格 XPASS，提示移除标记。XFAIL 需要实际尝试编译，不是跳过该用例。原失败证据保存在 `/home/qukelin/projects/local_notes/parallel-mask-followup-20261116/mixed-width-failure/`，XFAIL 不计为功能通过。

## 本次收尾

已完成代码检视，由负责实现监督的同一 agent 执行，范围、发现及修正见 [CODE_REVIEW.md](/home/qukelin/projects/local_notes/parallel-mask-delivery-20261116/CODE_REVIEW.md)。本次没有另安排独立 reviewer。

- 复查根 mask、分支 mask 与恢复、条件/Bind 快照、If/Serial 嵌套、Min/Max 和源访问顺序；未发现需要新增主体转换逻辑的问题。
- 重新核对 PR3900 远端 head 为 `ea571d8fd859f55eb93f500f6e7840888b07a185`，与工作树基线相同，保留已有工作区改动。
- 在混合粒度用例添加 #1766 链接和受限的 strict xfail。只在编译调用的 RuntimeError 中，所有小写 `error:` 诊断均为指定 b16/b32 冲突时，转为专用异常；执行和数值检查仍保留。
- 路由测试名称移除已删除的 Legalize；修正 Serial 零次循环注释，以及 mask 编译期引用/运行时值的说明。
- 按仓库 pre-commit 配置统一 C++ 与 Python 格式。C++ 去除注释和空白后的 token 与本轮起始文件一致，见 `cpp-token-check.json`。
- 需求文档、状态记录关联 #1766，原始测试数据保留。

## 代码差异与删除清单

本次 Git 提交包含完整代码差异和新增数值测试 `testing/ascend/language/pto/test_simdvf_parallel_control_flow_run.py`。提交前保存的完整代码差异见 `tilelang-code.diff`，收尾增量见 `tilelang-incremental.diff`；这两份快照不包含临时交付文档。完整差异已通过反向应用检查；旧符号复查结果见 `cleanup.json`。修改位于 `/home/qukelin/projects/tilelang-pr3900-mask`，PTOAS 本轮没有源码改动。已验证的既有 UBDSE 规避差异另存为 `ptoas-required-ubdse.patch`，供正式工具链准备时核对。

PR2 累积删除项：

- `legalize_parallel_to_pto.cc`、`ControlFlowMutator`，以及 pipeline 调用、Python wrapper/导出与注册。
- Select 任务图及分支配对：`LoadCollector`、`TaskMask`、`PlanTask`、`AlignedTask`、`CollectPlanTasks`、`AlignArmDestinations`、`IdentityAlignment`、`EmitAlignedPairs`、`SameArmLocation`。
- 旧快照和存储来源分析：`ConditionConflictsWithWrites`、`StorageOrigins`、`CollectStorageOrigins`、`MayConflictStorage`、`CollectStores`。
- 旧 predicate 证明：`AdmitPredicates`、`NormalizePredicates`、`CheckAdmittedPredicate`、`IsProvablyTruePredicate`、`IsSafelyReevaluableValue`；替换 `CheckConditionalBranch`。
- 无用 `IsNoOpStmt`、`RefCheck`、`CheckDefinedVars`；保留当前地址和循环头分析所需状态、`CollectHandleBindTargets`、`DeadBindElim`。

## 工具链与 CI 前提

- TileLang：上述 PR3900 head 加本次提交的 mask 改造；TVM `4211874e9e4b8770fd20ad0d98ab80afd1df5028`。
- PTOAS：`/home/qukelin/projects/pto-as`，`d54c904ba87e051ca1cd7a88b19a2015e5f851dd` 加既有 UBDSE 规避，本地构建的 CLI、Python 扩展与编译器 DSO。
- CANN：`/home/qukelin/tools/CANN_9.3/cann-9.3.0`，提供 BiSheng 和运行时。验证不调用 CANN 的 PTOAS。
- 本地 PTOAS 源码版本为 0.74，但旧 CMake 缓存导致 CLI 显示 0.70。身份以提交、路径、修改及二进制哈希为准。
- UBDSE 问题由 [PTOAS #1762](https://github.com/hw-native-sys/PTOAS/issues/1762) 跟踪，当前 issue 为 open。本地规避已实现并验证；正式合入与制品发布尚未确认。原 RAW/WAW 用例正确性依赖向量对象编译阶段传入 `-mllvm -cce-vf-enable-ub-dead-st-elimination=false`。本地 PTOAS 按 `ObjectEmissionDeviceTarget::Vector` 自动添加，数值验证的 `PTO_FLAGS` 为空。

当前 PR2 的 `.github/workflows/ci.yml` 使用 `cann9.3.0-weekly.20261021-ubuntu22.04-py3.12` 镜像并沿用镜像环境，未明确安装本地 PTOAS 修复产物。本轮无法据此确认 CI 包含 UBDSE 规避，也未替换镜像或选择未经验证的工具链版本。PR/CI 验证前需提供包含该规避的 PTOAS，或已确认修复该问题的 BiSheng。

当前 PR2 已验证路径不依赖 PR 424：此前父提交与 PR 424 提交的设备结果一致，六组成功输入的 12 份 VPTO/LLVM 相同。该结论限于已测范围。

## 验证命令与结果

pre-commit 全部适用检查通过，实际文件参数见 `precommit-command.json`，结果见 `precommit.log`。XFAIL 行为的独立检查共 7 种情况均符合预期：两种已知诊断顺序为 XFAIL，混合其他诊断、其他编译错误、执行错误、数值错误仍 FAIL，完整成功为严格 XPASS。本轮实际结果：

本次提交前另对暂存内容执行 `/home/qukelin/.local/bin/pre-commit run` 和 `git diff --cached --check`，均通过，包括新增的两份临时文档。15 个代码文件的暂存差异与已验证的 `tilelang-code.diff` 逐文件一致。此次只增加文档，没有重复运行编译与设备测试。

| 检查 | 结果 |
| --- | --- |
| TileLang 重建 | 退出码 0；构建目录恢复警告后完成编译/链接 |
| 主机结构与诊断 | 162 passed，0 failed / 0 skipped，18.27 秒 |
| 设备编译与数值 | 14 passed、1 xfailed，0 failed / 0 skipped，236.40 秒 |
| #1766 | 实际编译命中已知 b16/b32 冲突，记为 XFAIL；未执行该 kernel 的数值校验 |
| 编译命令审计 | 12 次 PTOAS 均来自本地 CLI；11 次向量 BiSheng 编译全部含 UBDSE=false |
| 代码生成对照 | 11 份成功 PTODSL 与前轮对应产物逐字节一致；PTOAS CLI/扩展/DSO 哈希与前轮相同 |
| 清理与格式 | 删除项核对、完整差异反向应用检查、git diff --check、pre-commit 全部通过 |

新 TileLang 库 SHA256 为 `3a039fbf8266edb1514ed9837bde28930aa6bfe23b9d15f3a838a52b276721b5`。虽然本轮 C++ 可执行 token 没有变化，重建后的二进制哈希已变化，因此上述测试均使用新库重新运行。原始结果与路径审计见 `audit.json`、`host.log`、`device.log`、`validation/host.xml` 和 `validation/device.xml`。JUnit 用 skipped 节点记录 pytest.xfail；这里单独计为 XFAIL，普通 skip 为 0。

以下为实际执行的命令，脚本保存在 `/home/qukelin/projects/local_notes/parallel-mask-delivery-20261116`。

```bash
cmake --build /home/qukelin/projects/tilelang-pr3900-mask/build --target tilelang -j 12
bash /home/qukelin/projects/local_notes/parallel-mask-delivery-20261116/run_host.sh
bash /home/qukelin/projects/local_notes/parallel-mask-delivery-20261116/run_selected.sh
python3 /home/qukelin/projects/local_notes/parallel-mask-delivery-20261116/verify_xfail_contract.py
python3 /home/qukelin/projects/local_notes/parallel-mask-delivery-20261116/audit.py
```

`run_host.sh` 使用六个主机结构/诊断文件。`run_selected.sh` 使用控制流数值文件全部用例、原 RAW/WAW polluter 和两个 cast 代表用例；通过父/子进程检查实际 PTOAS 导入、CLI、DSO 路径，并用 strace 保存编译命令。禁用缓存并使用独立临时目录。

已有结果：前轮主机 162 passed，设备 85 passed；后续两版 PTOAS 对照均为 14 passed / 1 failed，其中失败为 #1766。详细命令和场景覆盖见 `/home/qukelin/projects/local_notes/parallel-mask-local-validation-20261116/VALIDATION.md` 与 `/home/qukelin/projects/local_notes/parallel-mask-followup-20261116/VALIDATION.md`。这些是历史结果，不替代本轮结果。

## 未执行项与原因

- #1766 的 PTOAS 修复及混合粒度数值通过：需求、方案待讨论；保留受限 XFAIL 回归。
- 第 4.2 节私有存储、one-lane、实际向量构造、indexed、reducer：按用户指定范围延期。
- 全仓 CI、其他设备/CANN、性能量化、CAModel：本轮聚焦 PR2 收尾与已知失败跟踪，不扩展验证范围。
- 全部 85 项设备回归、重复导出 VPTO/LLVM、PR 424 父版本对照：前轮已有证据；本轮 C++ 可执行 token、成功 PTODSL 和 PTOAS 二进制均已核对，仅重跑主机测试与 15 项代表设备回归。此次没有把历史 85 passed 算入新结果。
- CI 工具链更新：没有已指定、已发布且包含 UBDSE 规避的 PTOAS 制品；保留现有 CI 配置，交付依赖补丁和实测路径，不能据本地结果宣称 CI 已通过。
- PR 创建/更新、发布：本次交付特性分支，正式提交 PR 前须按文首说明删除两份临时文档。

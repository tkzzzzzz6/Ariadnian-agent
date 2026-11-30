# L4 Native SFT Implementation Plan

> **For agentic workers:** Execute inline with executing-plans; independent native-gate and notebook lifecycle work may run in parallel. Steps use checkbox syntax.

**Goal:** 生成L4校准/真实SFT试跑与完整SFT入口，实际运行可授权阶段并持久化结果。
**Architecture:** 复用phase2驱动和原生训练，native gate独立导出/计划/Drive；notebook仅配置、观察、幂等收尾。
**Tech Stack:** Python标准库、pytest、独立MS-SWIFT/Transformers环境、Colab CLI OAuth2、tmux、Drive。
**Spec:** ../specs/2026-11-30-l4-native-sft-design.md

## Global Constraints

- Issue15/PR16，当前隔离分支；原批准、旧计划/包、失败记录保留。
- 固定Gemma4E2B、bf16/r16/alpha32、8K、batch1/累积8；不自动QLoRA或截断。
- native probe仅8条原train+完整32dev、2更新、eval每步；正式128/32每臂32更新。
- native_gate与正式best/进度独立，验证门不warm start正式模型。
- 6小时/run、native1800秒、最多2次新L4申请，真实mount由本人授权。

## Review Focus

- 资源样本必须来自批准train，审核/source绑定、最坏长度、dev保持，不能复制凑数。
- 失败或缺失dev/best/reload不得放行，探针不覆盖正式计划或训练进度。
- l4_test成功归档与原校准档案分清stage契约，不放宽Base/来源守卫。
- 无挂载、重复释放、post-flush异常、替换claim不得错误释放。
- 输入包与新notebook逐字节绑定并LF；GPU unavailable保持实际未执行状态。

### Task1: 真实原生资源门

Files: `experiments/colab/native_sft_gate.py`, `tests/test_native_sft_gate.py`。
Interfaces: `prepare_gate(root, licenses)`, `run_gate(root, drive_run, licenses)`, `unpublished(root, drive_run)`；根驱动负责调度与异常归档。

- [ ] RED：train-only选择8条、确定性/长度覆盖、缺/伪审核拒绝、隔离输出、非有限/缺best拒绝。
- [ ] GREEN：新prepare/plan、原生模板、2步原生训练、完整best与有限CUDA重载。
- [ ] 定向测试及真实可用GPU验证；无GPU只记未执行。

### Task2: L4阶段接入

Files: `phase2_job.py`, `phase2_bundle.py`, 相应tests。

- [ ] RED→GREEN：允许显式L4 SFT；增加l4_test阶段图；完整SFT必须先过真实资源门。
- [ ] 导入成功l4_test原始证据并重新审核Base/seal；原校准兼容但不绕过当前native gate。
- [ ] 所有探针完整best均纳入释放检查、归档和网页状态。

### Task3: notebook与幂等释放

Files: `phase2_notebook.py`, `tests/test_phase2_notebook.py`、新notebook和文档。

- [ ] RED→GREEN：L4一体测试、L4完整SFT配置，以及缺mount/重复释放/后续异常的真实单元格行为。
- [ ] 输出新包及notebook，Drive上传/读回，不覆盖旧版本。

### Task4: 实跑与交付

- [ ] 最多两次L4申请；真实GPU/Drive核验后执行校准及试跑，达到门后再评估完整SFT预算。
- [ ] 保留实际失败/分母与可视化；完整best、归档、flush与owned资源释放记录。
- [ ] npm test、Vite、offline fixture及独立审阅；同PR提交、不合并。

## Ledger

- 用户已授权L4版本与试跑，数据实际人审已完成。当前server无活跃会话，origin/main仍b67cf0e；PR16 open、HEADafac851。

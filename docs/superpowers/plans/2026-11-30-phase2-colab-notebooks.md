# Phase2 Colab Notebooks Implementation Plan

> **For agentic workers:** Execute inline with executing-plans; independent transport/notebook work may run in parallel. Steps use checkbox syntax.

**Goal:** 可在网页观察的新校准与SFT入口，实际结果按阶段保存在Drive。
**Architecture:** phase2_job复用bounded命令、原生训练与best存储；phase2_bundle只运输明确输入；phase2_notebook仅启动/观察/释放。校准归档可按原路径恢复并重验。
**Tech Stack:** Python标准库、pytest、Colab CLI OAuth2、tmux；独立Python3.12训练环境。
**Spec:** ../specs/2026-11-30-phase2-colab-notebooks-design.md

## Global Constraints

- 同一Issue15/PR16分支；不改main或维护者工作区。新文本LF。
- 固定Gemma4E2B、bf16；校准A100/L4，SFT A100；不静默切卡。
- 数据实际人审、原生模板与完整监督检查不可绕过；不公开HF、不CPT。
- 新路径新计划；旧收据/输入哈希不可改。全部失败保持证据。
- 每run6小时，分配最多A100两次及获准L4一次，服务端会话核对后再决定重试。

## Review Focus

- 跨VM旧计划路径被重写或从不完整归档恢复，应拒绝。
- 校准未合格、来源变动或未准入仍训练，应拒绝。
- notebook观察中断后重复训练或提前释放，应拒绝。
- nested输入漏备份、归档遗漏校准或best，应有独立哈希验收。
- GPU不匹配/flush失败不能被shell返回码掩盖。

### Task 1: 精确运输与校准恢复

Files: `experiments/colab/phase2_bundle.py`, `phase2_archive.py`, `tests/test_phase2_transport.py`。
Consumes: 当前repo、review_v2、evaluation_v5、旧冻结250和评分源码、显式审核文件。
Produces: 标准可安全解包ZIP；完整轻量归档和恢复到原root的验证函数。

- [x] 写并运行拒绝遍历、漏文件/变更、重复恢复、checkpoint漏作轻量模型声明的测试（RED）。
- [x] 实现allowlist打包和原路径恢复，核对输入/源码与动态产物哈希（GREEN）。
- [x] 运行运输测试并记录结果。

### Task 2: 阶段驱动与门

Files: `phase2_job.py`, `remote_job.py`, `tests/test_phase2_job.py`。
Consumes: 运输包、校准归档、精确GPU、实际人审与许可。
Produces: `--action start|supervise|status|capture`；校准/封存/资源、两臂训练和两套评测、报告、最终收据。

- [x] 写GPU拒绝、校准失败/准入失败不训练、未完成不释放测试并观察RED。
- [x] 复用prepare_child/train/best；新套件评测不改旧scoring或250，所有输出位于.cache/paired。
- [x] 针对性测试GREEN；独立实验整套回归。

### Task 3: 网页入口与收尾

Files: `phase2_notebook.py`, `tests/test_phase2_notebook.py`, 操作docs。
Consumes: 精确Drive ZIP/SHA、mode/GPU及SFT校准归档位置/SHA。
Produces: 无密钥.ipynb；真实等待、接回观察、显式有界安全释放。

- [x] 以可执行单元格测试启动/接回、进度及失败不释放（RED→GREEN）。
- [x] 生成新notebook与固定输入包；更新README和运行说明。

### Task 4: 实跑与交付

- [x] 有界检查会话/申请卡；A100两次、L4一次均503，最终服务端0活跃会话。
- [ ] 实际GPU与Drive挂载核验后进行可授权阶段（当前无runtime，外部阻塞）。
- [x] 失败与未执行项可视化，输入包云端独立读回；无本次runtime需要释放。
- [x] npm test、Vite、offline fixture；独立审阅及针对性修复完成，不自合并。
- [x] 同PR提交更新（不自合并；提交/推送结果由控制端核验）。

## Execution ledger

- 2026-11-30: 用户已授权该方案与实际实验；新增人审尚待独立回复。CLI0.7.5 sessions核对无活跃会话。GitHub插件确认origin/main仍b67cf0e、PR16 open；本机git fetch网络失败，未变动分支或历史。
- 2026-11-30: 收到新增120/36的实际人审批准，绑定46deafb5包，完整128/32两臂导出通过；历史pending/旧批准不改写。
- 2026-11-30: 独立审阅Important问题均以RED→GREEN修复；原路径恢复、训练环境失败分母、校准完整成功门、VM独占、未知存活/中断不释放、嵌套SIGTERM清理、冻结评分绑定和动态日志快照通过。WSL真实进程清理2项、驱动16项通过。
- 2026-11-30: npm全套、Vite、offline fixture通过；最后实验回归416 passed/3 skipped/110 subtests。LF notebook绑定v3输入包，SHA c210e9d8abd9d30e2824b8bce5b2e131e0c27893564c71e1364f55209cc3998f；Drive独立下载核验16,445,590字节。GPU模型调用/更新均0。
- 2026-11-30: 通过本机既有代理执行单次git fetch成功，origin/main仍b67cf0e；未更改全局代理、分支或main。

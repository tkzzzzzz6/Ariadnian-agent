# Colab Thin Entry Implementation Plan

> **For agentic workers:** Use executing-plans inline; independent material preparation and read-only review may run in parallel. Steps use checkbox syntax.

**Goal:** 以固定GitHub/HF版本重写简短notebook，核验替代品后删除旧入口。
**Architecture:** 原数据/资产从已验证ZIP迁至HF私有材料；仓库模块承担引导、观察、释放，原训练驱动/准入/评分继续复用。
**Tech Stack:** Python标准库、pytest、Git、HF Hub、Colab、Drive；GPU依赖仍在独立实验环境。
**Spec:** ../specs/2026-11-30-colab-thin-entry-design.md

## Global Constraints

- 当前Issue15/PR16隔离分支，维护者原工作区只读；本批实际人审已经完成。
- 保留原固定模型、8K BF16 LoRA、数据和评分；不训练、不申请GPU、不公开材料。
- 代码和HF材料锁完整commit及文件SHA；不打包.env、身份、模型权重。
- 新入口测试和Drive读回后再清理旧notebook；历史有输出副本及归档先备份，删除用Trash。

## Review Focus

- 材料路径越界/符号链接/遗漏批准文件：materialize必须拒绝，旧准入仍独立执行。
- Git/HF revision不符或源码改变：准备/接回拒绝，不覆盖旧run或改写旧计划。
- 令牌流入argv/manifest/日志：只在下载阶段内存使用，后续不传递。
- 卸载Drive后重试、完整best缺失和foreign claim：迁移后仍阻止错误释放。
- 删除旧入口早于替代物验证或删除历史模型/结果：只按核验后的notebook清单操作。

### Task1: 原字节HF材料与run materialize

Files: `experiments/colab/phase2_material.py`, `tests/test_phase2_material.py`。
Interfaces: `build_material(bundle, output)`, `materialize(source, material, destination, *, provenance)`。
- [ ] RED：路径/秘密/篡改/缺文件拒绝；真实小fixture产物兼容verify_bundle与archive。
- [ ] GREEN：数据资产allowlist、双向清单、源码来源绑定、原路径manifest。
- [ ] 定向测试；当前批准包真实打包；私有HF上传并固定commit/云端原字节读回。

### Task2: 普通Python运行模块与简短notebook

Files: `notebook_runtime.py`, `phase2_notebook.py`, 相应tests。
Interfaces: `prepare(release, *, resume_run_id=None, hf_token=None)`, `start(session, *, calibration_run=None, calibration_sha256=None)`, `monitor(session)`, `release_runtime(session, *, enabled=True)`。
- [ ] RED：从真实函数验证固定版本与接回；旧生命周期测试仍拒绝丢失best/foreignclaim/未知flush。
- [ ] GREEN：移出原BOOTSTRAP/MONITOR/RELEASE实现，生成仅参数和调用的新入口，模板不绑定假校准。
- [ ] 定向与全实验测试；隔离Git克隆+实际HF只读下载/材料准备，不启动GPU。

### Task3: 版本交付与清理

Files: 新notebooks、docs、聚合delivery manifest；删除五个被替代旧入口。
- [ ] 所有必需检查、一次独立整体审阅；Important按RED→GREEN修复。
- [ ] 提交运行代码得到固定SHA；生成/测试新notebook、上传Drive、逐字节读回；绑定实际HF commit。
- [ ] 备份既有执行输出，Trash明确旧Drive入口；删除本地旧notebook并更新文档链接。
- [ ] 推送同PR，报告新入口、验证范围、清理和外部阻塞；不合并main。

## Ledger

- 用户已批准上一轮给出的设计并要求实际重写和替换，沿用当前隔离分支，不再次索取设计/数据批准。
- 本机实验.env存在HF_TOKEN；只读使用指定HF字段，连接器匿名只读不足以完成私有传输。
- Task1/2: 93文件81,334,832B原字节材料、普通生命周期和简短生成器已实现并定向验证。
- Final: 6项Important已在同一轮增加复现测试并修复；Git blob、绑定校准、在线HF来源、unknown unassign/明确worker终态、内层审核锁、实际模型锁均已验证。全实验483 passed/3 skipped/175 subtests，之后待HF模板测试已RED→GREEN，最终全量待重跑。
- Ruling: HF服务端403拒绝当前账号建仓；保留旧入口，交付dataset_revision=None的显式阻塞模板，不冒认HF版本。代价是补齐外部权限后才能运行及清理旧入口。
- Ruling: unassign的SDK异常不能证明请求未发送，一律unknown且不重发，保留claim供服务端核验。代价是丢失响应时须人工确认资源状态。
- Final verification: 全实验484 passed、3 skipped、175 subtests；npm test后端280和前端74、Vite/offline fixture均通过；WSL阶段守卫21项通过。五份旧Drive原文/输出备份已上传并完整云端读回（44,270B），尚未删除旧入口。
- Delivery: 固定已推送源码02f66b4b7fd87141ecd44c08ef9a3b275a1593f5，公开全新clone核对54份Git blob通过；4份48行的待HF模板已上传私人Drive并逐字节读回。发布锁的dataset_revision明确为null，旧入口及历史产物保留。HF写权限仍为外部前提，未申请GPU或执行CPT。

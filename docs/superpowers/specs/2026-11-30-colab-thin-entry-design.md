# Colab GitHub / HF 简短入口设计

用户已于2026-11-30批准按前述方案重写，并在替代品可用后删除旧notebook。本工作延续Issue15/PR16，保留当前L4原生资源门、实际人工准入及所有历史实验收据。

## 目标和分工

GitHub保存代码、测试、配置及无输出notebook；HF私有dataset保存原字节inputs、inert模型资产、官方评分文件与逐文件清单；Colab本地盘执行；Drive按阶段保存完整best、日志、预测、归档及恢复凭据。模型固定原Gemma4E2B revision，训练仍为MS-SWIFT/BF16 LoRA、8K、128/32、seed17和每臂32更新。

notebook分为参数、人工Drive挂载/可选HF只读令牌、固定commit下载代码、准备、启动、观察、封存和释放。启动、观察、释放的完整实现从生成字符串移到普通Python模块，现有失败和重复释放测试必须继续执行真实函数。每个单元格仅调用仓库API，不嵌入训练器或完整释放算法。

## 接口

- `phase2_material.py`: `build_material(bundle, output)` 从已核验旧输入ZIP只提取数据与资产，生成 `material_manifest.json`，排除Python源码、凭据、权重；`materialize(source, material, destination, *, provenance)`验证源码allowlist和材料，生成兼容原`colab-sft-bundle-v1`的原路径run manifest，并保存Git/HF版本收据。既有stage/admission/scorer不变。
- `notebook_runtime.py`: `prepare(release, *, resume_run_id=None, hf_token=None) -> dict`，消费已克隆源码目录和固定HF repo/revision/manifest SHA，下载原材料并materialize；`start(session, *, calibration_run=None, calibration_sha256=None)`；`monitor(session)`；`release_runtime(session, *, enabled=True)`。独立环境、owned claim、完整best校验、60秒flush、未知状态拒绝和幂等行为沿用。
- `phase2_notebook.py`: 生成L4试跑与A100/L4完整SFT的简短入口；固化完整Git/HF commit、材料SHA，空校准引用的完整SFT明确阻塞。公开仓库下载不需要GH身份；HF token不写入notebook、manifest、日志或子进程参数。

## 可复现和边界

代码和数据分别锁定已推送的完整commit，不拉可变main。HF材料保持已批准记录及凭据原字节，绝不将上传视作准入。Hub仓库先保持private，当前批准为内部SFT；本任务不公开HF数据、不执行CPT、不申请GPU。旧ZIP/计划/模型/预测/运行输出保留；仅删除被新入口替代的无输出notebook，Drive副本采用可恢复Trash，并保留已执行的历史notebook备份和映射。

实现代码先提交得到可下载SHA，再生成绑定该SHA的notebook/交付锁；后一个交付提交不改运行时代码，避免自引用commit。新入口通过CPU实际数据准备/哈希验证及隔离clone测试、Drive上传读回后才移除旧入口。HF不可写或外部连接失败时保留旧入口并明确阻塞，不伪造HF revision或可用下载地址。

## 备选与选择

继续整包ZIP需要反复运输代码与数据；完整自包含教学notebook会复制复杂收尾逻辑。采用用户已选择的GitHub代码+HF材料+Drive产物，保留不可变归档用于恢复，并以原工程守卫作为新入口的执行底座。

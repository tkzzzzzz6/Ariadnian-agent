# 自动识别 GPU 的 Colab 试跑入口

用户已选择默认自动试跑：校准、资源验证和原生 MS-SWIFT 两步门，不连续执行完整 SFT，不申请新的 GPU。

## 固定设计

- 识别当前 VM 的物理 GPU、UUID、总/可用显存、计算能力与 MIG 状态。当前策略只放行单张 A100 或 L4；其他型号显示建议并停止，不能静默切换 QLoRA、精度、长度或有效 batch。
- 8K BF16 LoRA、batch1/累积8、seed17 保持现有协议；显存余量仅是起跑前提，独立训练环境真实 CUDA/BF16 运算、资源门和两步原生训练决定能否通过。未经本批实测不得声称适配成功。
- 推荐与执行分离：新 notebook 在挂载 Drive、安装训练环境或下载 HF 材料前显示硬件推荐。HF revision 未发布时允许预览推荐，禁止启动实验。
- 原始硬件选择及固定配方 SHA 纳入新 run 的 bundle manifest，与 Drive OWNER/VM claim 同一输入身份绑定。启动再次检测稳定硬件身份；接回沿用原配置，不重新自动改选，不能因训练占用显存而拒绝只读接回。
- 新增通用 pilot 模式，顺序固定为 snapshot_inputs/setup/calibration/seal/prepare/resource/native_gate。旧 l4_test 保留；完整 SFT 仍需要独立的成功校准归档。导入 pilot 保留精确阶段、完整归档、来源分区、OWNER、重新 assess/seal 的全部守卫。
- 保留 best 保存、失败分母、进度观察、Drive 封存和有界释放规则。HF 私有仓库创建权限仍为独立外部前提，不能伪造 revision。

## 实现与验证

1. TDD：独立硬件检测/推荐模块，覆盖 CSV、A100/L4、低余量、MIG、多 GPU、未知设备、稳定身份和真实 CUDA 视图差异。
2. TDD：通用 pilot 阶段与导入、选择入 manifest、运行前重测、接回不启动与不可替换配置。
3. TDD：薄 auto notebook；硬件预览早于 Drive/HF，阻断模板不启动训练；更新操作说明。
4. 全套实验测试、npm test、Vite 构建、离线评测；独立审阅并修复实质问题。
5. 代码提交并推送现有 PR #16；生成固定新 commit 的 auto notebook、上传私有 Drive 并字节回读；发布真实状态，保留尚不可替代的旧 notebook。

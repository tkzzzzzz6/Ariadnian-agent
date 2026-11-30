# T4 核心 SFT 试跑计划

用户要求现在用T4测试，并简化硬编码与多层异常处理。采用独立工程smoke，不改变历史A100/L4的8K BF16正式对照。

## 最小设计

- 一个配方文件集中所有训练参数：4-bit NF4 QLoRA、FP32计算、1K上限、rank8、batch1、累积1、两次更新、每步dev、只保留最佳完整checkpoint。FP32用于回避Gemma4已知相关实现的FP16反向NaN风险，仍以实际运行验证，不自动降级或切换配置。
- 使用原已批准10条工程样本（8train/2dev，虚构记录）原字节及原审核凭据；只证明训练流程，不证明长文能力。实际原生输入约百token，1K是上限而非实测长度。
- GitHub固定代码与配方；原始数据/审核/模型资产以小型私人Drive数据包传输，输出到独占Drive run。HF私有发布仍等账号授权，但不再阻塞本次小样本工程测试。
- notebook按顺序安装独立环境、准备、训练、查看结果；不再串联96次校准、16K合成资源门、跨VM恢复或自动释放逻辑。日志直接观察；有界训练复用cpt.profile的自有进程组清理，不另写supervisor。
- 保留核心：原cpt人审/许可/split/哈希/原生模板准入、实际CUDA与量化检查、有限loss/grad和真实更新、结果不覆盖、best完整保存与重载。错误直接报告，只有最外层finally负责保存已产生的记录。

## 实现

1. TDD为cpt的QLoRA配方增加显式匹配的float16/float32，默认BF16不变；GPU检查读取配方dtype，不按显卡名称分支。
2. 小型smoke模块复用prepare_sft、plan、profile_training和BestStore。读取MS-SWIFT logging.jsonl终态的实际global_step，与best步数分开；检查finite loss/grad、非零LoRA-B及完整状态。
3. 生成简短notebook、小型数据包与集中配方；私人Drive上传/回读，更新当前操作入口，将完整历史协议保留为高级实验说明。
4. 定向与全套必要回归、独立审阅，更新Issue15/PR16。检查实际T4运行与真实Drive挂载；需要本人授权时只在真实前提处停下。

## 不做

不执行CPT，不公开数据，不重审已有批准，不把两步/短样本当作长文提升；不删除旧研究记录或改写旧计划/输入。未实测前不声称T4显存、数值稳定性或训练已通过。

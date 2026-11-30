# Colab 自动 GPU 试跑入口（2026-11-30）

新增[自动识别与试跑 notebook](https://colab.research.google.com/drive/1wHRo9wmnA5MyrHjcqZ-fVpSPk7W2DUHm)，固定公开代码commit `8d8d409fdf8c60ca262abd9a520bf83ff4817a6d`。用户已选择默认只自动试跑，不连续执行完整两臂SFT。关联[Issue15](https://github.com/tkzzzzzz6/Ariadnian-agent/issues/15) / [PR16](https://github.com/tkzzzzzz6/Ariadnian-agent/pull/16)，未合并main。

## 实际交付

- 61行Python、单格最多25行、LF、无执行输出；元数据不假定已经分配A100或L4。
- 新代码从公开GitHub全新clone，固定HEAD/origin、干净工作树和55个源文件Git blob验证通过。
- 私人Drive文件13,011B，下载回读与本地逐字节相等，SHA256为`b921ce20d17abd96571f73a73b7fae8e1aac4fccd9c81c2a1dfe2dfea0f55011`。
- 固定材料和模型版本沿用原发布锁；没有编造HF commit，也没有申请新GPU或启动模型任务。

## 推荐顺序

1. 打开上述notebook，选择Colab GPU运行时；入口识别已经分配的卡，不负责申请或切换显卡。
2. 运行参数、固定公开代码和硬件推荐格。支持单张A100/L4；总显存≥22528MiB且当前空闲≥21504MiB只是起跑条件，尚不是训练适配通过。
3. 当前`dataset_revision=None`，会在Drive授权、依赖安装和材料下载前明确停止。HF私有仓库建仓/写入权限仍被此前403阻塞；本次未再次尝试建仓，未上传材料。权限解决后需生成固定真实HF commit的新入口，保留此模板作为历史记录。
4. 材料发布后，后续自动走实际人审准入、校准、封存、资源验证和两步原生SWIFT训练，网页观察进度，产物按run保存Drive。默认不自动释放；核验完成后单独运行释放格。

固定8K BF16 LoRA、rank16/alpha32、batch1/累积8、seed17；显卡不足或未知时停止，不自动缩短长文、改精度或切换QLoRA。H100等其他型号尚未纳入当前策略，不能由此认定其性能不足。完整SFT后续仍需成功校准归档和新run。

原始GPU UUID、总/空闲显存、策略、配方与SHA纳入bundle输入身份；准备/启动/安装前和独立CUDA环境分别核验。CUDA直接匹配UUID并检查真实容量与BF16，物理FB与CUDA总量不要求近似相等，日志记录两种口径及差值。同VM接回保持原选择，不按训练占用后的空闲显存改配置或重复训练。

## 验证与边界

- `npm test`通过：后端280、实验工具513及前端74；审阅修复后最终`npm run test:experiments`为**516 passed、3 skipped、231 subtests passed**，另含13项JS入口测试。
- Vite构建、backend offline fixture通过；Vite保留已有大chunk提示，offline fixture保留既有fitz弃用提示。
- WSL Python3.12硬件与阶段守卫**33项通过**。
- 独立审阅1项Important、1项Minor均先增加失败复现再修复：跨API显存近似相等会误拒绝正常L4，改为CUDA UUID＋容量门；无驱动/查询失败/超时改为明确检测原因。
- GPU真实校准、资源负载、两步SFT和best重载**本轮未运行**；代码测试、硬件推荐或loss门不能作为长文能力收益。
- 继续保留已有真实人审及内部使用范围、原严格评分与失败分母、完整best和Drive归档/释放守卫。不执行CPT、不公开HF、不删除旧notebook或实验产物。

完整工作流见[操作说明](../../../docs/gemma-phase2-hub-workflow.md)，固定版本与校验记录见[delivery.json](delivery.json)。

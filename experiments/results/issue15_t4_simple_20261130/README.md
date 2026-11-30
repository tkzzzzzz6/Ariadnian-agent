# T4 简版工程试跑入口交付

日期：2026-11-30。关联Issue15 / PR16。本次完成代码、配方、准入、notebook和私人Drive材料交付；**尚未执行真实T4训练**，没有新增loss、显存或长文能力结果。

## 使用入口

[打开T4简版notebook](https://colab.research.google.com/drive/13XROg0Zxhe-xuplbCjewqntgTwuoIuUe)。45行代码、14格、无预填输出，固定源码`8e255a81b5a1c1b2c4dd3b5a0737c9e1e5688f41`。按参数、挂载、获取代码与数据、独立环境、两步训练、查看曲线、Drive flush的顺序执行；本人选择T4并完成Drive授权。错误直接显示原始日志，不自动改精度、换卡或扩展为正式实验。

配方集中在`experiments/colab/configs/t4_smoke.json`：NF4 double quant QLoRA，FP32计算，显式`fp16=false/bf16=false`，rank8、batch1、累积1、1024上限、两次更新、逐步dev。训练上限900秒、重载300秒，首次模型加载计入训练上限。由SWIFT原生配置统一训练和重载的量化范围。

数据为原已获人工批准的10条虚构工程样本，8 train / 2 dev。实际输入约百token，1024只是上限；不代表长文资源探测或模型收益。原字节和审核文件保留，数据/审核/6份模型资产打包为11文件、5,556,059B的私人Drive ZIP；无需等待HF私有材料发布。

## 已验证

- `npm test`：后端280、当时实验615、前端74和类型检查通过。
- 两处审阅修复后的`npm run test:experiments`：631 passed、4 skipped、231 subtests passed；另含13项JS入口测试。最后新增有界flush格后notebook定向2 passed。
- T4精度、主流程、notebook和日志定向94 passed；GPU行为在CPU测试中明确模拟，未据此声称真实GPU成功。
- 实际10条数据本地training准入通过，无样本被静默丢弃；新本地计划无blocker，实际argv含`--fp16 false --bf16 false`。远端会按新路径重新准备和计划。
- 独立审阅发现的FP32隐式FP16、重载量化范围差异均已修复并复核。
- `npx vite build`通过，保留已有chunk大小提示；本轮未改评分代码，未重复历史offline fixture。
- 公开全新clone的固定HEAD与14份改动源码Git blob逐字节一致。
- notebook 7,491B及输入ZIP均已从私人Drive下载回读并逐字节核对，两个文件`shared=false`。哈希与ID见[manifest.json](manifest.json)。

## 运行时应产生的证据

`simple_sft.py`保留核心人审、许可、split、哈希和真实模板准入；训练后核对两个实际更新、有限loss/dev/梯度、非零LoRA-B。分别报告实际总步数与best步数，只发布一份完整best到新的Drive run，再独立重载并验证实际4-bit CUDA输出。重载失败保留best，结果仍标记失败。

日志、资源采样、计划、summary与loss曲线存放在notebook打印的`MyDrive/Ariadne/experiments/t4_smoke_<id>`。挂载目录回读只证明读回一致，最后须实际执行最长60秒的Drive flush；失败时保留runtime并取回best及结果。VM被直接回收时，最外层finally不能保证运行，故本入口用于短程工程测试，完整恢复仍用历史工作流。

本次未创建、接管或停止任何GPU runtime；账号中已有无明确归属的会话保持不动。尚待本人在T4执行notebook，确认真实依赖安装、显存、数值、best重载和Drive写入。不执行CPT，不公开数据，不改变历史正式A100/L4长短对照，也不把短程试跑记作公开benchmark或长文能力提升。

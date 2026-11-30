# Gemma T4 简单试跑

当前只想确认T4能否训练、保存和重载时，使用这个入口。它按顺序执行，不经过正式长文实验的校准、跨VM恢复和多阶段supervisor。原8K BF16长短对照仍保留在[完整实验工作流](gemma-phase2-hub-workflow.md)。

打开[私人Drive上的T4简版notebook](https://colab.research.google.com/drive/13XROg0Zxhe-xuplbCjewqntgTwuoIuUe)，按格顺序执行。固定源码为`8e255a81b5a1c1b2c4dd3b5a0737c9e1e5688f41`；[交付核验记录](../experiments/results/issue15_t4_simple_20261130/README.md)区分CPU验证与尚待运行的T4测试。

## 配置只改一个文件

训练参数集中在[configs/t4_smoke.json](../experiments/colab/configs/t4_smoke.json)，硬件检查读取dtype，不按显卡名称选择分支。

| 项目 | 默认值 |
|---|---|
| 基座 | 固定Gemma4E2B revision |
| 量化/计算 | NF4 double quant QLoRA / FP32；显式关闭FP16/BF16混合精度 |
| 长度上限 | 1024；小样本实际仅约百token |
| LoRA | rank8 / alpha16 |
| batch / 累积 | 1 / 1 |
| 更新 / 验证 | 2次更新，每步dev |
| best | 仅一份完整状态，保存到独占Drive run |
| 训练 / 重载上限 | 900秒 / 300秒 |

T4没有原生BF16支持。相关Unsloth实现已指出Gemma4的FP16反向NaN问题，因此这个短程入口显式使用FP32计算；这不是SWIFT在T4上的成功证明，仍要检查实际数值和显存。[PyTorch原生BF16条件](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/cuda/__init__.py#L171)、[相关FP16稳定性证据](https://github.com/unslothai/unsloth/blob/main/unsloth/models/loader.py#L210)。

## 运行顺序

1. 用新的T4 runtime打开notebook，挂载本账号Drive。它会显示实际显卡。
2. 固定commit公开克隆代码；核对私人Drive小数据包，显示唯一配置文件。不要携带GitHub密钥或配置写入身份。
3. 安装独立Python3.12训练venv，版本来自现有requirements文件，不安装到Colab kernel或应用backend。
4. 运行训练格，直接显示原生下载、loss与dev日志。首次需安装依赖、下载约10GB基座；训练计时包含模型加载。失败保留原始日志，不自动换精度/长度。
5. 查看summary和loss曲线；产物在打印的Drive目录。最后执行最长60秒的Drive flush，成功后由本人断开并删除此次runtime。flush失败时保留runtime，先下载best和结果，不把挂载目录回读当作云端落盘完成。

数据使用原已获实际人工批准的10条虚构工程样本，8 train / 2 dev。原字节、来源、许可和审核不改写，HF私有发布仍等待授权；本次通过私人Drive数据包传输，所以不依赖数据仓库发布。它不测试长文泛化，也不运行公开benchmark。

## 只保留核心检查

原`prepare_sft → plan → profile_training`继续负责人审、许可、split、输入/模型哈希及真实模板，拒绝静默丢弃样本。核心runner检查实际CUDA/NF4、两个真实更新的有限loss/梯度、非零LoRA-B、原生终态及best步数；best先保存完整状态，再用独立进程重载并验证有限CUDA输出。重载复用SWIFT原生量化配置，保持视觉、音频、投影及lm_head的排除规则；失败时保留已保存best，summary仍为失败。

训练日志、计划、模板检查、资源采样和summary由一个外层`finally`保存；没有另写多层异常转换、自动降级、全局ownership文件或恢复状态机。总更新与best步数分别报告。Drive挂载、输出不覆盖及best完整性仍保留。

源码分工：`simple_sft.py`为小样本执行主线，`simple_notebook.py`只负责数据包与短入口，原`cpt`和`best_checkpoint`承担可复用检查。CPU测试和notebook生成不代表真实T4训练通过，实测状态见交付记录。

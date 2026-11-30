# Colab 实验入口

先选实验，再打开实际分配的显卡对应的 notebook。每份文件按参数、环境和输入准备、运行、查看结果排列。训练和测评逻辑由仓库脚本共用。

可以在 Colab 的「文件 → 打开笔记本 → GitHub」中粘贴所选文件的 GitHub URL，然后选择表中对应的 GPU 运行时。

| 实验 | T4 | L4 | A100 | 当前状态 |
|---|---|---|---|---|
| 两步 SFT 试跑 | [T4](sft_smoke/t4.ipynb) | [L4](sft_smoke/l4.ipynb) | [A100](sft_smoke/a100.ipynb) | 已批准的小样本包在私人 Drive，可开始试跑 |
| Phase 2 Base 校准 | — | [L4](base_calibration/l4.ipynb) | [A100](base_calibration/a100.ipynb) | 等待 HF 私有材料版本 |
| Phase 2 配对 SFT 与公开测评 | — | [L4](paired_sft_eval/l4.ipynb) | [A100](paired_sft_eval/a100.ipynb) | 等待 HF 私有材料版本和通过的校准归档 |

**两步 SFT 试跑**使用同一份 8 条训练和 2 条验证数据，同一份 [FP32 QLoRA 配方](../configs/t4_smoke.json)，以及同一个 [训练脚本](../simple_sft.py)。各入口核对实际 GPU，前台显示 loss，把 best、日志和曲线写到该次运行的 Drive 目录。样本是工程用短文本，1024 是长度上限。

**Base 校准**执行 96 次开发集调用、确认集封存及 8K 训练和 16K 推理资源验证。**配对 SFT 与公开测评**使用已经封存的校准归档，训练长短两臂，并在冻结的 250 题回归集和 150 题确认集上比较 Base、short 和 long。A100 与 L4 使用相同的实验和评分协议。公开题目、提示词和评分均由已有脚本管理。

试跑的源代码和输入版本固定在各文件的参数格。两步试跑由 [simple_notebook.py](../simple_notebook.py) 生成，Phase 2 由 [phase2_notebook.py](../phase2_notebook.py) 读取 [HF 发布锁](../releases/gemma4_phase2_web_auth_20261130_v1.lock.json) 生成。正式发布后，用真实材料版本及校准引用重新生成对应文件。保留在本目录根部的旧版本可用于查阅过去的交付记录。

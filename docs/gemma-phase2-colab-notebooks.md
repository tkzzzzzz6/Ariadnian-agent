# 新校准与SFT的Colab网页入口

> 当前入口已重写为[GitHub代码＋HF材料＋Drive产物](gemma-phase2-hub-workflow.md)，包含约49行的简短notebook及实际来源验证。下文为旧ZIP入口的历史说明。HF私有仓库权限尚未就绪时旧notebook继续保留，避免替代物不可用便删除。

关联 Issue #15 / PR #16；沿用固定Gemma4E2B、原严格评分和数据准入。用户于2026-11-30实际审阅并批准新增120组问答/36篇来源，审核包SHA为`46deafb5144c14355875a682890331547849c61ce3f62a26506a6f5baddb7e03`。原40组批准继续有效，完整两臂本地training export均为128 train/32 dev；这不等于实际SWIFT训练模板或GPU训练通过。

早前CLI GPU申请均503，随后网页L4运行因误用A100入口在硬件检查处停止；这些失败保留为历史记录。早前交付见[2026-11-30交付记录](../experiments/results/issue15_20261130/README.md)。新的L4入口单独记录执行状态，生成成功不代表校准或训练成功。

## 两个入口

- [校准与资源验证](../experiments/colab/notebooks/gemma4_phase2_calibration.ipynb)：Base/bf16的96条开发调用、严格审核、确认封存，以及8K训练/16K推理的合成负载资源验证。明确选择A100，或使用单独生成的L4入口；不会自动换卡。
- [配对SFT](../experiments/colab/notebooks/gemma4_phase2_sft.ipynb)：原A100模板；填写上一阶段精确Drive run和归档SHA，恢复到原路径重新审核封存，再做本批两臂真实准入/模板、资源验证、Base、short和long的统一测评。校准归档不存在或未合格就停止，不能用空参数启动训练。

## L4试跑与完整SFT

L4新入口使用显式`expected_gpu=L4`，不会改成A100，也不会因显存不足自动缩短长文、改为QLoRA或调整数据。固定Gemma4E2B revision、BF16 LoRA rank16/alpha32、8K、batch1/累积8和seed17。

当前版本：[L4校准与原生SFT试跑](../experiments/colab/notebooks/gemma4_phase2_l4_test_20261130_v1.ipynb)，以及[待封存的L4完整SFT模板](../experiments/colab/notebooks/gemma4_phase2_l4_sft_20261130_v1.ipynb)。先运行试跑入口；完整模板需填写实际成功校准的精确引用。两个文件均在私人Drive保留副本，执行状态与云端入口见[本轮记录](../experiments/results/issue15_l4_20261130/README.md)。

- `--mode l4_test --expected-gpu L4`：同一run先做Base96次校准与确认集封存，再导出两臂128/32、做8K训练/16K推理合成负载，最后运行真实MS-SWIFT资源门。此入口不需要已有校准归档，不跑正式两臂或公开benchmark成绩。
- `--mode sft --expected-gpu L4`：必须绑定成功校准或成功`l4_test`的Drive run/归档SHA。新VM仍需重新通过资源门，再从新Base分别训练short和long，运行原250回归与新150确认。未绑定校准的生成文件只是阻塞模板。

真实资源门从原批准128条long训练样本中，按原生编码后的输入长度和监督答案长度确定性选择8条压力样本，保留原32条dev；不复制样本、不把dev或benchmark送入训练。执行2次完整optimizer更新，每次累积8条，并在每步以完整dev评估和选择best。独立CUDA进程重载完整best并验证有限logits，全部通过才放行。工程门不证明能力提升，也不作为正式SFT的初始化adapter。

探针计划和日志在`.cache/paired/native_gate/`，阶段收据在`evidence/native_sft_gate.json`；完整best和进度单独位于本run的`native_gate/` Drive目录。正式两臂仍使用`best/`与各自32更新预算，避免混淆探针和正式训练的成本、模型或恢复文件。资源门最多1800秒，每run总预算6小时。

旧250回归与新150确认分别报告，不混成新确认成绩。每臂seed17、32更新、batch1/累积8，每2步以dev loss选best；总步数和选中best前缀的实际序列/监督token分开记录。完整best独立保存，轻量归档不含权重。

## 在网页运行

1. 从私人Drive打开生成的ipynb，以同一Google账号选择指定GPU。代码/配置/评分源码也在输入ZIP中，runtime不需要GitHub身份或写入权限。
2. 运行挂载格并由本人完成Google授权。启动格先验证ZIP SHA和逐文件清单，再创建唯一run目录和owned tmux；重复启动会被拒绝。
3. 运行观察格：显示当前阶段、进度、每臂step/loss/dev/best、校准统计和日志。它等待真实supervisor，不发送假保活请求。一个kernel忙于观察时，不承诺CLI exec可同时执行；额外观察可用已连接终端tmux。
4. 任务停止且最终归档完成后，运行释放格。它核对真实挂载、OWNER、最终收据、探针及正式完整best的逐文件哈希和归档SHA/字节数，写入本地绑定凭据，再执行60秒有界flush/unmount。卸载后重跑只接受同一run的成功flush与未变更凭据，不再读取已卸载Drive上的OWNER。SDK返回后记录`unassign_requested`；服务端会话消失才证明释放完成。释放请求失败保留claim，重试不会重做成功的flush或误删他人claim。

Google AI Ultra附带后台执行，运行时仍有动态资源和时间限制；tmux不能防VM回收。6小时是本项目每run工程预算，与Google账号时限不同。网页关闭后，建议尽快重新接入确认进度；不把成功启动写成训练完成。

## 重新接回与跨VM恢复

同VM接回：把参数格`RESUME_RUN_ID`填为打印的原run_id，运行参数、启动/接回、观察格；它只验证并观察，不调用第二次start。也可通过`colab --auth oauth2 url -s SESSION`打开现有CLI会话的网页入口，避免误建另一台GPU。

校准跨VM：完整轻量归档绑定全部原始源代码/资产/输入及动态收据。SFT按其原`/content/ariadne_paired_RUN`位置恢复，原序列化计划字节不变，重新通过`assess_run`和seal。原路径已存在且文件不同会拒绝覆盖。

这只证明校准证据恢复的实现；未经真实验证，不能声称完整optimizer/scheduler/RNG/数据进度跨VM训练恢复。SFT中断时，先查终端收据和完整best，禁止自动warm start或复制旧成功标记继续。

当前恢复仅通过CPU契约测试，尚未在真实GPU校准会话间完成端到端验证。

## 生成与源码

从仓库根目录运行`python experiments/colab/phase2_notebook.py --help`与`phase2_bundle.py --help`查看精确参数。新的路径/输入/代码生成新ZIP、新SHA、新notebook，不能覆盖旧包。

SFT入口未绑定实际校准归档时，通过`--allow-pending-calibration`生成明确阻塞的模板；这不授予训练资格。生成器默认拒绝缺失校准引用。校准成功后重新生成带固定引用的新版本，不改已运行notebook字节。

核心源码：`phase2_job.py`负责阶段，`phase2_bundle.py`负责allowlist输入，`phase2_archive.py`负责完整轻量归档，`phase2_notebook.py`负责网页入口。Torch/Transformers/MS-SWIFT仍只在独立实验环境安装；不改上游训练器源码，不公开HF，不执行CPT。

Git保存源码、测试、notebook和聚合结果；私人Drive保存完整数据/审核材料、benchmark、逐题预测、日志、源码输入包、每臂一份完整best与不可变阶段归档。

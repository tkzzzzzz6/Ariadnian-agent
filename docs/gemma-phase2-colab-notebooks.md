# 新校准与SFT的Colab网页入口

关联 Issue #15 / PR #16；沿用固定Gemma4E2B、原严格评分和数据准入。用户于2026-11-30实际审阅并批准新增120组问答/36篇来源，审核包SHA为`46deafb5144c14355875a682890331547849c61ce3f62a26506a6f5baddb7e03`。原40组批准继续有效，完整两臂本地training export均为128 train/32 dev；这不等于实际SWIFT训练模板或GPU训练通过。

本轮GPU申请均503，实际执行状态与最新Drive入口见[2026-11-30交付记录](../experiments/results/issue15_20261130/README.md)。没有新的校准或SFT测量结果。

## 两个入口

- [校准与资源验证](../experiments/colab/notebooks/gemma4_phase2_calibration.ipynb)：Base/bf16的96条开发调用、严格审核、确认封存，以及8K训练/16K推理的合成负载资源验证。明确选择A100，或使用单独生成的L4入口；不会自动换卡。
- [配对SFT](../experiments/colab/notebooks/gemma4_phase2_sft.ipynb)：A100；填写上一阶段精确Drive run和归档SHA，恢复到原路径重新审核封存，再做本批两臂真实准入/模板、资源验证、Base、short和long的统一测评。校准归档不存在或未合格就停止，不能用空参数启动训练。

旧250回归与新150确认分别报告，不混成新确认成绩。每臂seed17、32更新、batch1/累积8，每2步以dev loss选best；总步数和选中best前缀的实际序列/监督token分开记录。完整best独立保存，轻量归档不含权重。

## 在网页运行

1. 从私人Drive打开生成的ipynb，以同一Google账号选择指定GPU。代码/配置/评分源码也在输入ZIP中，runtime不需要GitHub身份或写入权限。
2. 运行挂载格并由本人完成Google授权。启动格先验证ZIP SHA和逐文件清单，再创建唯一run目录和owned tmux；重复启动会被拒绝。
3. 运行观察格：显示当前阶段、进度、每臂step/loss/dev/best、校准统计和日志。它等待真实supervisor，不发送假保活请求。一个kernel忙于观察时，不承诺CLI exec可同时执行；额外观察可用已连接终端tmux。
4. 任务停止且最终归档完成后，运行释放格。它核对OWNER、最终收据、独立best发布状态和归档SHA/字节数，再执行60秒有界flush/unmount，成功后才释放本次runtime。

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

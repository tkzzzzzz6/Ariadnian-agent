# Gemma Colab：GitHub代码、HF材料与Drive产物

关联Issue15/PR16。用户已于2026-11-30实际批准新增120组问答和36篇来源，原40组批准保留。本批128 train/32 dev、48来源的内部SFT准入、固定严格评分和原250回归继续生效。上传或下载不授予训练准入，也不代表公开发布获批。

## 当前状态

从 [按显卡选择 notebook](../experiments/colab/notebooks/README.md) 打开 A100 或 L4 对应的 Base 校准、配对 SFT 与公开测评入口。两种显卡共用同一份材料锁和评分协议。

显式入口与自动试跑入口只保留参数和普通模块调用，仓库模块承担准备、授权、观察和释放。自动入口在获取固定公开代码后显示硬件推荐，默认完成校准、资源验证和两步SFT，不连续执行完整两臂训练。它只识别已经分配的GPU，不申请或切换Colab显卡。

当前HF账号ttkqwe123能认证，但创建私有dataset被403拒绝，原因为无该namespace建仓权限。`dataset_revision=None`仍为阻塞模板：显式入口在代码下载前停止；自动入口允许先克隆代码和查看真实硬件，随后在Drive授权、依赖安装、材料下载与训练前停止，不能当作实际试跑完成。

权限补齐后先上传材料、固定真实commit、云端逐文件读回，再生成实际版本入口。旧notebook在替代物可实际下载前保留；五份旧Drive副本的最新字节和执行输出已先作私人备份。替换完成后才移入回收站，不删除历史ZIP、模型、预测、审核或run目录。当前状态见[交付记录](../experiments/results/issue15_thin_20261130/README.md)。

## 存储与执行

| 位置 | 内容 |
|---|---|
| GitHub完整commit | 源码、配置、测试、生成器及无输出notebook；公开clone不需要GitHub身份或令牌 |
| HF私有dataset完整commit | 原字节JSONL、审核、来源许可、冻结benchmark、官方评分源码、inert模型资产及manifest |
| 原模型HF完整revision | 固定Gemma4E2B基座，不重复上传到数据仓库或GitHub |
| Colab本地盘 | 独立CUDA环境、下载缓存、数据处理、训练和活跃checkpoint |
| Drive/run_id | 输入及源码快照、日志、预测、报告、归档和每arm/seed一份完整best |

首次准备在线核对真实HF repo/commit、强制读取该commit的材料清单，验证远端文件集合及本地全部SHA。SDK的本地目录离线回退不作为HF来源证明。原run接回只核验已经绑定的记录，不重新下载或训练。

代码来自真实Git blob。代码权重锁、HF native资产锁及发布锁必须为同一固定模型；审核包内层锁引用的完整文件也须存在。忽略的本地Python文件不会冒认为已提交源码，原记录及审核文件不经重新序列化。

## 网页顺序

1. 核对参数、GPU、Git/HF版本、模式和预算。HF材料未发布时停止；SFT还需真实成功校准的精确Drive run和归档SHA。
2. HF材料授权可使用能读取目标仓库的Colab Secrets，也可通过官方网页设备码登录；Drive授权由本人另行完成。控制端上传令牌不复制到Colab，具体顺序见下文自动入口与认证说明。
3. 公开clone固定Git commit，保留.git；导入前检查HEAD、工作树及跨版本模块缓存。下载客户端与CUDA训练环境分开安装。
4. `notebook_runtime.prepare()`下载固定材料、核验原批准和128/32配对，生成全新run。`start()`创建owned tmux；准备后不能替换校准引用。
5. `monitor()`显示真实阶段、step/loss/dev/best、资源门及日志。中断观察不停止后台训练；先结束观察格再执行其他格。
6. 同VM接回填写原RESUME_RUN_ID，重新运行参数、挂载、源码获取、准备后观察；start对接回session不重复训练。版本、输入或claim改变时拒绝接回。
7. 默认RELEASE_RUNTIME=False。检查完将参数设True，再单独运行释放格，及时释放计算时。最终worker状态必须明确完成，所有已产生完整best须匹配本地plan/selection、Drive逐文件SHA及归档。
8. 执行60秒有界flush/unmount；成功后再请求unassign。SDK异常、中断或丢失响应一律unknown、保留claim且不自动重发，须核对服务端。unassign_requested只表示SDK返回，服务端会话消失才证明释放。成功flush后的tmux/claim清理可凭匹配收据接回，不补造OWNER或自动挂载。

每run工程预算6小时，native gate1800秒；tmux不能防VM回收。同VM接回观察不代表已验证完整optimizer/scheduler/RNG/数据进度跨VM训练恢复。

## 自动识别与推荐

使用新入口或生成器的`--mode pilot --expected-gpu auto`。最新生成器的顺序为固定Git代码→硬件推荐→真实HF版本门→下载客户端→HF网页授权/Secrets→Drive授权→准备与启动→观察→核验后释放。当前策略支持单张A100或L4，其余型号、CPU、多卡或MIG显示原因并停止；H100等其他型号尚未纳入本批验证策略，不能据此判定其硬件性能不足。

本轮[自动试跑Colab入口](https://colab.research.google.com/drive/1wHRo9wmnA5MyrHjcqZ-fVpSPk7W2DUHm)已核对私人Drive原字节。当前HF未发布，只运行前三步预览硬件；[交付记录](../experiments/results/issue15_auto_gpu_20261130/README.md)明确记录固定代码版本、测试和未执行范围。

| 检查 | 起跑要求或处理 |
|---|---|
| 型号及身份 | 唯一物理A100/L4、完整UUID、计算能力≥8.0；A100的MIG必须明确Disabled |
| 总显存 | ≥22528 MiB；使用实际读数，不把L4标称24GB当作24GiB |
| 当前可用显存 | ≥21504 MiB；低于门槛停止，不终止其他进程 |
| CUDA视图 | 独立训练venv中唯一设备、UUID与计算能力一致，CUDA实际总量≥22528MiB且空闲≥21504MiB，执行原生BF16矩阵乘 |
| 真实负载 | 8K训练/16K推理资源验证通过，再运行原生SWIFT两步门；估算余量不能代替实测 |

两张卡都使用同一8K BF16 LoRA、rank16/alpha32、batch1/累积8、seed17。低显存卡可另做QLoRA探索，自动入口不会修改当前实验配方。L4、本批新入口的端到端适配状态仍以实际试跑收据为准，CPU测试不代表GPU通过。

原始检测、策略版本、推荐profile和配方SHA写入`evidence/gpu_selection.json`并纳入原bundle manifest，随Drive归档保存。启动与安装前重新核对稳定UUID/容量；训练环境再次核对真实CUDA视图。同VM接回只核对原设备身份，不因训练中的空闲显存减少而重新推荐或再次启动。若设备/配置变化，需要新run而非修改旧选择。

CUDA容量不要求与物理FB总量几乎相等：驱动可预留内存，两种读数和差值都会记录。[NVIDIA说明](https://docs.nvidia.com/deploy/nvidia-smi/index.html)区分FB总量与预留；固定[PyTorch2.8源码](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/csrc/cuda/Module.cpp#L981-L1033)提供CUDA UUID与totalGlobalMem属性，用于真实设备绑定。

通用`pilot`固定七阶段为`snapshot_inputs/setup/calibration/seal/prepare/resource/native_gate`。成功封存的pilot可作为后续独立完整SFT的校准引用，导入仍核验完整阶段、原归档SHA、OWNER、来源分区和严格assess/seal。探针只产生独立工程成本及一份完整best，不是正式训练结果或长文能力提升证据。

## 原实验协议保持

固定google/gemma-4-E2B@433813a669639fd7eaa83155828e9000ed357d53，BF16 LoRA rank16/alpha32、8K、batch1/累积8、seed17。不自动换卡、QLoRA或缩短长文。

L4试跑：Base96次校准→严格复核与确认封存→128/32配对准备→合成8K训练/16K推理负载→8条原long训练压力样本、完整32dev、两次原生更新与完整best独立CUDA重载。资源门使用独立plan/Drive目录，不warm start正式模型。

完整SFT复核成功校准归档、实际准入和资源门后，从固定Base分别训练short/long各32更新，每两步dev选best。旧250回归和新150确认分别报告，失败保留分母，总成本与best前缀有效曝光分开。资源门、loss下降或代码测试不构成长文收益证据。

## 模块与发布

### HF网页设备码授权

固定的`huggingface_hub==2.4.0`已支持官方Device Code OAuth。它显示官方`hf.co/oauth/device`或`huggingface.co/oauth/device`链接与短码；用户在浏览器批准后，notebook自动继续，不需要粘贴Token，也不需要Colab的localhost回调服务器。[官方设备码说明](https://huggingface.co/docs/hub/oauth#device-code-oauth)、[固定CLI实现](https://github.com/huggingface/huggingface_hub/blob/v2.4.0/src/huggingface_hub/cli/auth.py#L47)。

当前[网页授权入口模板](https://colab.research.google.com/drive/1cNBbioldS6b83jQl8kCew8saHSueJMmQ)已完成私人Drive字节回读；材料尚未发布，因此仍只可预览硬件。[权限诊断与交付记录](../experiments/results/issue15_hf_auth_20261130/README.md)区分已测认证代码和未执行的实际发布、GPU阶段。

`hub_auth.authenticate()`先验证有效Colab Secret；缺失或无权访问时，用独立CLI子进程执行`hf auth login --force --format agent --no-add-to-git-credential`。只展示经过校验的官方设备授权链接和短码；拒绝、过期、网络失败或超过600秒时停止并清理自有登录进程。CLI临时HF缓存位于VM的OS临时目录，认证结束即删除；验证后的访问凭据只供本次内存下载使用，不写入Drive、Git credential、notebook参数或运行收据。不能把标准CLI描述为从未写盘，因为它在登录过程中使用临时缓存。

登录成功还须核对真实账号、指定private仓库和完整HF revision；不把登录本身视为数据准入。固定生产身份端点使用显式Bearer和15秒上限，避免SDK的401诊断再次同步读取Colab Secrets。登录子进程清除staging端点和自定义OAuth app覆盖项，确保凭据始终位于本次临时缓存。同VM接回跳过材料认证与下载，只验证原输入和ownership。

控制端发布与notebook下载分开授权，发布需要创建/写入权限，下载只进行读取操作。官方OAuth授权范围以网页为准，不能宣称一定只读；需要严格限制到单仓库读取时可使用fine-grained只读Token存Colab Secrets。[官方权限定义](https://huggingface.co/docs/hub/oauth#currently-supported-scopes)。

本轮检查发现原Token的权限数组为空，所以能登录但不能创建/访问目标私有材料；旧Token再次登录不会增加权限。必须由账号本人完成新授权，随后重新检查实际权限和private属性，才能上传原材料。原93文件、81,334,832B和材料manifest SHA保持不变。

- phase2_material.py：原字节材料、审核锁、实际模型锁、Git blob及兼容原驱动的run manifest。
- hub_auth.py：有效Secrets或有界官方设备码登录、临时缓存清理及私有材料版本验证。
- notebook_runtime.py：固定版本、HF获取、实际准入、启动和接回。
- notebook_lifecycle.py：普通函数观察、完整best验证和幂等收尾。
- phase2_notebook.py：参数及调用的简短单元格，不内嵌训练或释放算法。
- phase2_job.py：原阶段、预算、统一测评和Drive封存。
- hardware_profile.py：GPU检测、固定配方推荐、稳定身份和独立CUDA视图验证。

```bash
python experiments/colab/phase2_notebook.py --release RELEASE_LOCK.json --output NEW.ipynb --mode l4_test --expected-gpu L4
python experiments/colab/phase2_notebook.py --release RELEASE_LOCK.json --output NEW_AUTO.ipynb --mode pilot --expected-gpu auto
```

发布锁只有code_repo、code_revision、dataset_repo、dataset_revision、material_manifest_sha256、model_revision六个字段。HF未发布时显式加`--allow-pending-material`生成阻塞模板；不填假revision。SFT尚无真实校准归档时另加`--allow-pending-calibration`。路径、代码或输入变化时生成新锁和新版本，不改写旧计划。

控制端可先创建private仓库并授予令牌写权限，或为令牌补齐本账号建仓权限。当前数据只有内部SFT批准，不自动公开HF。Torch/Transformers/MS-SWIFT继续留在独立实验环境，不执行CPT。

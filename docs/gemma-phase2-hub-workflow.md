# Gemma Colab：GitHub代码、HF材料与Drive产物

关联Issue15/PR16。用户已于2026-11-30实际批准新增120组问答和36篇来源，原40组批准保留。本批128 train/32 dev、48来源的内部SFT准入、固定严格评分和原250回归继续生效。上传或下载不授予训练准入，也不代表公开发布获批。

## 当前状态

新入口约49行代码，普通Python模块承担准备、观察和释放。L4试跑、L4 SFT、A100校准和A100 SFT共用实现。当前HF账号ttkqwe123能认证，但创建私有dataset被403拒绝，原因为无该namespace建仓权限。因此先交付可审阅的阻塞模板：`dataset_revision=None`，在任何代码下载或安装前停止，不能当作可运行实验。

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
2. 本人完成Drive授权；Colab Secrets设置仅能读取目标材料仓库的HF_TOKEN并授权本notebook。令牌只用于内存下载，不落入参数、Drive、JSON、日志或argv。控制端上传令牌不复制到Colab。
3. 公开clone固定Git commit，保留.git；导入前检查HEAD、工作树及跨版本模块缓存。下载客户端与CUDA训练环境分开安装。
4. `notebook_runtime.prepare()`下载固定材料、核验原批准和128/32配对，生成全新run。`start()`创建owned tmux；准备后不能替换校准引用。
5. `monitor()`显示真实阶段、step/loss/dev/best、资源门及日志。中断观察不停止后台训练；先结束观察格再执行其他格。
6. 同VM接回填写原RESUME_RUN_ID，重新运行参数、挂载、源码获取、准备后观察；start对接回session不重复训练。版本、输入或claim改变时拒绝接回。
7. 默认RELEASE_RUNTIME=False。检查完将参数设True，再单独运行释放格，及时释放计算时。最终worker状态必须明确完成，所有已产生完整best须匹配本地plan/selection、Drive逐文件SHA及归档。
8. 执行60秒有界flush/unmount；成功后再请求unassign。SDK异常、中断或丢失响应一律unknown、保留claim且不自动重发，须核对服务端。unassign_requested只表示SDK返回，服务端会话消失才证明释放。成功flush后的tmux/claim清理可凭匹配收据接回，不补造OWNER或自动挂载。

每run工程预算6小时，native gate1800秒；tmux不能防VM回收。同VM接回观察不代表已验证完整optimizer/scheduler/RNG/数据进度跨VM训练恢复。

## 原实验协议保持

固定google/gemma-4-E2B@433813a669639fd7eaa83155828e9000ed357d53，BF16 LoRA rank16/alpha32、8K、batch1/累积8、seed17。不自动换卡、QLoRA或缩短长文。

L4试跑：Base96次校准→严格复核与确认封存→128/32配对准备→合成8K训练/16K推理负载→8条原long训练压力样本、完整32dev、两次原生更新与完整best独立CUDA重载。资源门使用独立plan/Drive目录，不warm start正式模型。

完整SFT复核成功校准归档、实际准入和资源门后，从固定Base分别训练short/long各32更新，每两步dev选best。旧250回归和新150确认分别报告，失败保留分母，总成本与best前缀有效曝光分开。资源门、loss下降或代码测试不构成长文收益证据。

## 模块与发布

- phase2_material.py：原字节材料、审核锁、实际模型锁、Git blob及兼容原驱动的run manifest。
- notebook_runtime.py：固定版本、HF获取、实际准入、启动和接回。
- notebook_lifecycle.py：普通函数观察、完整best验证和幂等收尾。
- phase2_notebook.py：参数及调用的简短单元格，不内嵌训练或释放算法。
- phase2_job.py：原阶段、预算、统一测评和Drive封存。

```bash
python experiments/colab/phase2_notebook.py --release RELEASE_LOCK.json --output NEW.ipynb --mode l4_test --expected-gpu L4
```

发布锁只有code_repo、code_revision、dataset_repo、dataset_revision、material_manifest_sha256、model_revision六个字段。HF未发布时显式加`--allow-pending-material`生成阻塞模板；不填假revision。SFT尚无真实校准归档时另加`--allow-pending-calibration`。路径、代码或输入变化时生成新锁和新版本，不改写旧计划。

控制端可先创建private仓库并授予令牌写权限，或为令牌补齐本账号建仓权限。当前数据只有内部SFT批准，不自动公开HF。Torch/Transformers/MS-SWIFT继续留在独立实验环境，不执行CPT。

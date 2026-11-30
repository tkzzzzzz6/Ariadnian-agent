# 2026-11-30 Colab 新校准与SFT交付

本轮完成新notebook、真实人审准入、固定输入包和工程回归；**两次A100、一次L4申请均HTTP503，没有runtime、模型调用、训练更新或新检查点**。最后核对服务端活跃会话为0。不能将本页解释为长文能力提升结果。

- [A100校准与资源验证](https://colab.research.google.com/drive/12LhmtRnD6smm0BsuLzDQUNJ1j9dodG2p)
- [L4校准与资源验证](https://colab.research.google.com/drive/1uT87Cv3r3OUIMVGJK5TwGmdYtb5UmlM5)
- [A100配对SFT](https://colab.research.google.com/drive/1Rbioj3y0xMGNtms18W0hQdA-NU8DqrDy)，等待真实校准封存引用，空参数不能启动。
- [私人Drive输入及结果](https://drive.google.com/drive/folders/1FGW1orPYmm-lZqJerijGVA3sLvSeDoEg)
- [聚合可视化](report.html)、[机器可读汇总](summary.json)、[操作说明](../../../docs/gemma-phase2-colab-notebooks.md)

新增120组问答和36篇来源于本会话获实际人工批准，delta审核包SHA为`46deafb5144c14355875a682890331547849c61ce3f62a26506a6f5baddb7e03`。原40组批准继续有效。新两臂training export各128 train/32 dev、160条全量准入通过；不代替真实GPU上的SWIFT完整模板和训练检查。

实际输入包为`issue15_phase2_release_20261130_v3.zip`，16,445,590字节，SHA256 `c210e9d8abd9d30e2824b8bce5b2e131e0c27893564c71e1364f55209cc3998f`，已经从Drive独立下载并核对。包含allowlist源代码、固定原生资产、审核凭据与证据、完整96/39/2/150分区、旧250回归和锁定评分源码。没有.env、GitHub身份、模型权重或虚拟环境。此前v1/v2包与CRLF notebook作为未执行准备历史保留；当前三个notebook均为LF并绑定v3。

验证：`npm test`通过（后端280、实验415/3skip、前端74），随后新增LF字节回归后的独立实验整套416 passed/3 skipped/110 subtests；Vite和offline fixture通过。WSL驱动16项及真实嵌套推理worker SIGTERM清理2项通过。Windows跳过POSIX专用测试；历史其他skip原因保留测试输出。

独立审阅发现的输出目录、训练环境导入、校准完整成功门、跨kernel VM独占、进程清理与监督存活问题已以针对性RED→GREEN修复；冻结输入/评分器交叉绑定、动态日志快照和增量审核证据也已补齐。断开的观察器不重启训练，未知/中断/清理未确认状态不自动释放VM。

仍未执行：GPU Base96校准、8K/16K资源探测、新SFT和确认评测、真实跨VM校准端到端恢复。保存best不等于完整训练断点恢复。没有CPT、公开HF发布或模型收益结论。下一步应先运行校准入口；成功封存后才能填写SFT入口的精确Drive run和归档SHA。

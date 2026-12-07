# Colab GitHub/HF入口交付（2026-11-30）

本次已重写生成器、材料、运行和收尾模块；每份notebook48行代码，最长单元格25行。代码固定commit `02f66b4b7fd87141ecd44c08ef9a3b275a1593f5`，已推送并实际从公开GitHub全新clone，54份源码文件逐一匹配Git blob。更新在[PR16](https://github.com/tkzzzzzz6/Ariadnian-agent/pull/16)，未合并main。

**HF材料发布仍被403阻塞。** 账号ttkqwe123已认证，但现有token没有本namespace创建dataset的权限。没有实际HF commit，因此模板保留dataset_revision=None，并在任何clone、安装或训练前停止；不能将这些模板当作可运行实验。SFT还须真实成功校准引用。已向维护者请求补齐本机experiments/.env的HF权限或先创建private仓库后授权写入，令牌不发送到聊天。

| 入口 | 私人Drive（待HF发布模板） | 代码行数 |
|---|---|---:|
| L4 l4_test | [Colab](https://colab.research.google.com/drive/1U_vFapocJD5Nq3ZDZplWBxjn-PiXpZ2P) | 48 |
| L4 sft | [Colab](https://colab.research.google.com/drive/1vF02ptflBOL28JZwzWQDhGfKE1PiJ3rp) | 48 |
| A100 calibration | [Colab](https://colab.research.google.com/drive/1RgZElp6Ja-7BbggzZ0TIb3Mw_HunOLOb) | 48 |
| A100 sft | [Colab](https://colab.research.google.com/drive/1TYLMYBhbaXralReD9mI1RkgHWMXb7Kr1) | 48 |

四份文件均LF、无输出、可编译，并验证了实际生成单元格在缺HF revision时无下载/安装副作用；私人Drive逐字节读回通过。原字节材料93文件、81,334,832B，完整内层审核锁及模型资产检查通过。材料清单SHA：`086c9448f740cf0412250ca7721dcc960bd5fea5299a5f44bbdd7cae84f4bbfe`。尚未将材料上传HF，不自动公开。

## 验证范围

- npm test：后端280、独立实验475、前端74通过；修复后的最终独立实验484 passed、3 skipped、175 subtests。
- Vite和offline fixture通过；WSL阶段/中断守卫21项通过。
- 独立审阅6项Important均增加复现并修复：Git忽略源码冒认、准备后替换校准、SDK离线缓存冒认HF来源、未知unassign重发/缺worker终态、审核包引用丢失、模型身份锁不一致。
- 原评分、真实人审和L4原生资源门保留；本次没有申请GPU或启动模型，不构成SFT/长文收益测量。

## 旧入口和后续

五份旧Drive notebook最新原文及已保存输出已[私人备份](https://drive.google.com/file/d/1TFQgnJXITwiA_DPGjqFah91MrkdVPiu5/view)，44,270B、SHA `0f92ff9e3e00d736ace8df928d6310f18d2b603f24722dce3841c2ce05933f41`，云端完整读回通过。目前保留旧入口，尚未Trash或删除；模型、数据、归档和run目录也未删除。

权限补齐后：上传private材料→固定实际HF commit→逐文件云端读回→生成正式新notebook→更新链接并核验→旧入口移入回收站。代码和数据版本分开锁定；现有实际人审无需重复批准。完整步骤见[工作流](../../../docs/gemma-phase2-hub-workflow.md)。

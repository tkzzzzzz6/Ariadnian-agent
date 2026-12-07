# HF 私有材料发布与网页授权计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 修复空权限凭据造成的发布阻塞，发布并核验真实私有材料版本；notebook支持用户网页设备码授权，再继续已授权的自动试跑。

**Architecture:** 控制端用官方HF CLI设备码授权取得本次发布权限，验证账号和private属性后上传原字节材料并完整回读。notebook优先使用有效Colab Secrets，缺失或无权读取时在临时子进程中运行固定版本CLI的Device Code OAuth，返回验证后的凭据供材料下载使用；临时缓存随后删除，不进入Drive/Git/训练子进程。

**Tech Stack:** huggingface_hub2.4.0、Python标准库、现有GitHub/HF/Drive薄入口及有界Colab runner。

**Spec:** 用户本轮明确要求私有发布、实际版本和继续自动试跑，并希望从notebook跳转网页授权。默认只完成校准、资源与两步SFT，不自动完整两臂训练。

## Global Constraints

- 保留原批准128/32、48来源及所有原始字节与模型/评分锁；不再索取已有内容批准。
- 原token当前实际权限为空；不能自行提升权限，由账号本人在官方网页授权。控制端发布权限与notebook下载用途分开，OAuth不宣称严格只读scope。
- 不将token/refresh token写入参数、日志、收据、Drive或Git credential。官方CLI缓存只写本任务临时位置；notebook认证结束后清理其临时缓存。
- 固定完整Git/HF revision及manifest SHA；新版本新文件，不改写历史模板和计划。
- runtime先检查当前分配与ownership，最多两次A100申请；既有授权允许新建L4备选，不操作用户无关会话。挂载由用户本人完成。

## Review Focus

1. 旧HF_TOKEN环境项不能覆盖新OAuth；缺权/错误账号/公开仓库不能冒充可用材料。
2. OAuth等待有上限；拒绝、超时、中断须终止自有登录进程并清理临时缓存。
3. CLI输出与异常不包含凭据；身份/文件版本核验不能因登录成功而跳过。
4. 私有仓库已有内容时先核对复用，不覆盖陌生或不匹配材料；失败状态保留。
5. Colab连接、分配、授权分别报告，只有真实阶段终态和Drive产物通过才能称为试跑完成。

## Tasks

- [ ] 核验权限、通过官方设备码授权；原材料本地检查、私有发布和逐文件回读，保存非秘密收据。
- [x] TDD实现hub_auth.py的Secrets/设备码/版本核验与清理，以及薄notebook接入、源码allowlist和兼容测试。
- [ ] 独立审阅、全套必要检查、PR更新；生成真实版本notebook并核验私人Drive字节。
- [ ] 检查Colab会话与网络，在授权GPU范围内启动；遇到真实Drive挂载前提请用户完成，随后继续有界试跑、报告、归档和释放。

## 本轮执行记录

- 原材料93文件、81,334,832B、manifest SHA `086c9448f740cf0412250ca7721dcc960bd5fea5299a5f44bbdd7cae84f4bbfe`重新核对通过。
- 原fine-grained token能认证，但global与个人namespace权限为空；查询404只能说明当前凭据不可见，不能单凭它认定私有仓库不存在。
- 官方CLI agent设备码请求成功；首个300秒请求未获得授权，到期未发出新凭据。等待用户准备好重新生成，或更新本机已有`.env`。
- Colab默认Requests传输TLS失败，使用本任务HTTPX传输适配并保持证书验证后，官方CLI会话查询成功；现有L4/T4均为未声明归属会话，保持不动，未创建新GPU。
- 独立审阅发现并修复：SDK401重复读取Colab vault、staging环境越出临时缓存；均有真实SDK离线RED→GREEN。接回不重新认证也有回归。

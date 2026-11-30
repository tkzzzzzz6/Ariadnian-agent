# HF权限诊断与网页登录交付（2026-11-30）

原Token可登录`ttkqwe123`，但实际全局和个人namespace权限数组为空；目标dataset查询404，不能由此断言私有仓库不存在。此前建仓403与本轮空权限证据一致。官方CLI设备码请求成功，但首个300秒请求未获得授权，已过期；程序尚未取得可用于本次发布的新凭据。

**实际材料还未上传HF，没有实际dataset revision，GPU试跑尚未启动。** 控制端私有上传必须先由账号本人完成新网页授权或更新已有`.env`，不能通过代码自行提升凭据权限。本批原数据/来源已有人审批准，不需重审。

## 已交付

- [网页授权自动入口](https://colab.research.google.com/drive/1cNBbioldS6b83jQl8kCew8saHSueJMmQ)：63行代码、最长单格25行、LF、无输出，固定公开源码commit `aaad29016e131cbb78d3ac41c605615f8e449bc7`。公开全新clone及56份源码blob已验证。
- 私人Drive13,919B，下载回读逐字节匹配；SHA `1226dffd4496abdb3fa0bd8cf06c6514de643bbd45095879f251f76f8a71ad12`。当前发布锁仍为`dataset_revision=None`，仅允许硬件预览，后续步骤停止；这份是待材料发布模板。
- 新`hub_auth.py`支持有效Colab Secrets及官方Device Code OAuth。用户在HF网页输入短码，程序自动继续，无需复制Token。官方CLI仅在VM的OS临时目录保存登录缓存，认证完成或失败后清理；不进入Drive、Git credential或运行收据。
- 认证再次验证真实账号、指定private仓库和完整HF版本。原run接回不重新登录或下载。登录权限以官方网页显示为准，不假称严格只读；需要单仓库只读限制时可使用fine-grained Token和Colab Secrets。

## 实测与范围

`npm test`通过：后端280、当时实验546、前端74；审阅修复后的最终`npm run test:experiments`为**548 passed、4 skipped、231 subtests passed**，另含13项JS入口测试。认证/新旧notebook定向测试66 passed、1 skipped、60 subtests。Vite构建通过，保留既有大chunk提示。

WSL标准库夹具验证了POSIX真实自有登录子进程成功、拒绝、超时和中断后的退出及临时缓存清理，共4项通过；这些是伪HF协议，未访问网络或实际登录。

独立审阅发现的两个Important均以真实SDK离线复现后修复：SDK401诊断会再次同步读取Colab vault，改为固定生产端点的有界显式身份请求；staging环境会越过临时HF_HOME，改为清除staging和自定义OAuth app覆盖项。另补充原run接回免认证及真实`hf.co`短域名输出回归。

当前控制端Requests访问Colab出现TLS EOF，保持证书验证的任务级HTTPX传输适配已使官方CLI会话查询成功。发现的现有L4/T4会话未声明本任务归属，保持不动，没有创建新GPU，也没有消耗本任务训练额度。

## 后续进入条件

1. 用户准备好时重新生成设备短码并完成官方网页授权，或更新本机已有Token的创建、读取、写入权限。不在聊天收集Token。
2. 通过账号与private属性检查，上传已批准原字节材料；若仓库已有内容先逐文件验证复用，不覆盖不匹配材料。完整回读后保存真实40位HF commit。
3. 生成新的固定版本入口，保留本模板历史字节；由本人完成真实Drive挂载，继续已授权A100/L4范围内的校准、资源和两步SFT。
4. 核对终态、完整best、Drive归档和flush，再停止本任务自有runtime。不执行CPT，不公开HF，不删除旧入口或实验产物。

原材料93文件、81,334,832B，manifest SHA `086c9448f740cf0412250ca7721dcc960bd5fea5299a5f44bbdd7cae84f4bbfe`重验通过。检查详情见[validation.json](validation.json)，入口发布信息见[delivery_manifest.json](delivery_manifest.json)，操作见[HF认证说明](../../../docs/gemma-phase2-hub-workflow.md#hf网页设备码授权)。

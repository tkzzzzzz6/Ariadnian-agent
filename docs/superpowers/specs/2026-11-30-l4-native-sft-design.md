# L4网页实验与真实SFT资源验证

用户明确要求生成L4版本notebook并实际测试，沿用已选择的网页入口、脚本、tmux和Drive方案。继续Issue15/PR16，不改维护者工作区或main。新增120/36的真实批准及原40组批准继续有效，不重复索取。

提供`l4_test`一体入口：snapshot→固定环境→Base96校准→seal→原生两臂prepare→合成8K/16K资源→真实SWIFT长文试跑。另提供L4完整SFT入口；前置校准与真实资源门通过后，仍使用128/32、每臂32更新、seed17、BF16 LoRA、8K及冻结250/150评测。

真实资源门从原批准train中确定性选择8条压力样本，覆盖最长原生内容及最长监督答案，保留完整32dev；输入逐条字节语义/ID/来源/审阅绑定不改，不选benchmark或dev进入训练。另建显式training export/plan，max_steps2、num_train_epochs2、batch1/累积8、每1步dev，保留原生训练器及完整best重载证明。该工程试跑不作为模型收益，不warm start正式训练；正式两臂重新从固定Base加载。

试跑使用独立`native_gate` Drive子目录，隔离正式best/进度；每个计划稳定一份完整best，释放前同样检查未发布checkpoint。失败保留收据，不改量化、不缩短上下文、不绕过准入或GPU核验。

修复释放重复执行：挂载前置检查；首次成功核验后把精确验证依据存本地release receipt；flush/unmount与后续tmux/claim/unassign分段记录。Drive已卸载时，仅有本run匹配的已验证收据和成功flush证据才能重试收尾；没有证据停止并提示挂载，不能造OWNER或自动重挂载。显式区分unassign请求与服务端释放确认。原已上传notebook/包保留，生成新版本与新SHA。

每run仍6小时工程预算，真实试跑单独1800秒；CLI最多两次新L4申请，先核对现有会话，不能重用未知runtime。只有实际runtime创建成功才请求用户完成人工Drive授权。GPU不可用时仍交付可审阅notebook、代码、测试和真实失败记录；不把准备当作执行。

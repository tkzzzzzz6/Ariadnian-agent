"""Colab网页观察与安全释放；输入身份绑定Git/HF材料，不获取或记录令牌。"""
from __future__ import annotations


def monitor(session, *, max_seconds=21800, interval=20):
    """只观察真实runner；中断等待不会自动停止后台训练。"""
    if type(max_seconds) not in (int, float) or not 0 < max_seconds <= 21800 or type(interval) not in (int, float) or interval < 0:
        raise ValueError('观察预算或间隔无效')
    root, drive_run = session['root'], session['drive_run']
    driver, run_id = session['driver'], session['run_id']
    from pathlib import Path
    import html, json, subprocess, sys, time
    from IPython.display import HTML, clear_output, display

    # 这是等待真实任务；不发送保活请求，不与忙碌 kernel 同时执行另一条观察单元格。
    deadline = time.monotonic() + max_seconds
    while time.monotonic() < deadline:
        observed = subprocess.run([sys.executable, str(driver), '--action', 'status', '--run-id', run_id],
                                  capture_output=True, text=True, timeout=15)
        if observed.returncode:
            raise RuntimeError('读取状态失败；保留 runtime 检查：' + observed.stderr)
        state = json.loads(observed.stdout)
        supervisor = state.get('supervisor') or {}
        complete = len(supervisor.get('completed_stages', []))
        total = max(1, int(supervisor.get('total_stages') or len(supervisor.get('stage_names', [])) or 1))
        clear_output(wait=True)
        # status 包含当前阶段、每臂 step/loss/dev/best 及最新日志；模型输出一律 HTML 转义。
        display(HTML('<h3>Phase 2 · ' + html.escape(run_id) + '</h3><progress max="' + str(total)
                     + '" value="' + str(complete) + '"></progress><pre>'
                     + html.escape(json.dumps(state, ensure_ascii=False, indent=2))
                     + '</pre><details><summary>原始 status stdout</summary><pre>'
                     + html.escape(observed.stdout) + '</pre></details>'))
        exit_path = root / 'evidence/supervisor_exit.json'
        if exit_path.is_file():
            terminal = json.loads(exit_path.read_text())
            print('真实最终状态:', terminal.get('status'), 'exit code:', terminal.get('exit_code'))
            print('归档:', drive_run / 'latest_archive.json', '完整 best:', drive_run / 'best')
            if terminal.get('status') == 'persistence_failed':
                raise RuntimeError('持久化失败；保留 runtime，先取回本地归档与完整 best')
            if terminal.get('status') == 'interrupted':
                raise RuntimeError('任务被中断；保留 runtime，检查本次日志与归档后按封存恢复说明处理，不自动释放')
            if terminal.get('status') not in ('succeeded', 'failed'):
                raise RuntimeError('最终状态未知；保留 runtime 检查')
            return terminal
        liveness = state.get('runner_liveness') or {}
        liveness_status = liveness.get('status', 'unknown')
        if liveness_status != 'running':
            raise RuntimeError('supervisor 未启动、已退出或存活未知（' + str(liveness_status)
                               + '）；没有最终安全收据，保留 runtime。请检查本次 tmux_start/runner 日志，'
                               + '确认状态后用 RESUME_RUN_ID 接回观察；不自动重启训练或释放。')
        time.sleep(interval)
    else:
        raise TimeoutError('观察达到 ' + str(max_seconds) + ' 秒上限；没有最终收据，不释放 runtime。请检查本次 owned tmux。')


def release_runtime(session, *, enabled=True, claim_path=None):
    """只在完整产物与持久化凭据通过时请求释放本run的VM。"""
    if not enabled:
        return {'status': 'retained', 'run_id': session['run_id']}
    root, drive_run, run_id = session['root'], session['drive_run'], session['run_id']
    from pathlib import Path, PurePosixPath
    import hashlib, json, math, os, re, subprocess, uuid
    from datetime import datetime, timezone

    if not re.fullmatch('[a-z0-9][a-z0-9_-]{0,63}', run_id) or root.name != 'ariadne_paired_' + run_id:
        raise ValueError('本地 run ownership 不匹配')
    if root.is_symlink() or drive_run.is_symlink():
        raise ValueError('run root 不能是符号链接')
    evidence = root / 'evidence'
    def read(path):
        if path.is_symlink():
            raise ValueError('释放收据不能是符号链接：' + str(path))
        return json.loads(path.read_text(encoding='utf-8'))
    def digest(path):
        value = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                value.update(block)
        return value.hexdigest()
    def save(path, value):
        if path.is_symlink():
            raise ValueError('释放收据不能是符号链接')
        temporary = path.with_name(path.name + '.tmp')
        with temporary.open('w', encoding='utf-8', newline='\n') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(temporary, path)
    def safe_relative(name):
        if not isinstance(name, str) or not name or any(ord(c) < 32 for c in name):
            raise ValueError('归档或 best 路径不安全')
        pure = PurePosixPath(name)
        if pure.is_absolute() or '..' in pure.parts or pure.as_posix() != name or '\\' in name or ':' in name:
            raise ValueError('归档或 best 路径不安全')
        return pure
    def checked_file(path, spec):
        if (path.is_symlink() or type(spec.get('bytes')) is not int or spec['bytes'] < 1
                or not re.fullmatch('[a-f0-9]{64}', spec.get('sha256', ''))
                or path.stat().st_size != spec['bytes'] or digest(path) != spec['sha256']):
            raise ValueError('归档或完整 best 的 SHA256/字节数读回不匹配')
    required = {'adapter_config.json', 'adapter_model.safetensors', 'optimizer.pt',
                'scheduler.pt', 'rng_state.pth', 'trainer_state.json'}
    def inspect_source(folder, selection):
        step, loss, files = selection.get('step'), selection.get('eval_loss'), selection.get('files', {})
        if (folder.is_symlink() or not folder.is_dir() or selection.get('schema_version') != 'complete-best-v1'
                or type(step) is not int or step < 1 or type(loss) not in (float, int) or not math.isfinite(loss)
                or folder.name != 'checkpoint-' + str(step) or not required <= set(files)):
            raise ValueError('完整 best/native 状态或本地 checkpoint 不完整')
        for name, spec in files.items():
            checked_file(folder.joinpath(*safe_relative(name).parts), spec)
        actual = set()
        for path in folder.rglob('*'):
            if path.is_symlink():
                raise ValueError('完整 best 不能包含符号链接')
            if path.is_file() and path.name != 'COMPLETE.json':
                actual.add(path.relative_to(folder).as_posix())
        trainer = read(folder / 'trainer_state.json')
        if (actual != set(files) or trainer.get('global_step') != step
                or trainer.get('best_global_step') != step or trainer.get('best_metric') != loss):
            raise ValueError('完整 best 文件清单或 trainer 状态不匹配')
    final_path = evidence / 'supervisor_exit.json'
    final = read(final_path)
    if (final.get('status') not in ('succeeded', 'failed') or final.get('persistence_status') != 'persisted'
            or final.get('unpublished_checkpoints') != [] or final.get('drive_run') != str(drive_run)
            or final.get('unconfirmed_workers') != [] or type(final.get('exit_code')) is not int
            or (final['status'] == 'succeeded' and final['exit_code'] != 0)):
        raise RuntimeError('最终持久化/完整 best 收据未通过；保留 runtime')
    manifest_sha = digest(root / 'bundle_manifest.json')
    input_sha = session['release']['sha256']
    if not re.fullmatch('[a-f0-9]{64}', input_sha):
        raise ValueError('输入身份指纹缺失')
    binding = {'run_id': run_id, 'root': str(root), 'drive_run': str(drive_run),
               'bundle_manifest_sha256': manifest_sha, 'input_identity_sha256': input_sha,
               'terminal_sha256': digest(final_path)}
    vm_claim_path = Path(claim_path) if claim_path is not None else Path('/content/.ariadne_phase2_owner.json')
    expected_claim = {'run_id': run_id, 'root': str(root), 'drive_run': str(drive_run),
                      'bundle_manifest_sha256': manifest_sha}
    def require_vm_claim(allow_missing=False):
        if not vm_claim_path.exists() and not vm_claim_path.is_symlink() and allow_missing:
            return False
        if read(vm_claim_path) != expected_claim:
            raise ValueError('VM ownership 不匹配；不 flush 或释放其他 run 的 runtime')
        return True
    # 已存在的跨 owner claim 总是优先拒绝；从不创建 OWNER 或自动重挂载 Drive。
    if vm_claim_path.exists() or vm_claim_path.is_symlink():
        require_vm_claim()
    # 从本地计划、best 选择及真实产物推导预期发布，不能仅遍历尚存的 Drive 目录。
    local_sources = []
    expected_stores = {}
    paired = root / 'experiments/ms_swift/.cache/paired'
    completed = final.get('completed_stages', []) or []
    for arm, relative, store_name, stage_name in [
            ('short', 'short', 'best/short-seed17', 'train_short'),
            ('long', 'long', 'best/long-seed17', 'train_long'),
            ('long', 'native_gate/long', 'native_gate/best/long-seed17', 'native_gate')]:
        plan_path = paired / relative / 'plan/launch_plan.json'
        selected_path = plan_path.parent / 'training_audit/best.json'
        candidates = list((plan_path.parent / 'checkpoints').glob('checkpoint-*'))
        stage_claimed = stage_name in completed
        reload_path = evidence / ('native_sft_gate.json' if stage_name == 'native_gate' else arm + '_checkpoint_reload.json')
        if reload_path.exists():
            reload = read(reload_path)
            stage_claimed = stage_claimed or reload.get('checkpoint_reload_verified') is True or reload.get('best_step') is not None
        if not plan_path.exists():
            if candidates or selected_path.exists() or stage_claimed:
                raise ValueError('已产生 checkpoint 或完成训练，但本地绑定 plan 缺失')
            continue
        plan = read(plan_path)
        checkpoint_dir = Path(plan.get('checkpoint_dir', ''))
        if (Path(plan.get('output_dir', '')) != plan_path.parent or checkpoint_dir != plan_path.parent / 'checkpoints'
                or checkpoint_dir.is_symlink() or not checkpoint_dir.resolve().is_relative_to(root.resolve())):
            raise ValueError('本地 checkpoint 路径与原 plan/run 不匹配')
        if not candidates and not selected_path.exists() and not stage_claimed:
            continue
        selected = read(selected_path)
        plan_sha = digest(plan_path)
        if (selected.get('owner') != 'plan-' + plan_sha
                or selected.get('provenance', {}).get('plan_sha256') != plan_sha
                or len(candidates) != 1):
            raise ValueError('本地 best 选择、完整 checkpoint 或精确 plan provenance 不匹配')
        inspect_source(candidates[0], selected)
        source = {'store': store_name, 'plan': plan_path.relative_to(root).as_posix(), 'plan_sha256': plan_sha,
            'selection': selected_path.relative_to(root).as_posix(), 'selection_sha256': digest(selected_path),
            'checkpoint': candidates[0].relative_to(root).as_posix(), 'files': selected['files']}
        local_sources.append(source)
        expected_stores[store_name] = {'selection': selected, 'source': source}
    validation_path = evidence / 'browser_release_validation.json'
    validation = read(validation_path) if validation_path.exists() else None
    if validation is not None:
        if (validation.get('schema_version') != 'phase2-browser-release-v2'
                or validation.get('status') != 'validated'
                or any(validation.get(key) != value for key, value in binding.items())
                or validation.get('vm_claim') != expected_claim
                or validation.get('owner', {}).get('run_id') != run_id
                or validation.get('owner', {}).get('bundle_manifest_sha256') != manifest_sha
                or validation.get('local_best_sources') != local_sources
                or validation.get('best_publication') != {'persistence_status': 'persisted', 'unpublished_checkpoints': []}):
            raise ValueError('本地已验证释放收据与本 run/输入/最终状态不匹配')
    validation_sha = digest(validation_path) if validation is not None else None
    def stage(name, status):
        path = evidence / ('browser_' + name + '.json')
        if not path.exists():
            return None
        data = read(path)
        if (validation_sha is None or data.get('validation_sha256') != validation_sha
                or data.get('status') != status or any(data.get(key) != value for key, value in binding.items())):
            raise ValueError('本地释放阶段收据不匹配：' + name)
        return data
    def record(name, status, **extra):
        data = {**binding, 'status': status, 'validation_sha256': validation_sha,
                'utc': datetime.now(timezone.utc).isoformat(),
                'cloud_persistence': 'not_independently_verified', **extra}
        save(evidence / ('browser_' + name + '.json'), data)
        return data
    def require_flush():
        started = stage('flush_started', 'started')
        succeeded = stage('flush_succeeded', 'succeeded')
        if (not started or not succeeded or succeeded.get('unmounted') is not True
                or succeeded.get('timeout_ms') != 60000 or not succeeded.get('attempt_id')
                or succeeded['attempt_id'] != started.get('attempt_id')):
            raise RuntimeError('Drive 未挂载且没有匹配的已验证释放/成功 flush 收据；请人工挂载后重新核验')
    def finish_claim():
        record('claim_started', 'started')
        try:
            existed = require_vm_claim(allow_missing=True)
            if existed:
                vm_claim_path.unlink()
            record('claim_succeeded', 'succeeded', result='removed' if existed else 'already_absent')
        except BaseException as exc:
            record('claim_failed', 'failed', error_type=type(exc).__name__, error=str(exc))
            raise
    def requested_result():
        return {'status': 'unassign_requested', 'run_id': run_id, 'service_release_confirmed': False}
    mounted = os.path.ismount('/content/drive')
    if not mounted and validation is None:
        raise RuntimeError('Drive 未挂载且没有本 run 的已验证释放收据；请人工挂载后重新核验，不补造 OWNER')
    requested = stage('unassign_requested', 'unassign_requested')
    if requested is not None:
        require_flush()
        if require_vm_claim(allow_missing=True):
            finish_claim()
        print('已记录 unassign 请求返回；不重复请求，尚未确认服务端释放。')
        return requested_result()
    if stage('unassign_started', 'requesting') is not None:
        raise RuntimeError('上次unassign可能已发送，结果未知；请核对服务端，不自动重复请求')
    require_vm_claim()
    if mounted:
        owner_path = drive_run / 'OWNER.json'
        owner = read(owner_path)
        if owner.get('run_id') != run_id or owner.get('bundle_manifest_sha256') != manifest_sha:
            raise ValueError('Drive OWNER 不匹配；保留 runtime')
        if read(drive_run / 'supervisor_exit.json') != final:
            raise ValueError('Drive 最终收据读回不匹配；保留 runtime')
        receipt = read(drive_run / 'latest_archive.json')
        pure = safe_relative(receipt.get('relative_path', ''))
        if pure.parts[0] != 'artifacts' or receipt.get('best_stored_separately') is not True:
            raise ValueError('归档发布收据不完整')
        checked_file(drive_run.joinpath(*pure.parts), receipt)
        best_proofs = []
        expected_folders = set()
        for store_name, expected in expected_stores.items():
            selected, source = expected['selection'], expected['source']
            store = drive_run.joinpath(*safe_relative(store_name).parts)
            if store.is_symlink() or read(store / 'OWNER.json') != {'owner': 'plan-' + source['plan_sha256']}:
                raise ValueError('预期完整 best 的发布 store/owner 缺失或不匹配')
            folders = list(store.glob('checkpoint-*'))
            folder = store / ('checkpoint-' + str(selected['step']))
            if len(folders) != 1 or folders[0] != folder:
                raise ValueError('预期完整 best checkpoint 缺失或代次不匹配')
            complete_path = folder / 'COMPLETE.json'
            if read(complete_path) != selected:
                raise ValueError('Drive best 与本地精确选择/provenance 不匹配')
            inspect_source(folder, selected)
            expected_folders.add(folder)
            best_proofs.append({'relative_path': complete_path.relative_to(drive_run).as_posix(),
                'sha256': digest(complete_path), 'owner_sha256': digest(store / 'OWNER.json'),
                'plan_sha256': source['plan_sha256'], 'local_selection_sha256': source['selection_sha256'],
                'files': selected['files']})
        for base in [drive_run / 'best', drive_run / 'native_gate/best']:
            if base.is_symlink():
                raise ValueError('best 目录不能是符号链接')
            if not base.is_dir():
                continue
            for folder in sorted(base.rglob('checkpoint-*')):
                if folder.is_symlink() or folder not in expected_folders:
                    raise ValueError('Drive best 没有匹配的本地完整产物和精确 plan')
        current = {**binding, 'schema_version': 'phase2-browser-release-v2', 'status': 'validated',
            'vm_claim': expected_claim, 'owner': owner, 'owner_sha256': digest(owner_path),
            'archive': {'relative_path': receipt['relative_path'], 'sha256': receipt['sha256'], 'bytes': receipt['bytes']},
            'best_publication': {'persistence_status': 'persisted', 'unpublished_checkpoints': []},
            'best_proofs': best_proofs, 'local_best_sources': local_sources}
        if validation is not None and current != validation:
            raise ValueError('Drive 与原已验证释放收据不同；保留原证据，不覆盖')
        if not os.path.ismount('/content/drive'):
            raise RuntimeError('Drive 核验时挂载已丢失；不生成验证凭据或释放 runtime')
        require_vm_claim()
        if validation is None:
            save(validation_path, current)
            validation = current
            validation_sha = digest(validation_path)
        from google.colab import drive
        attempt = uuid.uuid4().hex
        record('flush_started', 'started', attempt_id=attempt, timeout_ms=60000)
        try:
            drive.flush_and_unmount(timeout_ms=60000)
            if os.path.ismount('/content/drive'):
                raise RuntimeError('flush 返回后 Drive 仍挂载；保留 runtime')
            record('flush_succeeded', 'succeeded', attempt_id=attempt, timeout_ms=60000, unmounted=True)
        except BaseException as exc:
            record('flush_failed', 'failed', attempt_id=attempt, timeout_ms=60000,
                   error_type=type(exc).__name__, error=str(exc))
            raise
    else:
        require_flush()
    require_vm_claim()
    if stage('tmux_succeeded', 'succeeded') is None:
        record('tmux_started', 'started')
        try:
            subprocess.run(['tmux', 'kill-session', '-t', '=ariadne-phase2-' + run_id], check=True, timeout=15)
            record('tmux_succeeded', 'succeeded')
        except BaseException as exc:
            record('tmux_failed', 'failed', error_type=type(exc).__name__, error=str(exc))
            raise
    require_vm_claim()
    from google.colab import runtime
    attempt = uuid.uuid4().hex
    record('unassign_started', 'requesting', attempt_id=attempt)
    try:
        runtime.unassign()
    except BaseException as exc:
        record('unassign_unknown', 'unknown', attempt_id=attempt, error_type=type(exc).__name__, error=str(exc))
        raise
    record('unassign_requested', 'unassign_requested', attempt_id=attempt, service_release_confirmed=False)
    finish_claim()
    print('有界 flush/unmount 已通过，unassign 请求已返回；云端持久化与服务端释放均未独立确认。')
    return requested_result()

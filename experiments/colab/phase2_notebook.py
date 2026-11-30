"""生成绑定精确输入、可接回观察且有界释放的 Phase 2 Colab 入口。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import re


BOOTSTRAP = '''from pathlib import Path, PurePosixPath
import hashlib, importlib.util, json, os, re, shutil, subprocess, sys, uuid, zipfile
from datetime import datetime, timezone

def exact_hash(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()

def mydrive_path(value):
    if not isinstance(value, str) or not value or any(ord(c) < 32 for c in value):
        raise ValueError('需要安全的 MyDrive 相对路径')
    pure = PurePosixPath(value)
    if (pure.is_absolute() or not pure.parts or pure.parts[0] != 'MyDrive'
            or len(pure.parts) < 2 or '..' in pure.parts or pure.as_posix() != value
            or '\\\\' in value or ':' in value):
        raise ValueError('需要安全的 MyDrive 相对路径')
    return Path('/content/drive').joinpath(*pure.parts)

# 待封存 SFT 模板在任何安装、解包或 start 前拒绝；编辑参数后重新运行此格。
if RELEASE['mode'] == 'sft':
    if not CALIBRATION_RUN or not re.fullmatch('[a-f0-9]{64}', CALIBRATION_SHA256 or ''):
        raise ValueError('待校准封存：请先填写精确 CALIBRATION_RUN 和 CALIBRATION_SHA256，当前不启动训练')
    calibration_run = mydrive_path(CALIBRATION_RUN)
else:
    calibration_run = None
if RELEASE['expected_gpu'] not in ('A100', 'L4') or (RELEASE['mode'] == 'sft' and RELEASE['expected_gpu'] != 'A100'):
    raise ValueError('SFT 仅允许 A100；校准只能明确选择 A100 或 L4')
if not os.path.ismount('/content/drive'):
    raise RuntimeError('请先完成 Drive 挂载')
vm_claim_path = Path('/content/.ariadne_phase2_owner.json')
if vm_claim_path.is_symlink():
    raise ValueError('VM ownership 收据不能是符号链接')
if RESUME_RUN_ID is None and vm_claim_path.exists():
    claimed = json.loads(vm_claim_path.read_text())
    raise RuntimeError('此 VM 已由 run_id=' + str(claimed.get('run_id', 'unknown'))
                       + ' 占用；请设置 RESUME_RUN_ID 接回原 run，不自动删除 ownership 收据')
bundle = mydrive_path(RELEASE['drive_bundle'])
if exact_hash(bundle) != RELEASE['sha256']:
    raise ValueError('输入包 SHA256 不符；没有启动任务')
if RESUME_RUN_ID is None and globals().get('run_id'):
    raise RuntimeError('本 kernel 已有 run_id；请设置 RESUME_RUN_ID 接回原 run，避免重复启动训练')
if RESUME_RUN_ID is not None and not re.fullmatch('[a-z0-9][a-z0-9_-]{0,63}', RESUME_RUN_ID):
    raise ValueError('接回 run_id 必须是 1-64 位小写 ASCII 字母、数字、下划线或连字符')
run_id = RESUME_RUN_ID or ('phase2_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
root = Path('/content') / ('ariadne_paired_' + run_id)
drive_run = Path('/content/drive/MyDrive/Ariadne/experiments') / run_id
driver = root / 'experiments/colab/phase2_job.py'
print('run_id:', run_id, flush=True)
print('root:', root, flush=True)
print('Drive:', drive_run, flush=True)
if root.is_symlink() or drive_run.is_symlink():
    raise ValueError('拒绝符号链接 run root')
if RESUME_RUN_ID:
    # 只接回原 run；用原 ZIP 核对本地脚本与输入，不改旧计划的绝对路径。
    owner = json.loads((drive_run / 'OWNER.json').read_text())
    manifest_path = root / 'bundle_manifest.json'
    if owner.get('run_id') != run_id or owner.get('bundle_manifest_sha256') != exact_hash(manifest_path):
        raise ValueError('接回 run 的 OWNER 不匹配')
    expected_claim = {'run_id': run_id, 'root': str(root), 'drive_run': str(drive_run),
                      'bundle_manifest_sha256': exact_hash(manifest_path)}
    if json.loads(vm_claim_path.read_text()) != expected_claim:
        raise ValueError('接回 run 的 VM ownership 不匹配；不启动或释放任务')
    with zipfile.ZipFile(bundle) as archive:
        if archive.read('bundle_manifest.json') != manifest_path.read_bytes():
            raise ValueError('接回 run 的输入包与原 manifest 不匹配')
    manifest = json.loads(manifest_path.read_text())
    for name, spec in manifest['files'].items():
        pure = PurePosixPath(name)
        if pure.is_absolute() or '..' in pure.parts or pure.as_posix() != name or '\\\\' in name or ':' in name:
            raise ValueError('接回 manifest 路径不安全')
        local = root.joinpath(*pure.parts)
        if local.is_symlink() or exact_hash(local) != spec['sha256']:
            raise ValueError('接回 run 的文件已改变：' + name)
    print('已接回原 run；没有再次调用 start，也没有重新训练。')
else:
    if root.exists() or drive_run.exists():
        raise ValueError('run 已存在；请用 RESUME_RUN_ID 接回，不能覆盖或重复训练')
    bootstrap = Path('/content') / ('ariadne_bootstrap_' + run_id)
    bootstrap.mkdir()
    # 整包指纹已验证，再取出随包的 stdlib 校验器进行安全解包。
    with zipfile.ZipFile(bundle) as archive:
        (bootstrap / 'remote_job.py').write_bytes(archive.read('experiments/colab/remote_job.py'))
    spec = importlib.util.spec_from_file_location('ariadne_bootstrap_' + run_id, bootstrap / 'remote_job.py')
    remote_job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(remote_job)
    remote_job.unpack(bundle, RELEASE['sha256'], root)
    if not shutil.which('tmux'):
        subprocess.run(['apt-get', 'update', '-qq'], check=True, timeout=180)
        subprocess.run(['apt-get', 'install', '-y', '-qq', 'tmux'], check=True, timeout=180)
    argv = [sys.executable, str(driver), '--action', 'start', '--mode', RELEASE['mode'],
            '--expected-gpu', RELEASE['expected_gpu'], '--run-id', run_id, '--drive-run', str(drive_run)]
    if calibration_run is not None:
        argv += ['--calibration-run', str(calibration_run), '--calibration-sha256', CALIBRATION_SHA256]
    for license_name in ALLOW_LICENSES:
        argv += ['--allow-license', license_name]
    subprocess.run(argv, check=True, timeout=90)
print('接回观察：把参数格 RESUME_RUN_ID 设为', repr(run_id), '，再运行参数、启动/接回、观察格。')
print('终端：tmux attach-session -t ariadne-phase2-' + run_id)
'''


MONITOR = '''from pathlib import Path
import html, json, subprocess, sys, time
from IPython.display import HTML, clear_output, display

# 这是等待真实任务；不发送保活请求，不与忙碌 kernel 同时执行另一条观察单元格。
deadline = time.monotonic() + 21800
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
        break
    liveness = state.get('runner_liveness') or {}
    liveness_status = liveness.get('status', 'unknown')
    if liveness_status != 'running':
        raise RuntimeError('supervisor 未启动、已退出或存活未知（' + str(liveness_status)
                           + '）；没有最终安全收据，保留 runtime。请检查本次 tmux_start/runner 日志，'
                           + '确认状态后用 RESUME_RUN_ID 接回观察；不自动重启训练或释放。')
    time.sleep(20)
else:
    raise TimeoutError('观察达到 21800 秒上限；没有最终收据，不释放 runtime。请检查本次 owned tmux。')
'''


RELEASE = '''from pathlib import Path, PurePosixPath
import hashlib, json, os, re, subprocess
from datetime import datetime, timezone

def release_owned_runtime():
    if not re.fullmatch('[a-z0-9][a-z0-9_-]{0,63}', run_id) or root.name != 'ariadne_paired_' + run_id:
        raise ValueError('本地 run ownership 不匹配')
    if root.is_symlink() or drive_run.is_symlink():
        raise ValueError('run root 不能是符号链接')
    final = json.loads((root / 'evidence/supervisor_exit.json').read_text())
    if (final.get('status') not in ('succeeded', 'failed') or final.get('persistence_status') != 'persisted'
            or final.get('unpublished_checkpoints') != [] or final.get('drive_run') != str(drive_run)
            or not isinstance(final.get('exit_code'), int)
            or (final['status'] == 'succeeded' and final['exit_code'] != 0)):
        raise RuntimeError('最终持久化/完整 best 收据未通过；保留 runtime')
    owner = json.loads((drive_run / 'OWNER.json').read_text())
    manifest_sha = hashlib.sha256((root / 'bundle_manifest.json').read_bytes()).hexdigest()
    if owner.get('run_id') != run_id or owner.get('bundle_manifest_sha256') != manifest_sha:
        raise ValueError('Drive OWNER 不匹配；保留 runtime')
    vm_claim_path = Path('/content/.ariadne_phase2_owner.json')
    expected_claim = {'run_id': run_id, 'root': str(root), 'drive_run': str(drive_run),
                      'bundle_manifest_sha256': manifest_sha}
    def require_vm_claim():
        if vm_claim_path.is_symlink() or json.loads(vm_claim_path.read_text()) != expected_claim:
            raise ValueError('VM ownership 不匹配；不 flush 或释放其他 run 的 runtime')
    require_vm_claim()
    if json.loads((drive_run / 'supervisor_exit.json').read_text()) != final:
        raise ValueError('Drive 最终收据读回不匹配；保留 runtime')
    receipt = json.loads((drive_run / 'latest_archive.json').read_text())
    name = receipt.get('relative_path', '')
    pure = PurePosixPath(name)
    if (not name or pure.is_absolute() or '..' in pure.parts or pure.as_posix() != name
            or '\\\\' in name or ':' in name or not pure.parts or pure.parts[0] != 'artifacts'
            or not re.fullmatch('[a-f0-9]{64}', receipt.get('sha256', ''))):
        raise ValueError('归档收据路径或指纹不安全')
    artifact = drive_run.joinpath(*pure.parts)
    sha = hashlib.sha256()
    with artifact.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            sha.update(block)
    if artifact.is_symlink() or artifact.stat().st_size != receipt.get('bytes') or sha.hexdigest() != receipt['sha256']:
        raise ValueError('归档 SHA256/字节数读回不匹配；保留 runtime')
    evidence = root / 'evidence'
    def record(status, **extra):
        data = {'status': status, 'run_id': run_id, 'timeout_ms': 60000,
                'utc': datetime.now(timezone.utc).isoformat(), 'archive_sha256': receipt['sha256'],
                'drive_readback': 'verified', 'cloud_persistence': 'not_independently_verified', **extra}
        (evidence / ('browser_flush_' + status + '.json')).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + '\\n', encoding='utf-8')
    from google.colab import drive, runtime
    record('started')
    try:
        drive.flush_and_unmount(timeout_ms=60000)
        if os.path.ismount('/content/drive'):
            raise RuntimeError('flush 返回后 Drive 仍挂载；保留 runtime')
        record('succeeded', unmounted=True)
    except BaseException as exc:
        record('failed', error_type=type(exc).__name__, error=str(exc))
        raise
    print('归档读回与有界 flush/unmount 已通过；没有独立验证云端持久化。')
    require_vm_claim()
    subprocess.run(['tmux', 'kill-session', '-t', '=ariadne-phase2-' + run_id], check=False, timeout=15)
    require_vm_claim()
    vm_claim_path.unlink()
    runtime.unassign()

if RELEASE_RUNTIME:
    release_owned_runtime()
else:
    print('RELEASE_RUNTIME=False；保留本次 runtime，核对后可单独重运行此释放格。')
'''


def _safe_mydrive(value):
    if not isinstance(value, str) or not value or any(ord(char) < 32 for char in value):
        return False
    pure = PurePosixPath(value)
    return (not pure.is_absolute() and len(pure.parts) >= 2 and pure.parts[0] == 'MyDrive'
            and '..' not in pure.parts and pure.as_posix() == value and '\\' not in value and ':' not in value)


def build_notebook(drive_bundle, sha256, output, *, mode='calibration', expected_gpu='A100',
                   calibration_run=None, calibration_sha256=None, allow_pending_calibration=False):
    if not _safe_mydrive(drive_bundle) or not re.fullmatch('[a-f0-9]{64}', sha256 or ''):
        raise ValueError('notebook requires a safe MyDrive path and exact SHA256')
    if mode not in ('calibration', 'sft') or expected_gpu not in ('A100', 'L4') or (mode == 'sft' and expected_gpu != 'A100'):
        raise ValueError('calibration requires A100/L4; sft requires A100')
    pending = mode == 'sft' and calibration_run is None and calibration_sha256 is None
    if (mode == 'sft' and not (pending and allow_pending_calibration)
            and (not _safe_mydrive(calibration_run) or not re.fullmatch('[a-f0-9]{64}', calibration_sha256 or ''))):
        raise ValueError('SFT requires an exact sealed calibration MyDrive path and SHA256')
    if mode == 'calibration' and (calibration_run is not None or calibration_sha256 is not None):
        raise ValueError('calibration does not consume a previous calibration run')

    def cell(kind, source, tag):
        result = {'cell_type': kind, 'metadata': {'tags': [tag]}, 'source': source.splitlines(keepends=True)}
        if kind == 'code':
            result.update(execution_count=None, outputs=[])
        return result

    title = '校准与真实资源验证' if mode == 'calibration' else '配对 SFT 与冻结测评'
    pending_note = '\n**待校准封存，当前不启动训练。** 先填写下方两个校准参数，再运行启动格。\n' if pending else ''
    description = f'''# Gemma Phase 2 · {expected_gpu} · {title}
{pending_note}
在 Colab 明确选择 **{expected_gpu}**，完成 Drive 人工授权，再顺序运行。输入 ZIP 与校准归档均绑定精确 SHA256；不携带 GitHub 身份或密钥。

校准执行 Base/bf16、96 条开发校准、严格复核和确认封存，以及真实 8K 训练/16K 推理资源检查。SFT 在 A100 复核封存及真实人工准入后使用 128 train / 32 dev，两臂各 32 更新、seed 17、batch 1/累积 8，每 2 步 dev 选 best；旧 250 与新 150 分别报告。

网页显示真实阶段、loss、dev、best 和日志；tmux 负责后台执行，不能防止 VM 被回收。每 run 累计 6 小时是工程预算。失败保留分母和日志，不依据分数重试；本 notebook 未执行不代表实验完成。

观察单元格运行时 kernel 忙碌。需要中断观察时，中断只停止前台等待，后台任务继续；先让该单元格结束，再重新观察。不要同时向同一忙碌 kernel 提交另一条执行。

启动前打印 run_id、root 和 Drive 位置。若任务没有成功启动、后台进程退出或存活未知，观察格立即停止并提示检查日志及接回；supervisor 被中断时保留 runtime，不自动重启或释放。
'''
    config = ('# 修改这些参数后重新运行本格；接回原 run 不重新启动训练。\nRELEASE = '
              + repr({'drive_bundle': drive_bundle, 'sha256': sha256, 'mode': mode, 'expected_gpu': expected_gpu})
              + '\nCALIBRATION_RUN = ' + repr(calibration_run) + '\nCALIBRATION_SHA256 = ' + repr(calibration_sha256)
              + "\nRESUME_RUN_ID = None\nRELEASE_RUNTIME = True\n"
              + "ALLOW_LICENSES = ['PSF-2.0', 'CC-BY-4.0', 'CC-BY-SA-4.0 AND MIT-0', 'BSD-3-Clause']\n")
    cells = [cell('markdown', description, 'intro'),
             cell('code', '# Drive 挂载需要本人完成 Google 授权。\nfrom google.colab import drive\ndrive.mount("/content/drive")\n', 'mount'),
             cell('code', config, 'parameters'), cell('code', BOOTSTRAP, 'bootstrap'),
             cell('markdown', '## 观察与恢复\n\n首次运行直接执行下一格。断开后在**同一 VM**重新挂载，设置参数格 `RESUME_RUN_ID` 为打印的原 run_id，再运行参数格、启动/接回格和观察格；只读取现有 root，不重新训练。VM 独占收据会阻止其他 kernel 启动另一 run，不能自动清除旧收据。终端可用 `tmux attach-session -t ariadne-phase2-<run_id>`；CLI 可对已有 run 调用 `phase2_job.py --action capture --run-id <run_id>`。跨 VM 使用封存恢复入口，不手改历史计划路径。\n', 'recovery'),
             cell('code', MONITOR, 'monitor'),
             cell('markdown', '## 单独的安全释放\n\n最终收据、完整 best 发布、归档 SHA256 和字节数、Drive OWNER 均通过后，执行最多 60 秒 flush/unmount，再释放本次 owned runtime。任何未知、忙碌、取消、超时或持久化失败均保留 runtime。FUSE 读回与 flush 成功不能单独证明云端落盘；本地 `browser_flush_*.json` 记录真实结果。可把 `RELEASE_RUNTIME=False` 保留 VM 手工检查。\n', 'release-help'),
             cell('code', RELEASE, 'release')]
    notebook = {'nbformat': 4, 'nbformat_minor': 5,
                'metadata': {'accelerator': 'GPU', 'colab': {'gpuType': expected_gpu},
                             'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}}, 'cells': cells}
    for item in cells:
        if item['cell_type'] == 'code':
            compile(''.join(item['source']), '<phase2-notebook>', 'exec')
    with Path(output).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(notebook, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    return Path(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--drive-bundle', required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--mode', choices=['calibration', 'sft'], default='calibration')
    parser.add_argument('--expected-gpu', choices=['A100', 'L4'], default='A100')
    parser.add_argument('--calibration-run')
    parser.add_argument('--calibration-sha256')
    parser.add_argument('--allow-pending-calibration', action='store_true')
    args = parser.parse_args()
    print(build_notebook(args.drive_bundle, args.sha256, args.output, mode=args.mode,
        expected_gpu=args.expected_gpu, calibration_run=args.calibration_run,
        calibration_sha256=args.calibration_sha256, allow_pending_calibration=args.allow_pending_calibration))


if __name__ == '__main__':
    main()

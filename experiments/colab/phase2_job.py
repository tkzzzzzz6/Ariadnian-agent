"""新开发校准与配对SFT：有界执行、真实门、tmux观察、Drive逐阶段归档。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

import paired_job as job
import remote_job as legacy
import tmux_runner as runner
from training_audit import file_hash, save

DRIVE_PARENT = Path('/content/drive/MyDrive/Ariadne/experiments')
MAX_SECONDS = 21600
VM_CLAIM = Path('/content/.ariadne_phase2_owner.json')


def validate_request(mode, gpu, calibration_run, calibration_sha256):
    if mode not in {'calibration', 'sft', 'l4_test', 'pilot'} or gpu not in {'A100', 'L4'} or mode == 'l4_test' and gpu != 'L4':
        raise ValueError('explicit A100/L4 required; integrated L4 test requires L4')
    if mode != 'sft' and (calibration_run is not None or calibration_sha256 is not None):
        raise ValueError('calibration/test creates its own Base protocol; no prior reference allowed')
    if mode == 'sft':
        path = Path(calibration_run or '')
        if (not calibration_run or path.parent != DRIVE_PARENT or '..' in path.parts
                or not re.fullmatch(r'[a-f0-9]{64}', calibration_sha256 or '')):
            raise ValueError('SFT requires one exact calibration Drive run and archive SHA256')


def work(root):
    return root / 'experiments/ms_swift'


def outputs(root):
    return work(root) / '.cache/paired/phase2'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def bound_gpu(root, mode, gpu, *, check_hardware=True):
    """自动选择必须属于原始输入；CLI和supervisor不能绕过Notebook的选择。"""
    path = root / 'evidence/gpu_selection.json'
    if mode != 'pilot' and not path.exists():
        return None
    from hardware_profile import validate_selection, verify_selection
    spec = read(root / 'bundle_manifest.json').get('files', {}).get('evidence/gpu_selection.json')
    if (path.is_symlink() or not spec or not path.is_file()
            or spec != {'bytes': path.stat().st_size, 'sha256': file_hash(path)}):
        raise ValueError('pilot requires its original hash-bound GPU selection')
    selection = validate_selection(read(path))
    if selection['mode'] != mode or selection['expected_gpu'] != gpu:
        raise ValueError('mode/GPU differs from the original hardware selection')
    if check_hardware:
        verify_selection(selection)
    return spec['sha256']


def claim_runtime(root, drive_run, claim_path=None):
    claim_path = Path(claim_path) if claim_path is not None else VM_CLAIM
    owner = {'run_id': root.name.removeprefix('ariadne_paired_'), 'root': str(root),
             'drive_run': str(drive_run), 'bundle_manifest_sha256': file_hash(root / 'bundle_manifest.json')}
    try:
        fd = os.open(claim_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise ValueError('VM already claimed; reconnect the existing run instead of starting another') from None
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        json.dump(owner, stream, ensure_ascii=False)
        stream.write('\n')
    return owner


def snapshot_inputs(root, drive_run):
    job.command(root, 'drive_inputs', [sys.executable, Path(__file__).resolve(), '--action', 'snapshot-inputs',
        '--run-id', root.name.removeprefix('ariadne_paired_'), '--drive-run', drive_run], timeout=180)


def snapshot_inputs_child(root, drive_run):
    shutil.copytree(root / 'inputs', drive_run / 'inputs')
    for path in (root / 'inputs').rglob('*'):
        if path.is_file() and file_hash(path) != file_hash(drive_run / path.relative_to(root)):
            raise ValueError('nested Drive inputs changed')


def training_preflight(root):
    """先核对实际用户批准和每条凭据；真正导出仍由cpt准入和SWIFT模板把关。"""
    folder = root / 'inputs'
    approval = read(folder / 'approval.json')
    names = {'short_records.jsonl', 'long_records.jsonl', 'sources.jsonl',
             'short_reviews.jsonl', 'long_reviews.jsonl', 'source_reviews.jsonl'}
    if (approval.get('schema_version') != 'phase2-human-approval-v1'
            or approval.get('scope') != 'internal_sft_only' or approval.get('reviewer_type') != 'human'
            or not approval.get('user_statement') or set(approval.get('files', {})) != names
            or any(file_hash(folder / n) != approval['files'][n] for n in names)):
        raise ValueError('missing, incomplete or changed exact human approval')
    for name in ('short_reviews.jsonl', 'long_reviews.jsonl', 'source_reviews.jsonl'):
        for item in rows(folder / name):
            if (item.get('decision') != 'approved' or item.get('license_decision') != 'approved'
                    or item.get('reviewer_type') not in {'human', 'ai_assisted_human'}
                    or not all(item.get(k) for k in ('reviewer', 'reason', 'license_evidence'))):
                raise ValueError('all records/sources require actual human review')
    records = {arm: rows(folder / (arm + '_records.jsonl')) for arm in ('short', 'long')}
    job.paired_record_contract(records)
    counts = {s: sum(r['split'] == s for r in records['short']) for s in ('train', 'dev')}
    if counts != {'train': 128, 'dev': 32}:
        raise ValueError('this frozen phase2 pilot requires exact128train32dev')
    return counts


def setup(root, gpu):
    legacy.check_gpu(root, expected_gpu=gpu)
    if not shutil.which('uv'):
        job.command(root, 'installer', [sys.executable, '-m', 'pip', 'install', 'uv'], timeout=300)
    job.command(root, 'python312', ['uv', 'python', 'install', '3.12'], timeout=600)
    legacy.command = job.command
    legacy.setup(root, expected_gpu=gpu)
    job.command(root, 'scoring_dependencies', [root / '.venv/bin/python', '-m', 'pip', 'install',
                'jieba==0.42.1', 'rouge==1.0.1', 'fuzzywuzzy==0.18.0'], timeout=300)
    job.command(root, 'final_pip_freeze', [root / '.venv/bin/python', '-m', 'pip', 'freeze'], timeout=120)


def module(root, name, package, arguments, timeout=300):
    return job.command(root, name, [root / '.venv/bin/python', '-m', package, *arguments], timeout=timeout, cwd=work(root))


def calibrate(root):
    out = outputs(root)
    records = root / 'inputs/evaluation/calibration/records.jsonl'
    module(root, 'calibration_prepare', 'gemma_eval', ['prepare', '--kind', 'chat', '--input', records,
        '--model-assets', work(root) / '.cache/model_assets/gemma4-e2b', '--context-length', '16384',
        '--quantization', 'bf16', '--cache-dir', root / 'hf_cache/hub', '--output', out / 'calibration_plan'])
    module(root, 'calibration_template', 'gemma_eval', ['verify-chat', '--plan', out / 'calibration_plan/plan.json',
        '--output', out / 'calibration_template'])
    try:
        module(root, 'calibration_inference', 'gemma_eval.bounded', ['--plan', out / 'calibration_plan/plan.json',
            '--output', out / 'calibration_run', '--max-seconds', '1800', '--execute'], timeout=1860)
    except RuntimeError:
        # 完整96条中某配置失败仍可审核其余配置；assess_run负责严格验证全部原始结果。
        pass
    module(root, 'calibration_assess', 'pilot_eval.calibration', ['--records', records,
        '--plan', out / 'calibration_plan/plan.json', '--run', out / 'calibration_run',
        '--output', out / 'calibration_assessment.json'])
    if read(out / 'calibration_assessment.json').get('calibration_ready') is not True:
        raise ValueError('no eligible Base profile; do not seal or train')


def seal(root):
    out = outputs(root)
    module(root, 'calibration_seal', 'pilot_eval.seal', ['--prepared', root / 'inputs/evaluation',
        '--final-sources', root / 'inputs/sources.jsonl', '--plan', out / 'calibration_plan/plan.json',
        '--run', out / 'calibration_run', '--model-assets', work(root) / '.cache/model_assets/gemma4-e2b',
        '--output', out / 'sealed_confirmation'])


def resource_probe(root):
    points = []
    for kind, length in [('train', 8192), ('infer', 16384)]:
        name = f'probe_{kind}_{length}'
        try:
            job.command(root, name, [root / '.venv/bin/python', root / 'experiments/colab/paired_job.py',
                '--run-id', root.name.removeprefix('ariadne_paired_'), '--action', 'probe-child',
                '--probe-kind', kind, '--probe-length', str(length), '--execute'], timeout=900)
        except (RuntimeError, subprocess.TimeoutExpired):
            pass
        receipt = read(root / ('evidence/' + name + '.json'))
        result_path = root / ('evidence/' + name + '_result.json')
        result = read(result_path) if result_path.exists() else {}
        points.append({'kind': kind, 'length': length, 'process_status': receipt['status'],
                       'result_status': result.get('status', 'no_result'), 'result': result})
    save(root / 'evidence/resource_summary.json', {'points': points, 'quality_improvement_measured': False,
         'scope': 'Synthetic32target-token workload; actualSWIFT template/admitted training separately required.'})
    runner.resource_gate(root)


def native_gate(root, drive_run, licenses):
    args = [root / '.venv/bin/python', Path(__file__).resolve(), '--action', 'native-gate',
            '--run-id', root.name.removeprefix('ariadne_paired_'), '--drive-run', drive_run]
    for item in licenses:
        args += ['--allow-license', item]
    job.command(root, 'native_sft_gate', args, timeout=1800)


def import_calibration(root, drive_run, expected_sha):
    from phase2_archive import inspect_archive, restore_archive
    drive_run = Path(drive_run)
    terminal = read(drive_run / 'supervisor_exit.json')
    receipt = read(drive_run / 'latest_archive.json')
    if (terminal.get('status') != 'succeeded' or terminal.get('exit_code') != 0
            or terminal.get('drive_run') != str(drive_run)
            or terminal.get('persistence_status') != 'persisted' or terminal.get('unpublished_checkpoints') != []
            or receipt.get('sha256') != expected_sha
            or receipt.get('relative_path') != 'artifacts/' + expected_sha + '.zip'):
        raise ValueError('calibration does not have an exact completed persisted archive')
    archive = drive_run / receipt['relative_path']
    metadata = inspect_archive(archive, expected_sha)
    original = Path(metadata['original_root'])
    if original == root:
        raise ValueError('SFT and calibration must have distinct run identities')
    if original.exists():
        for name, spec in metadata['files'].items():
            if not (original / name).is_file() or file_hash(original / name) != spec['sha256']:
                raise ValueError('existing calibration root differs from exact archive; do not overwrite')
    else:
        restore_archive(archive, expected_sha)
    old = outputs(original)
    request = read(original / 'evidence/phase2_request.json')
    old_state = read(original / 'evidence/supervisor.json')
    required_stages = ['snapshot_inputs', 'setup', 'calibration', 'seal', 'resource']
    if request.get('mode') in {'l4_test', 'pilot'}:
        required_stages = ['snapshot_inputs', 'setup', 'calibration', 'seal', 'prepare', 'resource', 'native_gate']
    if (request.get('mode') not in {'calibration', 'l4_test', 'pilot'} or request.get('drive_run') != str(drive_run)
            or terminal.get('completed_stages') != required_stages
            or request.get('mode') == 'l4_test' and request.get('expected_gpu') != 'L4'
            or request.get('run_id') != original.name.removeprefix('ariadne_paired_')
            or request.get('expected_gpu') not in {'A100', 'L4'}
            or read(drive_run / 'OWNER.json') != {'run_id': request['run_id'],
                 'bundle_manifest_sha256': file_hash(original / 'bundle_manifest.json')}
            or any(old_state.get(k) != terminal.get(k) for k in ('status', 'exit_code', 'completed_stages', 'drive_run'))):
        raise ValueError('only original calibration runs may supply the fixed profile')
    if request['mode'] == 'pilot' and request.get('gpu_selection_sha256') != bound_gpu(
            original, 'pilot', request['expected_gpu'], check_hardware=False):
        raise ValueError('pilot calibration hardware identity changed')
    runner.resource_gate(original)
    outputs(root).mkdir(parents=True, exist_ok=True)
    # 改路径不改历史计划：按原路径恢复后重跑原审核/封存，模型不再推理。
    for name in ['sources.jsonl', 'evaluation/source.lock.json', 'evaluation/confirmation.preseal.json']:
        if file_hash(original / 'inputs' / name) != file_hash(root / 'inputs' / name):
            raise ValueError('SFT sources/partition differ from calibration')
    for role in ('calibration', 'development', 'demonstration', 'confirmation'):
        relative = f'inputs/evaluation/{role}/records.jsonl'
        if file_hash(original / relative) != file_hash(root / relative):
            raise ValueError('SFT partition contents differ from calibration')
    module(root, 'imported_calibration_assess', 'pilot_eval.calibration', [
        '--records', original / 'inputs/evaluation/calibration/records.jsonl',
        '--plan', old / 'calibration_plan/plan.json', '--run', old / 'calibration_run',
        '--output', outputs(root) / 'calibration_assessment.json'])
    module(root, 'imported_calibration_seal', 'pilot_eval.seal', ['--prepared', original / 'inputs/evaluation',
        '--final-sources', root / 'inputs/sources.jsonl', '--plan', old / 'calibration_plan/plan.json',
        '--run', old / 'calibration_run', '--model-assets', work(original) / '.cache/model_assets/gemma4-e2b',
        '--output', outputs(root) / 'sealed_confirmation'])
    previous, current = read(old / 'sealed_confirmation/confirmation.seal.json'), read(outputs(root) / 'sealed_confirmation/confirmation.seal.json')
    for key in ('records_sha256', 'calibration_receipt_sha256', 'selected_profile', 'final_sources'):
        if previous[key] != current[key]:
            raise ValueError('restored calibration revalidation changed the frozen protocol')
    save(outputs(root) / 'calibration_import.json', {'drive_run': str(drive_run), 'archive_sha256': expected_sha,
         'restored_original_root': str(original), 'historical_paths_rewritten': False})


def prepare(root, licenses):
    training_preflight(root)
    argv = [root / '.venv/bin/python', root / 'experiments/colab/paired_job.py', '--run-id',
        root.name.removeprefix('ariadne_paired_'), '--action', 'prepare-child']
    for item in licenses:
        argv += ['--allow-license', item]
    job.command(root, 'paired_prepare', argv, timeout=600)


def evaluate(root, arm, suite):
    folder = outputs(root) / 'evaluation' / suite / arm
    records = (root / 'inputs/regression/records.jsonl' if suite == 'regression'
               else outputs(root) / 'sealed_confirmation/confirmation/records.jsonl')
    args = ['prepare', '--kind', 'chat', '--input', records, '--model-assets',
            work(root) / '.cache/model_assets/gemma4-e2b', '--output', folder / 'plan',
            '--context-length', '16384', '--quantization', 'bf16', '--cache-dir', root / 'hf_cache/hub']
    if arm != 'base':
        if not read(root / f'evidence/{arm}_checkpoint_reload.json').get('checkpoint_reload_verified'):
            raise ValueError('adapter reload must succeed before evaluation')
        args += ['--adapter', job.checkpoint_for(root, arm)]
    name = 'eval_' + suite + '_' + arm
    module(root, name + '_prepare', 'gemma_eval', args)
    try:
        module(root, name, 'gemma_eval.bounded', ['--plan', folder / 'plan/plan.json', '--output', folder / 'run',
            '--max-seconds', '5400', '--execute'], timeout=5460)
    except RuntimeError:
        # supervisor只用stdlib；原生计划/失败分母审核必须使用已装项目的训练环境。
        job.command(root, name + '_outcome', [root / '.venv/bin/python', Path(__file__).resolve(),
            '--action', 'eval-outcome', '--run-id', root.name.removeprefix('ariadne_paired_'),
            '--suite', suite, '--arm', arm], timeout=120)


def evaluate_outcome(root, suite, arm):
    from evaluation_outcome import completed_evaluation
    from gemma_eval.core import load_plan
    folder = outputs(root) / 'evaluation' / suite / arm
    _, requests = load_plan(folder / 'plan/plan.json')
    outcome = completed_evaluation(folder / 'run', [r['id'] for r in requests])
    save(root / f'evidence/eval_{suite}_{arm}_outcome.json', outcome)


def score(root):
    scoring = read(root / 'phase2_transport.json')['scoring']
    for suite in ('regression', 'confirmation'):
        records = root / 'inputs/regression/records.jsonl' if suite == 'regression' else outputs(root) / 'sealed_confirmation/confirmation/records.jsonl'
        args = ['--records', records, '--output', outputs(root) / 'scores' / suite]
        for arm in ('base', 'short', 'long'):
            args += ['--predictions', arm + '=' + str(outputs(root) / 'evaluation' / suite / arm / 'run/predictions.jsonl')]
        for metric, flag in [('longbench', 'longbench'), ('ruler', 'ruler')]:
            args += ['--' + flag + '-metrics', root / scoring[metric]['path'],
                     '--' + flag + '-metrics-sha256', scoring[metric]['sha256']]
        module(root, 'score_' + suite, 'pilot_eval.scoring', args, timeout=300)


def stage_plan(root, mode, gpu, licenses, calibration_run=None, calibration_sha256=None, drive_run=None):
    result = [('snapshot_inputs', lambda: snapshot_inputs(root, drive_run)), ('setup', lambda: setup(root, gpu))]
    if mode == 'calibration':
        return result + [('calibration', lambda: calibrate(root)), ('seal', lambda: seal(root)),
                         ('resource', lambda: resource_probe(root))]
    if mode in {'l4_test', 'pilot'}:
        return result + [('calibration', lambda: calibrate(root)), ('seal', lambda: seal(root)),
                         ('prepare', lambda: prepare(root, licenses)), ('resource', lambda: resource_probe(root)),
                         ('native_gate', lambda: native_gate(root, drive_run, licenses))]
    result += [('import_calibration', lambda: import_calibration(root, calibration_run, calibration_sha256)),
               ('prepare', lambda: prepare(root, licenses)), ('resource', lambda: resource_probe(root))]
    if gpu == 'L4':
        result.append(('native_gate', lambda: native_gate(root, drive_run, licenses)))
    for arm in ('base', 'short', 'long'):
        if arm != 'base':
            result.append(('train_' + arm, lambda arm=arm: job.train(root, arm)))
        for suite in ('regression', 'confirmation'):
            result.append(('eval_' + suite + '_' + arm, lambda arm=arm, suite=suite: evaluate(root, arm, suite)))
    return result + [('score', lambda: score(root))]


def publish_archive(root, drive_run, archive):
    sha = file_hash(archive)
    target = drive_run / 'artifacts' / (sha + '.zip')
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        shutil.copyfile(archive, target)
    if target.stat().st_size != archive.stat().st_size or file_hash(target) != sha:
        raise ValueError('Drive archive readback mismatch')
    save(drive_run / 'latest_archive.json', {'sha256': sha, 'bytes': target.stat().st_size,
        'relative_path': 'artifacts/' + target.name, 'best_stored_separately': True,
        'flush_required_before_release': True})
    shutil.copyfile(root / 'evidence/supervisor.json', drive_run / 'supervisor.json')


def persist(root, drive_run):
    from best_checkpoint import require_mounted_drive
    from phase2_archive import archive_results
    require_mounted_drive(drive_run)
    archive = archive_results(root)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), '--action', 'publish-archive',
        '--run-id', root.name.removeprefix('ariadne_paired_'), '--drive-run', str(drive_run),
        '--archive', str(archive)], check=True, timeout=180, env=legacy.environment(root))
    return file_hash(archive)


def unconfirmed_workers(root):
    problems = []
    for path in outputs(root).rglob('run_manifest.json'):
        manifest = read(path)
        if manifest.get('schema_version') != 'gemma-bounded-run-v1':
            continue
        pid = manifest.get('worker_pid')
        if manifest.get('status') in {'starting', 'running'}:
            problems.append(str(path))
        elif pid:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                pass
            except PermissionError:
                problems.append(str(path))
            else:
                problems.append(str(path))
        if manifest.get('cleanup') and not manifest['cleanup'].get('cleanup_success'):
            problems.append(str(path))
    return sorted(set(problems))


def supervise(root, drive_run, mode, gpu, licenses, calibration_run=None, calibration_sha256=None):
    job.verify_bundle(root)
    # 可用显存变化属于setup阶段失败，必须进入有归档收尾的阶段循环。
    selection_sha = bound_gpu(root, mode, gpu, check_hardware=False)
    request = {'mode': mode, 'expected_gpu': gpu, 'run_id': root.name.removeprefix('ariadne_paired_'),
        'drive_run': str(drive_run), 'calibration_run': str(calibration_run) if calibration_run else None,
        'calibration_sha256': calibration_sha256, 'licenses': list(licenses)}
    if selection_sha is not None:
        request['gpu_selection_sha256'] = selection_sha
    if read(drive_run / 'OWNER.json') != {'run_id': request['run_id'], 'bundle_manifest_sha256': file_hash(root / 'bundle_manifest.json')}:
        raise ValueError('owned Drive run mismatch')
    expected_claim = {'run_id': request['run_id'], 'root': str(root), 'drive_run': str(drive_run),
                      'bundle_manifest_sha256': file_hash(root / 'bundle_manifest.json')}
    if not VM_CLAIM.is_file() or VM_CLAIM.is_symlink() or read(VM_CLAIM) != expected_claim:
        raise ValueError('VM claim owner differs; no work started')
    save(root / 'evidence/phase2_request.json', request)
    save(root / 'evidence/runtime_budget.json', {'started_unix': time.time(), 'maximum_wall_seconds': MAX_SECONDS})
    for key in ('GH_TOKEN', 'GITHUB_TOKEN'):
        os.environ.pop(key, None)
    os.environ['ARIADNE_DRIVE_RUN'] = str(drive_run)
    stages = stage_plan(root, mode, gpu, licenses, calibration_run, calibration_sha256, drive_run)
    state = {'status': 'running', 'stage': None, 'completed_stages': [], 'stage_names': [n for n, _ in stages],
        'total_stages': len(stages), 'started_unix': time.time(), 'pid': os.getpid(), 'exit_code': None,
        'quality_improvement_measured': False, 'drive_run': str(drive_run)}
    code = 0
    def interrupted(signum, frame):
        raise InterruptedError('owned run wall budget exhausted or interrupted')
    for sig in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    signal.alarm(MAX_SECONDS)
    try:
        for name, action in stages:
            state['stage'] = name
            save(root / 'evidence/supervisor.json', state)
            print('[phase2] ' + name, flush=True)
            action()
            state['completed_stages'].append(name)
            save(root / 'evidence/supervisor.json', state)
            persist(root, drive_run)
        state['status'] = 'succeeded'
    except BaseException as exc:
        code = 1
        state.update(status='interrupted' if isinstance(exc, (InterruptedError, KeyboardInterrupt, subprocess.TimeoutExpired)) else 'failed',
                     error_type=type(exc).__name__, error=str(exc))
    finally:
        signal.alarm(0)
        problems = runner.unpublished_checkpoints(root, drive_run)
        from native_sft_gate import unpublished
        problems += unpublished(root, drive_run)
        workers = unconfirmed_workers(root)
        state.update(exit_code=code, finished_unix=time.time(), unpublished_checkpoints=problems,
                     unconfirmed_workers=workers, persistence_status='pending')
        if workers:
            code = 1
            state.update(status='cleanup_unconfirmed', exit_code=1)
        if problems:
            code = 1
            state.update(status='persistence_failed', exit_code=1)
        save(root / 'evidence/supervisor.json', state)
        try:
            persist(root, drive_run)
            if not problems:
                state['persistence_status'] = 'persisted'
        except BaseException as exc:
            code = 1
            state.update(status='persistence_failed', exit_code=1, persistence_status='failed',
                         persistence_error=str(exc))
        save(root / 'evidence/supervisor.json', state)
        # 完成收据在最后归档读回后发布；观察器不能与归档竞争释放VM。
        try:
            save(drive_run / 'supervisor_exit.json', state)
            if read(drive_run / 'supervisor_exit.json') != state:
                raise ValueError('terminal Drive receipt differs')
        except BaseException:
            code = 1
            state.update(status='persistence_failed', persistence_status='failed', exit_code=1)
        save(root / 'evidence/supervisor_exit.json', state)
    return code


def status(root):
    result = runner.status(root)
    log = root / 'evidence/runner.log'
    result['recent_log'] = log.read_text(encoding='utf-8', errors='replace')[-6000:] if log.exists() else ''
    path = outputs(root) / 'calibration_assessment.json'
    if path.exists():
        result['calibration'] = read(path)
    gate = root / 'evidence/native_sft_gate.json'
    if gate.exists():
        try:
            result['native_sft_gate'] = read(gate)
        except (OSError, ValueError):
            result['native_sft_gate'] = {'status': 'write_in_progress'}
    if (root / 'evidence/supervisor_exit.json').exists():
        result['runner_liveness'] = {'status': 'terminal'}
    elif result.get('tmux_start', {}).get('status') == 'start_failed':
        result['runner_liveness'] = {'status': 'start_failed'}
    else:
        try:
            pane = runner.tmux(['list-panes', '-t', '=ariadne-phase2-' + root.name.removeprefix('ariadne_paired_') + ':train',
                                '-F', '#{pane_dead}'])
            live = pane.returncode == 0 and pane.stdout.strip() == '0'
            result['runner_liveness'] = {'status': 'running' if live else 'dead'}
        except (OSError, subprocess.TimeoutExpired):
            result['runner_liveness'] = {'status': 'unknown'}
    return result


def start(root, drive_run, mode, gpu, licenses, calibration_run=None, calibration_sha256=None, *, claim_path=None):
    job.verify_bundle(root)
    bound_gpu(root, mode, gpu)
    if mode in {'sft', 'pilot'}:
        training_preflight(root)
    evidence = root / 'evidence'; evidence.mkdir(exist_ok=True)
    name = 'ariadne-phase2-' + root.name.removeprefix('ariadne_paired_')
    if drive_run.exists() or (evidence / 'tmux_start.json').exists() or runner.tmux(['has-session', '-t', '=' + name]).returncode == 0:
        raise ValueError('run already claimed; reconnect observation instead of starting again')
    claim_runtime(root, drive_run, claim_path)
    save(evidence / 'tmux_start.json', {'status': 'starting', 'session': name, 'started_unix': time.time()})
    try:
        return _start_claimed(root, drive_run, mode, gpu, licenses, calibration_run, calibration_sha256, name)
    except BaseException as exc:
        save(evidence / 'tmux_start.json', {'status': 'start_failed', 'session': name,
             'error_type': type(exc).__name__, 'error': str(exc), 'note': 'VM claim retained; inspect, do not duplicate.'})
        raise


def _start_claimed(root, drive_run, mode, gpu, licenses, calibration_run, calibration_sha256, name):
    evidence = root / 'evidence'
    drive_run.mkdir(parents=True, exist_ok=False)
    save(drive_run / 'OWNER.json', {'run_id': root.name.removeprefix('ariadne_paired_'),
                                  'bundle_manifest_sha256': file_hash(root / 'bundle_manifest.json')})
    args = [sys.executable, Path(__file__).resolve(), '--action', 'supervise', '--mode', mode, '--expected-gpu', gpu,
        '--run-id', root.name.removeprefix('ariadne_paired_'), '--drive-run', drive_run]
    if calibration_run:
        args += ['--calibration-run', calibration_run, '--calibration-sha256', calibration_sha256]
    for item in licenses:
        args += ['--allow-license', item]
    pipeline = runner.shell_command(args) + ' 2>&1 | tee -a ' + shlex.quote(str(evidence / 'runner.log'))
    runner.tmux(['new-session', '-d', '-s', name, '-n', 'train', runner.shell_command(['bash', '-o', 'pipefail', '-c', pipeline])], check=True)
    runner.tmux(['set-option', '-t', name, 'remain-on-exit', 'on'], check=True)
    status_args = [sys.executable, Path(__file__).resolve(), '--action', 'status', '--run-id', root.name.removeprefix('ariadne_paired_')]
    runner.tmux(['new-window', '-d', '-t', name, '-n', 'status', runner.shell_command(['watch', '-n', '5', runner.shell_command(status_args)])], check=True)
    runner.tmux(['new-window', '-d', '-t', name, '-n', 'gpu', 'watch -n 2 nvidia-smi'], check=True)
    receipt = {'status': 'started', 'session': name, 'drive_run': str(drive_run), 'mode': mode,
               'attach': 'tmux attach-session -t ' + name, 'expected_gpu': gpu}
    save(evidence / 'tmux_start.json', receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--action', choices=['start', 'supervise', 'status', 'capture', 'snapshot-inputs', 'publish-archive', 'eval-outcome', 'native-gate'], required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--mode', choices=['calibration', 'sft', 'l4_test', 'pilot'], default='calibration')
    p.add_argument('--expected-gpu', choices=['A100', 'L4'], default='A100')
    p.add_argument('--drive-run', type=Path)
    p.add_argument('--calibration-run', type=Path)
    p.add_argument('--calibration-sha256')
    p.add_argument('--allow-license', action='append', default=[])
    p.add_argument('--suite', choices=['regression', 'confirmation'])
    p.add_argument('--arm', choices=['base', 'short', 'long'])
    p.add_argument('--archive', type=Path)
    a = p.parse_args(); root = job.run_root(a.run_id)
    if a.action in {'start', 'supervise'}:
        validate_request(a.mode, a.expected_gpu, a.calibration_run, a.calibration_sha256)
        if (sys.platform != 'linux' or not os.path.ismount('/content/drive') or not a.drive_run
                or a.drive_run.parent != DRIVE_PARENT or '..' in a.drive_run.parts):
            p.error('Linux, genuine Drive mount and direct owned run directory required')
        args = (root, a.drive_run, a.mode, a.expected_gpu, a.allow_license, a.calibration_run, a.calibration_sha256)
        if a.action == 'start':
            print(json.dumps(start(*args), ensure_ascii=False, indent=2))
        else:
            raise SystemExit(supervise(*args))
    elif a.action == 'status':
        print(json.dumps(status(root), ensure_ascii=False, indent=2))
    elif a.action == 'snapshot-inputs':
        snapshot_inputs_child(root, a.drive_run)
    elif a.action == 'publish-archive':
        if not a.archive or a.archive.parent != root or not a.archive.name.startswith('phase2_artifacts_'):
            p.error('publish only this run immutable archive')
        publish_archive(root, a.drive_run, a.archive)
    elif a.action == 'eval-outcome':
        if not a.suite or not a.arm:
            p.error('outcome requires exact suite and arm')
        evaluate_outcome(root, a.suite, a.arm)
    elif a.action == 'native-gate':
        from native_sft_gate import run_gate
        result = run_gate(root, a.drive_run, a.allow_license)
        if result.get('status') != 'passed':
            raise ValueError('native SWIFT training/dev/best/reload gate did not pass')
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(runner.tmux(['capture-pane', '-p', '-t', 'ariadne-phase2-' + a.run_id + ':train', '-S', '-100'], check=True).stdout)


if __name__ == '__main__':
    main()

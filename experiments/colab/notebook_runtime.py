"""Notebook只调用版本固定的准备、启动和观察API；不分配GPU或公开材料。"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone

import paired_job
import phase2_job
from notebook_lifecycle import monitor, release_runtime
from training_audit import file_hash, save

MODEL_REVISION = '433813a669639fd7eaa83155828e9000ed357d53'
FIELDS = {'code_repo', 'code_revision', 'dataset_repo', 'dataset_revision', 'material_manifest_sha256',
          'model_revision', 'mode', 'expected_gpu', 'source_dir', 'calibration_run', 'calibration_sha256', 'sha256'}
LICENSES = ['PSF-2.0', 'CC-BY-4.0', 'CC-BY-SA-4.0 AND MIT-0', 'BSD-3-Clause']


def drive_path(value):
    if value is None:
        return None
    pure = PurePosixPath(value)
    if (not isinstance(value, str) or pure.is_absolute() or not pure.parts or pure.parts[0] != 'MyDrive'
            or pure.as_posix() != value or '..' in pure.parts or '\\' in value or ':' in value
            or any(ord(c) < 32 for c in value)):
        raise ValueError('需要安全的MyDrive相对路径')
    return Path('/content/drive').joinpath(*pure.parts)


def validate_release(release, *, require_calibration=True):
    if not isinstance(release, dict) or set(release) - FIELDS:
        raise ValueError('release只接受版本配置，不接受令牌或额外字段')
    result = dict(release)
    if (not re.fullmatch(r'https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.git', result.get('code_repo', ''))
            or not re.fullmatch(r'[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+', result.get('dataset_repo', ''))
            or any(not re.fullmatch('[a-f0-9]{40}', result.get(key, '')) for key in ('code_revision', 'dataset_revision'))
            or not re.fullmatch('[a-f0-9]{64}', result.get('material_manifest_sha256', ''))
            or result.get('model_revision') != MODEL_REVISION):
        raise ValueError('需要固定Git/HF完整commit、材料SHA及本次Gemma模型revision')
    mode, gpu = result.get('mode'), result.get('expected_gpu')
    if mode not in {'calibration', 'l4_test', 'sft', 'pilot'}:
        raise ValueError('未知实验模式')
    if mode == 'pilot' and gpu == 'auto':
        if result.get('calibration_run') or result.get('calibration_sha256'):
            raise ValueError('试跑自行校准，不接收旧校准引用')
        return result
    if mode == 'sft' and require_calibration:
        phase2_job.validate_request(mode, gpu, drive_path(result.get('calibration_run')), result.get('calibration_sha256'))
    else:
        phase2_job.validate_request('calibration' if mode == 'sft' else mode, gpu, None, None)
        if mode != 'sft' and (result.get('calibration_run') or result.get('calibration_sha256')):
            raise ValueError('校准/试跑不接收旧校准引用')
    return result


def child_environment():
    # 下载授权只留在调用方内存；公开clone及训练子进程不继承账号令牌。
    return {key: value for key, value in os.environ.items()
            if key not in {'HF_TOKEN', 'HF_TOKEN_PATH', 'GH_TOKEN', 'GITHUB_TOKEN', 'HUGGING_FACE_HUB_TOKEN'}
            and not key.startswith('GIT_CONFIG_')}


def verify_source(release):
    source = Path(release.get('source_dir', ''))
    if not source.is_absolute() or source.is_symlink() or not source.is_dir():
        raise ValueError('需要固定commit的绝对源码目录')
    def git(*args):
        return subprocess.run(['git', '-C', str(source), *args], check=True, capture_output=True,
                              text=True, timeout=60, env=child_environment()).stdout.strip()
    if (git('rev-parse', 'HEAD') != release['code_revision']
            or git('remote', 'get-url', 'origin') != release['code_repo']
            or git('status', '--porcelain', '--untracked-files=all')):
        raise ValueError('Git commit、origin或工作树不匹配；不下载或启动实验')
    return source


def download_material(release, destination, *, hf_token=None):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download, constants
    from phase2_archive import _safe_name, _forbidden, _validate_spec, MAX_FILES, MAX_BYTES
    destination = Path(destination)
    if constants.HF_HUB_OFFLINE or os.environ.get('HF_HUB_OFFLINE', '').upper() in {'1', 'TRUE', 'YES', 'ON'}:
        raise ValueError('新准备必须在线验证HF来源；已有run可离线接回，不冒认缓存来源')
    if any(path.is_symlink() for path in (destination, *destination.parents)):
        raise ValueError('材料下载目录不能是符号链接')
    common = {'repo_id': release['dataset_repo'], 'repo_type': 'dataset', 'revision': release['dataset_revision'],
              'local_dir': str(destination), 'token': hf_token, 'max_workers': 4, 'etag_timeout': 20}
    info = HfApi(token=hf_token).repo_info(release['dataset_repo'], repo_type='dataset', revision=release['dataset_revision'])
    if info.sha != release['dataset_revision'] or info.id != release['dataset_repo']:
        raise ValueError('HF实际仓库或commit与发布锁不一致')
    # local_dir的SDK离线回退不提供来源证明；清单必须从固定commit重新获取。
    hf_hub_download(repo_id=release['dataset_repo'], repo_type='dataset', revision=release['dataset_revision'],
        filename='material_manifest.json', local_dir=str(destination), token=hf_token, force_download=True, etag_timeout=20)
    manifest_path = destination / 'material_manifest.json'
    if manifest_path.is_symlink() or file_hash(manifest_path) != release['material_manifest_sha256']:
        raise ValueError('HF材料清单SHA256不匹配；尚未下载payload')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    files = manifest.get('files', {})
    if (manifest.get('schema_version') != 'phase2-hf-material-v1' or not files
            or len(files) > MAX_FILES or sum(spec.get('bytes', MAX_BYTES + 1) for spec in files.values()) > MAX_BYTES):
        raise ValueError('HF材料清单格式或规模不合格')
    for name, spec in files.items():
        _safe_name(name); _forbidden(name); _validate_spec(spec)
    if not set(files) | {'material_manifest.json'} <= {item.rfilename for item in info.siblings}:
        raise ValueError('HF固定commit缺少清单声明的材料文件')
    snapshot_download(**common, allow_patterns=['material_manifest.json', *files])
    if file_hash(manifest_path) != release['material_manifest_sha256']:
        raise ValueError('HF材料清单在下载过程中改变')
    return destination


def _stored(session):
    return {key: str(value) if isinstance(value, Path) else value
            for key, value in session.items() if key != 'resumed'}


def _checked(session):
    root = Path(session['root'])
    saved = json.loads((root / 'evidence/notebook_session.json').read_text(encoding='utf-8'))
    if saved != _stored(session) or root.is_symlink() or root.name != 'ariadne_paired_' + session['run_id']:
        raise ValueError('Notebook session身份或配置改变')
    paired_job.verify_bundle(root)
    if file_hash(root / 'bundle_manifest.json') != session['release']['sha256']:
        raise ValueError('Notebook输入身份改变')
    return root


def prepare(release, *, resume_run_id=None, hf_token=None, content_root=None, gpu_selection=None):
    config = validate_release(release)
    source = verify_source(config)
    content = Path(content_root) if content_root is not None else Path('/content')
    if not os.path.ismount('/content/drive'):
        raise RuntimeError('请先由本人完成Drive挂载')
    if resume_run_id is not None and not re.fullmatch('[a-z0-9][a-z0-9_-]{0,63}', resume_run_id):
        raise ValueError('无效的接回run_id')
    claim = content / '.ariadne_phase2_owner.json'
    if claim.is_symlink():
        raise ValueError('VM ownership不能是符号链接')
    if resume_run_id is None and claim.exists():
        owner = json.loads(claim.read_text(encoding='utf-8'))
        raise RuntimeError('VM已被占用，请用RESUME_RUN_ID接回：' + str(owner.get('run_id')))
    run_id = resume_run_id or ('phase2_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
    root = content / ('ariadne_paired_' + run_id)
    drive_run = content / 'drive/MyDrive/Ariadne/experiments' / run_id
    if root.is_symlink() or drive_run.is_symlink():
        raise ValueError('run目录不能是符号链接')
    if resume_run_id:
        session = json.loads((root / 'evidence/notebook_session.json').read_text(encoding='utf-8'))
        original = {key: value for key, value in session['release'].items() if key != 'sha256'}
        if original != config:
            raise ValueError('接回配置与原Git/HF/模型版本不同')
        for name in ('root', 'drive_run', 'driver'):
            session[name] = Path(session[name])
        session['resumed'] = True
        _checked(session)
        if config['mode'] == 'pilot':
            _selected_gpu(session, require_free=False)
        expected = {'run_id': run_id, 'root': str(root), 'drive_run': str(drive_run),
                    'bundle_manifest_sha256': session['release']['sha256']}
        if (json.loads(claim.read_text()) != expected
                or json.loads((drive_run / 'OWNER.json').read_text()) != {
                    'run_id': run_id, 'bundle_manifest_sha256': session['release']['sha256']}):
            raise ValueError('接回VM ownership或Drive OWNER不匹配')
        print('已接回原run；没有再次启动训练：', run_id)
        return session
    if root.exists() or drive_run.exists():
        raise ValueError('run已存在；不覆盖旧实验')
    selection = None
    if config['mode'] == 'pilot':
        from hardware_profile import recommend_gpu, validate_selection, verify_selection
        selection = validate_selection(gpu_selection if gpu_selection is not None else recommend_gpu())
        if config['expected_gpu'] not in {'auto', selection['expected_gpu']}:
            raise ValueError('推荐GPU与明确选择不一致')
        verify_selection(selection)
    elif gpu_selection is not None:
        raise ValueError('硬件自动选择仅用于pilot')
    material = download_material(config, content / ('ariadne-material-' + config['dataset_revision']), hf_token=hf_token)
    from phase2_material import materialize
    provenance = {key: config[key] for key in ('code_repo', 'code_revision', 'dataset_repo', 'dataset_revision',
                                              'material_manifest_sha256', 'model_revision')}
    receipt = materialize(source, material, root, provenance=provenance, gpu_selection=selection)
    phase2_job.training_preflight(root)
    session = {'run_id': run_id, 'root': root, 'drive_run': drive_run,
               'driver': root / 'experiments/colab/phase2_job.py',
               'release': {**config, 'sha256': receipt['input_identity_sha256']}, 'resumed': False}
    save(root / 'evidence/notebook_session.json', _stored(session))
    print('run_id:', run_id, '\nroot:', root, '\nDrive:', drive_run)
    print('已核验原批准128train/32dev；准备完成尚未启动GPU训练。')
    return session


def _selected_gpu(session, *, require_free=True):
    release = session['release']
    if release['mode'] != 'pilot':
        return release['expected_gpu']
    from hardware_profile import validate_selection, verify_selection
    selection = validate_selection(json.loads((Path(session['root']) / 'evidence/gpu_selection.json').read_text(encoding='utf-8')))
    if release['expected_gpu'] not in {'auto', selection['expected_gpu']}:
        raise ValueError('已绑定硬件与Notebook配置不一致')
    verify_selection(selection, require_free=require_free)
    return selection['expected_gpu']


def start(session, *, calibration_run=None, calibration_sha256=None):
    root = _checked(session)
    release = dict(session['release'])
    if calibration_run is not None or calibration_sha256 is not None:
        if (calibration_run, calibration_sha256) != (release.get('calibration_run'), release.get('calibration_sha256')):
            raise ValueError('校准引用已绑定本次准备，不能在启动时替换')
    validate_release(release)
    if session.get('resumed'):
        _selected_gpu(session, require_free=False)
        return {'status': 'observing_existing_run', 'run_id': session['run_id']}
    gpu = _selected_gpu(session)
    if (root / 'evidence/tmux_start.json').exists():
        raise ValueError('已经尝试启动；请接回观察，不重复训练')
    env = child_environment()
    if not shutil.which('tmux'):
        subprocess.run(['apt-get', 'update', '-qq'], check=True, timeout=180, env=env)
        subprocess.run(['apt-get', 'install', '-y', '-qq', 'tmux'], check=True, timeout=180, env=env)
    argv = [sys.executable, str(session['driver']), '--action', 'start', '--mode', release['mode'],
            '--expected-gpu', gpu, '--run-id', session['run_id'], '--drive-run', str(session['drive_run'])]
    if release['mode'] == 'sft':
        argv += ['--calibration-run', str(drive_path(release['calibration_run'])),
                 '--calibration-sha256', release['calibration_sha256']]
    for license_name in LICENSES:
        argv += ['--allow-license', license_name]
    subprocess.run(argv, check=True, timeout=90, env=env)
    receipt = json.loads((root / 'evidence/tmux_start.json').read_text(encoding='utf-8'))
    if receipt.get('status') != 'started' or receipt.get('expected_gpu') != gpu:
        raise ValueError('缺少匹配的真实tmux启动收据')
    return receipt

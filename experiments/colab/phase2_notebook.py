"""生成固定 GitHub/HF 版本的简短 Colab 入口；执行逻辑在仓库模块中。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import re


MODEL_REVISION = '433813a669639fd7eaa83155828e9000ed357d53'
FIELDS = {'code_repo', 'code_revision', 'dataset_repo', 'dataset_revision',
          'material_manifest_sha256', 'model_revision'}

# 克隆前不能导入仓库模块；只保留最小引导，导入前核对固定 HEAD 和工作树。
BOOTSTRAP = '''import os, re, subprocess, sys
from pathlib import Path
RELEASE.update(calibration_run=CALIBRATION_RUN, calibration_sha256=CALIBRATION_SHA256)
if RELEASE['mode'] == 'sft' and (not CALIBRATION_RUN or not re.fullmatch('[a-f0-9]{64}', CALIBRATION_SHA256 or '')):
    raise ValueError('待校准封存：请先填写精确 CALIBRATION_RUN 和 CALIBRATION_SHA256，当前不下载或训练')
if RELEASE['mode'] != 'pilot' and (not isinstance(RELEASE['dataset_revision'], str) or not re.fullmatch('[a-f0-9]{40}', RELEASE['dataset_revision'])): raise ValueError('HF材料尚未发布：先补齐私有仓库权限并生成实际完整revision，不下载或训练')
if not re.fullmatch('[a-f0-9]{40}', RELEASE['code_revision']) or not re.fullmatch(r'https://github\\.com/[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9][A-Za-z0-9_.-]*\\.git', RELEASE['code_repo']):
    raise ValueError('代码必须是公开 GitHub 地址及完整固定 commit')
SOURCE = Path('/content') / ('ariadne_code_' + RELEASE['code_revision'])
git_env = {k: v for k, v in os.environ.items() if k not in ('GH_TOKEN', 'GITHUB_TOKEN', 'HF_TOKEN') and not k.startswith('GIT_CONFIG_')}
git_env.update(GIT_TERMINAL_PROMPT='0', GIT_CONFIG_GLOBAL='/dev/null', GIT_CONFIG_NOSYSTEM='1')
if SOURCE.is_symlink(): raise ValueError('代码目录不能是符号链接')
if not SOURCE.exists():
    subprocess.run(['git', 'clone', '--no-checkout', RELEASE['code_repo'], str(SOURCE)], check=True, timeout=180, env=git_env)
    subprocess.run(['git', '-C', str(SOURCE), 'checkout', '--detach', RELEASE['code_revision']], check=True, timeout=120, env=git_env)
head = subprocess.run(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], check=True, capture_output=True, text=True, timeout=15, env=git_env)
if head.stdout.strip() != RELEASE['code_revision']:
    raise ValueError('代码 HEAD 与固定版本不匹配')
subprocess.run(['git', '-C', str(SOURCE), 'diff', '--quiet', 'HEAD', '--'], check=True, timeout=15, env=git_env)
for name in ('notebook_runtime', 'notebook_lifecycle', 'phase2_material', 'hardware_profile', 'hub_auth'):
    module = sys.modules.get(name)
    if module is not None and Path(getattr(module, '__file__', '')).resolve() != (SOURCE / 'experiments/colab' / (name + '.py')).resolve():
        raise RuntimeError('kernel 已缓存其他代码版本，请重启 kernel 后再运行本入口')
RELEASE['source_dir'] = str(SOURCE)
sys.path.insert(0, str(SOURCE / 'experiments/colab'))
'''

MATERIAL_CHECK = '''if not isinstance(RELEASE['dataset_revision'], str) or not re.fullmatch('[a-f0-9]{40}', RELEASE['dataset_revision']): raise ValueError('HF材料尚未发布：请先取得真实私有材料 revision，当前只可预览硬件推荐，不下载或训练')
'''

HARDWARE = '''import json
from hardware_profile import recommend_gpu, validate_selection
GPU_SELECTION = None
if RESUME_RUN_ID:
    print('同 VM 接回沿用原硬件选择；只核对身份，不按训练中的剩余显存重新推荐。')
else:
    GPU_SELECTION = recommend_gpu()
    print(json.dumps(GPU_SELECTION, ensure_ascii=False, indent=2))
    validate_selection(GPU_SELECTION)
    if RELEASE['expected_gpu'] not in ('auto', GPU_SELECTION['expected_gpu']):
        raise ValueError('实际 GPU 与显式请求不同，未启动实验')
'''

DEPENDENCIES = MATERIAL_CHECK + '''# 这里只安装下载材料所需的 Hub 客户端；CUDA 训练栈由独立环境安装。
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub==2.4.0', 'httpx==0.28.1'], check=True, timeout=300, env=git_env)
'''

AUTH = '''from hub_auth import authenticate
HF_TOKEN = None
if RESUME_RUN_ID:
    print('接回只核验原输入，不重新下载材料或请求 HF 授权。')
else:
    HF_TOKEN = authenticate(RELEASE)
'''

PREPARE = '''from notebook_runtime import prepare, start
SESSION = prepare(RELEASE, resume_run_id=RESUME_RUN_ID, hf_token=HF_TOKEN)
HF_TOKEN = None
print('run_id:', SESSION['run_id'])
print('Drive:', SESSION['drive_run'])
'''

START = '''start_result = start(SESSION, calibration_run=CALIBRATION_RUN, calibration_sha256=CALIBRATION_SHA256)
'''

MONITOR = '''from notebook_lifecycle import monitor
monitor_result = monitor(SESSION)
'''

RELEASE = '''from notebook_lifecycle import release_runtime
release_result = release_runtime(SESSION, enabled=RELEASE_RUNTIME)
'''


def _sealed_run(value):
    if not isinstance(value, str):
        return False
    pure = PurePosixPath(value)
    return (pure.parent.as_posix() == 'MyDrive/Ariadne/experiments'
            and pure.as_posix() == value and bool(re.fullmatch('[a-z0-9][a-z0-9_-]{0,63}', pure.name)))


def _release(release, *, allow_pending_material=False):
    if (not isinstance(release, dict) or set(release) != FIELDS
            or any(not isinstance(value, str) for key,value in release.items() if not (key=='dataset_revision' and value is None and allow_pending_material))
            or not re.fullmatch(r'https://github\.com/[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9][A-Za-z0-9_.-]*\.git', release['code_repo'])
            or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*', release['dataset_repo'])
            or not re.fullmatch('[a-f0-9]{40}', release['code_revision'])
            or not (release['dataset_revision'] is None and allow_pending_material) and not re.fullmatch('[a-f0-9]{40}', release['dataset_revision'])
            or not re.fullmatch('[a-f0-9]{64}', release['material_manifest_sha256'])
            or release['model_revision'] != MODEL_REVISION):
        raise ValueError('入口需要固定 GitHub/HF commit、材料 SHA 和原固定模型；不能携带额外字段或密钥')
    return dict(release)


def build_hub_notebook(release, output, *, mode='l4_test', expected_gpu='L4',
                       calibration_run=None, calibration_sha256=None, allow_pending_calibration=False,allow_pending_material=False):
    release = _release(release,allow_pending_material=allow_pending_material)
    if (mode not in ('calibration', 'sft', 'l4_test', 'pilot') or expected_gpu not in ('A100', 'L4', 'auto')
            or expected_gpu == 'auto' and mode != 'pilot'
            or mode == 'l4_test' and expected_gpu != 'L4'):
        raise ValueError('自动显卡只用于 pilot；校准和 SFT 明确选择 A100/L4，l4_test 仅允许 L4')
    pending = mode == 'sft' and calibration_run is None and calibration_sha256 is None
    if mode == 'sft':
        if not (pending and allow_pending_calibration) and (not _sealed_run(calibration_run)
                or not re.fullmatch('[a-f0-9]{64}', calibration_sha256 or '')):
            raise ValueError('SFT 需要已封存校准的精确 Drive run 与 SHA256')
    elif calibration_run is not None or calibration_sha256 is not None:
        raise ValueError('校准和 l4_test 不消费旧校准引用')
    release.update(mode=mode, expected_gpu=expected_gpu)

    def cell(kind, source, tag):
        result = {'id': tag, 'cell_type': kind, 'metadata': {'tags': [tag]}, 'source': source.splitlines(keepends=True)}
        if kind == 'code':
            result.update(execution_count=None, outputs=[])
        return result

    workflow = {
        'calibration': 'Base 96 次校准 → 严格复核与确认集封存 → 合成 8K 训练 / 16K 推理资源验证。',
        'l4_test': ('Base 96 次校准 → 封存 → 128/32 数据准备 → 合成 8K/16K 资源验证 → '
                    '8 条真实 long train、完整 32 dev 的原生 MS-SWIFT 两步试跑与完整 best 重载。'
                    '此入口只验证工程流程；不产生正式两臂训练或能力提升结论。'),
        'pilot': ('识别本 VM 单张 A100/L4 并推荐固定 8K BF16 LoRA 配方 → Base 96 次校准 → '
                  '封存 → 128/32 数据准备 → 合成 8K/16K 资源验证 → 原生 MS-SWIFT 两步试跑、'
                  '完整 32 dev 和 best 重载。只执行工程试跑，不连续执行完整两臂 SFT 或公开能力测评。'
                  '低显存、未知设备、MIG 或实际资源门失败会停止；不自动缩短文本或切换 QLoRA。'),
        'sft': ('重新复核固定校准与人工准入 → 资源门（L4 包括原生两步门）→ '
                'Base / short / long 的旧 250 与新 150 独立测评。正式两臂各 32 更新，'
                'seed17、8K BF16 LoRA、batch1/累积8、每两步 dev 选择一份完整 best；两臂从固定 Base 重新加载。')
    }[mode]
    pending_note = '\n**待校准封存，当前不会下载或启动训练。** 请先填写实际成功 run 与归档 SHA。\n' if pending else ''
    if release['dataset_revision'] is None:
        pending_note += ('\n**待 HF 私有材料发布，目前可先预览真实 GPU 推荐。** 公开代码可固定版本获取；实际材料 revision 缺失时，在 Drive 授权、依赖安装及材料下载前停止。\n'
                         if mode == 'pilot' else '\n**待HF私有材料发布，仅供审阅入口结构。** 当前没有可下载的材料revision；版本检查会在下载和安装前停止。\n')
    intro = f'''# Gemma Phase 2 · {expected_gpu} · {mode}
{pending_note}
GitHub 保存代码，HF 私有材料保存原始数据和审核凭据，Colab 本地盘执行，Drive 保存结果。代码和数据均固定完整 commit；不携带 GitHub 身份。{'选择 GPU 运行时；入口只识别已经分配的显卡，不负责租卡或切换显卡。' if expected_gpu == 'auto' else '请明确选择 **' + expected_gpu + '**。'}使用材料所属账号挂载 Drive。

{workflow}

每 run 总预算 6 小时，tmux 不能防止 VM 回收。网页显示真实阶段、loss、dev、best 和日志；中断观察仅停止前台等待，后台任务仍可能运行。先逐格检查，再单独释放；失败保持原分母。
'''
    parameters = ('RELEASE = ' + repr(release) + '\nCALIBRATION_RUN = ' + repr(calibration_run)
                  + '\nCALIBRATION_SHA256 = ' + repr(calibration_sha256)
                  + '\nRESUME_RUN_ID = None\nRELEASE_RUNTIME = False\n')
    mount = '''from google.colab import drive
drive.mount('/content/drive')
'''
    cells = [cell('markdown', intro, 'intro'),
             cell('markdown', '## 1. 实验参数\n\n只修改运行参数；代码、数据和模型版本来自审核后的发布锁。同 VM 接回时填写原 `RESUME_RUN_ID`。\n', 'parameters-help'),
             cell('code', parameters, 'parameters'),
             cell('markdown', '## 2. 挂载 Google Drive\n\n本人完成 Google 授权。HF 材料授权在后面的独立步骤完成，可使用有效 Colab Secrets 或官方网页设备码授权；凭据不写入参数、日志或 Drive。\n', 'mount-help'),
             cell('code', mount, 'mount'),
             cell('markdown', '## 3. 获取固定版本代码\n\n公开仓库只读克隆；保留 `.git` 方便检查。导入前核对 HEAD 和工作树，不配置 GitHub 登录或身份。\n', 'code-help'),
             cell('code', BOOTSTRAP, 'bootstrap'), cell('code', DEPENDENCIES, 'dependencies'),
             cell('markdown', '## Hugging Face 网页授权\n\n优先核验 Colab Secrets 的 `HF_TOKEN`。没有可用凭据时，打开输出中的官方授权页并输入短码，完成后自动继续，无需粘贴 Token。授权权限以网页所列范围为准；CLI 凭据仅暂存在 VM 临时目录，认证结束即清理，不写 Git credential、Drive 或运行参数。随后再次核对固定私有仓库及 revision。\n', 'hf-auth-help'),
             cell('code', AUTH, 'hf-auth'),
             cell('markdown', '## 4. 准备并核验输入\n\n下载固定 HF revision，验证逐文件 SHA、来源、配对及人工批准，再在全新本地 run 路径生成计划。接回只验证原记录，不覆盖或改写历史路径。\n', 'prepare-help'),
             cell('code', PREPARE, 'prepare'),
             cell('markdown', '## 5. 启动或接回\n\n同 VM 接回不会再次启动。新 run 使用独占 claim 与有界 tmux runner，不能自动删除旧 claim。\n', 'start-help'),
             cell('code', START, 'start'),
             cell('markdown', '## 6. 观察真实进度\n\n观察格占用当前 kernel；先中断或结束该格，再执行另一格。终端可用打印的 tmux 命令观察。\n', 'monitor-help'),
             cell('code', MONITOR, 'monitor'),
             cell('markdown', '## 7. 检查产物并安全释放\n\n结果在打印的 Drive run。原始输入、日志、预测、报告和轻量归档与完整 best 分别核验。检查完成后将参数格 `RELEASE_RUNTIME=True`，重运行参数格后单独运行下格，及时释放计算时。未知状态、缺失 best、持久化失败不释放；卸载后的重试只接受本地已验证收据。`unassign_requested` 表示 SDK 请求返回，服务端会话消失才证明释放完成。跨 VM 完整 optimizer 恢复尚不能由接回功能保证。\n', 'release-help'),
             cell('code', RELEASE, 'release')]
    if mode == 'pilot':
        # 推荐放在授权和材料下载之前；待发布材料也能先看到真实硬件与停止原因。
        by_tag = {item['metadata']['tags'][0]: item for item in cells}
        by_tag['code-help']['source'] = ['## 2. 获取固定版本代码\n\n公开仓库只读克隆并核对固定 HEAD，不使用 GitHub 身份。\n']
        by_tag['hf-auth-help']['source'][0] = by_tag['hf-auth-help']['source'][0].replace('## Hugging Face', '## 4. Hugging Face')
        by_tag['mount-help']['source'] = ['## 5. 挂载 Google Drive\n\n由本人完成 Google 授权。HF 授权与 Drive 挂载分别进行，HF 凭据不复制到 Drive。\n']
        for tag, number in [('prepare-help', 6), ('start-help', 7), ('monitor-help', 8), ('release-help', 9)]:
            by_tag[tag]['source'][0] = re.sub(r'^## \d+\.', '## ' + str(number) + '.', by_tag[tag]['source'][0])
        by_tag['prepare']['source'] = PREPARE.replace('hf_token=HF_TOKEN)', 'hf_token=HF_TOKEN, gpu_selection=GPU_SELECTION)').splitlines(keepends=True)
        cells = [by_tag[tag] for tag in ('intro', 'parameters-help', 'parameters', 'code-help', 'bootstrap')]
        cells += [cell('markdown', '## 3. 识别显卡并推荐试跑配置\n\n显示真实 GPU、总/可用显存和固定配方。推荐只是起跑条件；训练环境还会重新核对 CUDA、BF16 与真实资源门。同 VM 接回沿用原选择，不重新启动。\n', 'hardware-help'),
                  cell('code', HARDWARE, 'hardware'), cell('code', MATERIAL_CHECK, 'material-check')]
        cells += [by_tag[tag] for tag in ('dependencies', 'hf-auth-help', 'hf-auth', 'mount-help', 'mount', 'prepare-help', 'prepare',
                                        'start-help', 'start', 'monitor-help', 'monitor', 'release-help', 'release')]
    notebook = {'nbformat': 4, 'nbformat_minor': 5,
                'metadata': {'accelerator': 'GPU', 'colab': {} if expected_gpu == 'auto' else {'gpuType': expected_gpu},
                             'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}}, 'cells': cells}
    for item in cells:
        if item['cell_type'] == 'code':
            compile(''.join(item['source']), '<phase2-hub-notebook>', 'exec')
    with Path(output).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(notebook, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    return Path(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--release', required=True, type=Path, help='固定 GitHub/HF 发布锁 JSON')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--mode', choices=['calibration', 'sft', 'l4_test', 'pilot'], default='l4_test')
    parser.add_argument('--expected-gpu', choices=['A100', 'L4', 'auto'], default='L4')
    parser.add_argument('--calibration-run')
    parser.add_argument('--calibration-sha256')
    parser.add_argument('--allow-pending-calibration', action='store_true')
    parser.add_argument('--allow-pending-material', action='store_true')
    args = parser.parse_args()
    release = json.loads(args.release.read_text(encoding='utf-8'))
    print(build_hub_notebook(release, args.output, mode=args.mode, expected_gpu=args.expected_gpu,
        calibration_run=args.calibration_run, calibration_sha256=args.calibration_sha256,
        allow_pending_calibration=args.allow_pending_calibration,allow_pending_material=args.allow_pending_material))


if __name__ == '__main__':
    main()

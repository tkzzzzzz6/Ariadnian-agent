"""小样本试跑：固定代码、一个配方、显式数据包和普通前台命令。"""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

from bundle import ASSET_NAMES

ROLES=('records','sources','reviews','source_reviews')
MEMBERS={*(f'inputs/{role}.jsonl' for role in ROLES),*(f'assets/{name}' for name in ASSET_NAMES)}


def pack_inputs(output, *, assets, records, sources, reviews, source_reviews, approval=None):
    paths={f'inputs/{name}.jsonl':Path(value) for name,value in
           zip(ROLES,(records,sources,reviews,source_reviews))}
    paths.update({f'assets/{name}':Path(assets)/name for name in ASSET_NAMES})
    if approval is not None:paths['inputs/approval.json']=Path(approval)
    payload={name:path.read_bytes() for name,path in paths.items()}
    manifest={'files':{name:{'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
                       for name,raw in payload.items()}}
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,raw in payload.items():archive.writestr(name,raw)
        archive.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False))
    data=Path(output).read_bytes()
    return {'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data),'files':len(payload)}


def extract_inputs(archive, expected_sha256, output):
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest()!=expected_sha256:
        raise ValueError('数据包SHA256不匹配')
    output=Path(output)
    if output.exists():raise FileExistsError('输入目录已存在，请使用新的run')
    with zipfile.ZipFile(archive) as source:
        files=json.loads(source.read('manifest.json'))['files']
        if (not MEMBERS<=set(files)<=MEMBERS|{'inputs/approval.json'}
                or set(source.namelist())!=set(files)|{'manifest.json'}):
            raise ValueError('数据包只允许明确的输入、审核和模型资产')
        for name,spec in files.items():
            raw=source.read(name)
            if {'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}!=spec:
                raise ValueError('数据文件校验失败: '+name)
        output.mkdir(parents=True)
        for name in files:
            target=output/name;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(source.read(name))
    return output


def build_notebook(output, *, code_revision, input_path, input_sha256,
                   code_repo='https://github.com/tkzzzzzz6/Ariadnian-agent.git', expected_gpu='T4'):
    if (not re.fullmatch('[a-f0-9]{40}',code_revision) or not re.fullmatch('[a-f0-9]{64}',input_sha256)
            or not input_path.startswith('MyDrive/') or '..' in PurePosixPath(input_path).parts):
        raise ValueError('需要固定代码commit、数据SHA与MyDrive相对路径')
    if expected_gpu not in {'T4','L4','A100'}:raise ValueError('试跑GPU请选择T4、L4或A100')
    cells=[]
    def cell(kind,source):
        item={'id':f'step-{len(cells)}','cell_type':kind,'metadata':{},'source':source.splitlines(keepends=True)}
        if kind=='code':compile(source,'<simple-sft-notebook>','exec');item.update(outputs=[],execution_count=None)
        cells.append(item)
    cell('markdown', f'# Gemma · {expected_gpu} 简单SFT试跑\n\n只测试已批准的10条虚构工程样本，8 train / 2 dev。1K是长度上限，实际输入约百token；两步训练不证明长文能力。配置统一在 `experiments/colab/configs/t4_smoke.json`。使用全新GPU runtime；换代码版本时重启kernel。无需先发布HF数据，原始数据从私人Drive读取。\n')
    cell('code',f'''from pathlib import Path
import json, os, re, subprocess, sys, uuid
CODE_REPO = {code_repo!r}
CODE_REVISION = {code_revision!r}
INPUT_ZIP = {input_path!r}
INPUT_SHA256 = {input_sha256!r}
EXPECTED_GPU = {expected_gpu!r}
RUN_ID = EXPECTED_GPU.lower() + '_smoke_' + uuid.uuid4().hex[:12]
''')
    cell('markdown',f'## 1. 连接GPU与Drive\n\n选择{expected_gpu}，先核对实际显卡，匹配后由本人完成Drive授权。\n')
    cell('code', r'''gpu_names = subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip().splitlines()
print('实际GPU:', gpu_names)
if len(gpu_names)!=1 or not re.search(r'\b'+EXPECTED_GPU+r'\b',gpu_names[0]):
    raise RuntimeError(f'需要1张{EXPECTED_GPU}，实际为{gpu_names}')
from google.colab import drive
drive.mount('/content/drive')
''')
    cell('markdown','## 2. 获取固定代码和数据\n\n公开克隆保留.git，不配置GitHub登录。完整验证数据包后，仍走原人审、许可和模板准入。\n')
    cell('code', '''CODE = Path('/content') / ('ariadne_code_' + CODE_REVISION)
git_env = {k:v for k,v in os.environ.items() if k not in {'GH_TOKEN','GITHUB_TOKEN'} and not k.startswith('GIT_CONFIG_')}
git_env.update(GIT_TERMINAL_PROMPT='0', GIT_CONFIG_GLOBAL='/dev/null', GIT_CONFIG_NOSYSTEM='1')
if not CODE.exists():
    subprocess.run(['git','clone','--no-checkout',CODE_REPO,str(CODE)],check=True,env=git_env)
    subprocess.run(['git','-C',str(CODE),'checkout','--detach',CODE_REVISION],check=True,env=git_env)
assert subprocess.check_output(['git','-C',str(CODE),'rev-parse','HEAD'],text=True,env=git_env).strip()==CODE_REVISION
subprocess.run(['git','-C',str(CODE),'diff','--quiet','HEAD','--'],check=True,env=git_env)
sys.path.insert(0,str(CODE/'experiments/colab'))
from simple_notebook import extract_inputs
INPUTS = extract_inputs(Path('/content/drive')/INPUT_ZIP, INPUT_SHA256, Path('/content')/('inputs_'+RUN_ID))
CONFIG = CODE/'experiments/colab/configs/t4_smoke.json'
display(json.loads(CONFIG.read_text()))
''')
    cell('markdown','## 3. 独立训练环境\n\nCUDA训练依赖只安装到独立venv，保留安装输出。首次安装和10GB基座下载需要时间。\n')
    cell('code', '''subprocess.run([sys.executable,'-m','pip','install','-q','uv'],check=True)
ENV = Path('/content/ariadne_smoke_env')
if not ENV.exists():
    subprocess.run(['uv','venv','--python','3.12','--seed',str(ENV)],check=True)
PY = str(ENV/'bin/python')
subprocess.run([PY,'-m','pip','install','-r',str(CODE/'experiments/ms_swift/requirements-train-qlora.txt'),'--extra-index-url','https://download.pytorch.org/whl/cu128','-e',str(CODE/'experiments/common'),'-e',str(CODE/'experiments/ms_swift')],check=True)
subprocess.run([PY,'-m','pip','check'],check=True)
''')
    cell('markdown','## 4. 两步训练与best验证\n\n正常向前执行；错误保留原始traceback，不自动改配置。训练日志及资源采样会保存。先等待此格完成，再运行下一格；可从打印的本地profile目录查看原始日志。\n')
    cell('code', '''LOCAL = Path('/content')/RUN_ID
RESULTS = Path('/content/drive/MyDrive/Ariadne/experiments')/RUN_ID
print('本地日志:', LOCAL/'profile', '\\nDrive结果:', RESULTS, flush=True)
subprocess.run([PY,str(CODE/'experiments/colab/simple_sft.py'),'run','--inputs',str(INPUTS),'--output',str(LOCAL),'--drive-output',str(RESULTS),'--config',str(CONFIG)],check=True,env=git_env)
''')
    cell('markdown','## 5. 查看结果\n\n确认实际更新、best步数、loss/梯度、完整best和重载。异常时从Drive结果检查原始日志。结束后由本人断开并删除本次runtime，及时释放计算时；不要停止其他会话。\n')
    cell('code', '''summary = json.loads((RESULTS/'summary.json').read_text())
display(summary)
import matplotlib.pyplot as plt
for metric in ('loss','eval_loss'):
    rows = [row for row in summary['log_history'] if metric in row]
    plt.plot([r.get('step',r.get('global_step')) for r in rows],[r[metric] for r in rows],marker='o',label=metric)
plt.xlabel('Optimizer step'); plt.ylabel('Loss'); plt.legend()
plt.savefig(RESULTS/'loss.png',dpi=150,bbox_inches='tight')
plt.show()
''')
    cell('markdown','## 6. 完成Drive写入\n\n核对结果后运行此格，最长等待60秒完成Drive写入。成功后再从Colab菜单断开并删除本次runtime；失败会直接显示原始错误，请先保留runtime并下载best和结果。\n')
    cell('code', '''drive.flush_and_unmount(timeout_ms=60_000)
print('Drive写入完成，可断开并删除本次runtime。')
''')
    notebook={'nbformat':4,'nbformat_minor':5,'metadata':{'accelerator':'GPU','colab':{'gpuType':expected_gpu},
        'kernelspec':{'name':'python3','display_name':'Python 3'}},'cells':cells}
    with Path(output).open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(notebook,stream,ensure_ascii=False,indent=2);stream.write('\n')
    return Path(output)

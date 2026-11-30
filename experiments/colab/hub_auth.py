"""显式验证私有材料凭据；官方网页登录只在独立、短命的 HF 缓存中运行。"""
import math
import os
from pathlib import Path
from queue import Empty, Queue
import re
import signal
import stat
import subprocess
import sys
import tempfile
from threading import Thread
import time


class _Unavailable(RuntimeError):
    """仅认证或访问权限失败允许尝试新的网页授权。"""


def _duration(timeout):
    timeout = float(timeout)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("HF 授权等待时间必须为有限正数")
    return timeout


def _secret_token(*, timeout=10):
    result = Queue()
    def lookup():
        try:
            from google.colab import userdata
            result.put(userdata.get("HF_TOKEN"))
        except Exception:
            result.put(None)
    Thread(target=lookup, daemon=True).start()
    try:
        return result.get(timeout=timeout)
    except Empty:
        return None


def _token(value):
    if not isinstance(value, str) or not re.fullmatch(r"hf_[A-Za-z0-9_]+", value.strip()):
        raise _Unavailable("没有可用的 HF 凭据")
    return value.strip()


def _verify(release, token):
    from huggingface_hub import HfApi
    from huggingface_hub.utils import get_session, hf_raise_for_status
    try:
        api = HfApi(endpoint="https://huggingface.co", token=token)
        # SDK whoami的401诊断会再次同步读取Colab vault，绕过已有的等待上限。
        response = get_session().get('https://huggingface.co/api/whoami-v2',
            headers={'Authorization': 'Bearer ' + token}, timeout=15)
        hf_raise_for_status(response)
        identity = response.json()
        info = api.repo_info(repo_id=release["dataset_repo"], repo_type="dataset",
                             revision=release["dataset_revision"])
    except Exception as error:
        if getattr(getattr(error, "response", None), "status_code", None) in (401, 403, 404):
            raise _Unavailable("HF 凭据无法读取指定私有材料") from None
        raise RuntimeError("HF 账号或私有材料核验失败；请检查网络后重试") from None
    if (getattr(info, "id", None) != release["dataset_repo"]
            or getattr(info, "sha", None) != release["dataset_revision"]
            or getattr(info, "private", None) is not True):
        raise ValueError("HF 仓库必须为指定的私有仓库和完整版本")
    account = identity.get("name")
    if not isinstance(account, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", account):
        raise RuntimeError("HF 账号核验未返回有效身份")
    return account


def _stop(process):
    try:
        # 只终止本次启动的登录进程（POSIX 下包括其独立进程组）。
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        elif process.poll() is None:
            process.kill()
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        raise RuntimeError("HF 登录进程未能及时停止") from None


def _cached_token(home):
    path = Path(home) / "token"
    metadata = path.lstat()
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > 8192:
        raise RuntimeError("HF 登录未生成有效的临时凭据文件")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise RuntimeError("HF 临时凭据文件无效")
        content = source.read(8193)
    if len(content) > 8192:
        raise RuntimeError("HF 临时凭据文件超出大小上限")
    return _token(content.decode("utf-8"))


def _device_token(*, timeout=600, notify=print):
    timeout = _duration(timeout)
    import huggingface_hub
    if huggingface_hub.__version__ != "2.4.0":
        raise RuntimeError("网页授权需要 huggingface_hub==2.4.0")
    # 不使用可能被改到 Drive 或源码目录的 TMPDIR。
    temporary_root = Path("/tmp") if os.name == "posix" else Path(os.environ["LOCALAPPDATA"]) / "Temp"
    if temporary_root.resolve().is_relative_to(Path.cwd().resolve()):
        raise RuntimeError("HF 临时缓存必须位于源码与 Drive 之外")
    try:
        with tempfile.TemporaryDirectory(prefix="ariadne-hf-auth-", dir=temporary_root) as home:
            environment = {key: value for key, value in os.environ.items()
                           if key not in {"HF_TOKEN", "HF_TOKEN_PATH", "HUGGING_FACE_HUB_TOKEN", "HF_STORED_TOKENS_PATH",
                                          "HUGGINGFACE_CO_STAGING", "HF_DEVICE_CODE_OAUTH_CLIENT_ID"}
                           and not key.startswith("GIT_CONFIG_")}
            environment.update(HF_HOME=home, HF_HUB_DISABLE_IMPLICIT_TOKEN="1", NO_COLOR="1",
                               HF_HUB_DOWNLOAD_TIMEOUT="10", HF_HUB_ETAG_TIMEOUT="10",
                               HF_ENDPOINT="https://huggingface.co", PYTHONUNBUFFERED="1")
            command = [sys.executable, "-m", "huggingface_hub.cli.hf", "auth", "login",
                       "--force", "--format", "agent", "--no-add-to-git-credential"]
            process = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace",
                                       start_new_session=os.name == "posix")
            output = Queue()
            def read_output():
                try:
                    for line in process.stdout:
                        output.put(line)
                finally:
                    output.put(None)
            reader = Thread(target=read_output, daemon=True)
            reader.start()
            deadline = time.monotonic() + timeout
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("HF 网页授权超时，请重试")
                    try:
                        line = output.get(timeout=remaining)
                    except Empty:
                        raise TimeoutError("HF 网页授权超时，请重试") from None
                    if line is None:
                        break
                    # CLI 的错误与缓存内容都不转发；仅展示官方设备码指引。
                    if re.search(r"hf_[A-Za-z0-9_]", line):
                        continue
                    instruction = re.fullmatch(
                        r"Ask the user to open (https://(?:hf\.co|huggingface\.co)/oauth/device"
                        r"(?:\?user_code=[A-Z0-9-]+)?) in a browser and enter the code ([A-Z0-9]{4}-[A-Z0-9]{4})\."
                        r"(?: The code expires in [0-9]+ seconds\. Waiting for authorization\.\.\.)?\s*", line)
                    if instruction:
                        notify(f"打开 {instruction[1]}，输入设备码 {instruction[2]}。等待网页授权完成。")
                if process.wait(timeout=max(0.001, deadline - time.monotonic())) != 0:
                    raise RuntimeError("HF 网页授权被拒绝或登录失败，请重试")
                token = _cached_token(home)
            finally:
                _stop(process)
                reader.join(timeout=1)
                process.stdout.close()
        return token
    except (TimeoutError, KeyboardInterrupt):
        raise
    except Exception:
        raise RuntimeError("HF 网页授权失败；临时登录缓存已清理，请重试") from None


def authenticate(release, *, hf_token=None, timeout=600, notify=print):
    """仅返回已核验账号、私有仓库和完整 revision 的本次内存凭据。"""
    timeout = _duration(timeout)
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", str(release.get("dataset_repo", "")))
            or not re.fullmatch(r"[0-9a-f]{40}", str(release.get("dataset_revision", "")))):
        raise ValueError("HF 材料必须指定仓库及完整的 40 位版本")
    candidate = hf_token if hf_token is not None else _secret_token(timeout=min(10, timeout))
    try:
        token = _token(candidate)
        account = _verify(release, token)
    except _Unavailable:
        notify("Colab Secret 缺失或无权读取指定材料，正在启动 HF 官方网页授权。")
        token = _token(_device_token(timeout=timeout, notify=notify))
        account = _verify(release, token)
    notify(f"已验证 HF 账号 {account}，私有材料 {release['dataset_repo']}。")
    return token

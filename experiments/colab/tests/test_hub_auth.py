"""认证边界测试使用离线 SDK 替身和真实 Python 子进程，不读取实际凭据。"""
from contextlib import contextmanager
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
REAL_POPEN = subprocess.Popen
RELEASE = {"dataset_repo": "example/private-material", "dataset_revision": "b" * 40}
CHILD = r'''
import json, os, pathlib, sys, time
config = json.loads(sys.argv[1])
home = pathlib.Path(os.environ["HF_HOME"])
pathlib.Path(config["receipt"]).write_text(json.dumps({"home": str(home), "pid": os.getpid()}))
print(config["instruction"] or "Ask the user to open https://huggingface.co/oauth/device?user_code=ABCD-EFGH in a browser and enter the code ABCD-EFGH.", flush=True)
print("accidental hf_DO_NOT_EXPOSE_THIS_TOKEN", flush=True)
print("raw private error hf_DO_NOT_EXPOSE_THIS_TOKEN", file=sys.stderr, flush=True)
(home / "stored_tokens").write_text("dummy refresh credential")
if config["mode"] == "sleep":
    time.sleep(60)
if config["mode"] == "denied":
    raise SystemExit(1)
if config["mode"] == "large":
    (home / "token").write_text("hf_" + "x" * 8192)
elif config["mode"] == "symlink":
    (home / "token").symlink_to(home / "stored_tokens")
else:
    (home / "token").write_text("hf_fixtureDeviceToken")
'''


@pytest.fixture
def auth():
    try:
        module = importlib.import_module("hub_auth")
    except ModuleNotFoundError:
        def missing(*args, **kwargs):
            pytest.fail("尚未实现独立的 HF 认证模块")
        return SimpleNamespace(authenticate=missing, _device_token=missing, _secret_token=missing, subprocess=subprocess)
    assert callable(getattr(module, "authenticate", None)), "尚未实现 authenticate"
    return module


class HubFailure(Exception):
    def __init__(self, status):
        self.response = SimpleNamespace(status_code=status)
        super().__init__("private server error hf_DO_NOT_EXPOSE_THIS_TOKEN")


@contextmanager
def hub_api(*, invalid=None, info=None):
    calls = []
    def create(*, token, **kwargs):
        calls.append(("token", token))
        def repo_info(**options):
            assert options["repo_id"] == "example/private-material"
            assert options["repo_type"] == "dataset"
            assert options["revision"] == "b" * 40
            calls.append(("repository", token))
            return info or SimpleNamespace(id=RELEASE["dataset_repo"], sha="b" * 40, private=True)
        return SimpleNamespace(repo_info=repo_info)
    def identity(url,*,headers,timeout):
        assert url=='https://huggingface.co/api/whoami-v2' and 0<timeout<=15
        token=headers['Authorization'].removeprefix('Bearer ')
        if invalid and token!='hf_fixtureDeviceToken':raise HubFailure(invalid)
        return SimpleNamespace(json=lambda:{'name':'test-account','orgs':[],'auth':{'type':'access_token'}})
    with patch("huggingface_hub.HfApi", side_effect=create), \
            patch('huggingface_hub.utils.get_session',return_value=SimpleNamespace(get=identity)), \
            patch('huggingface_hub.utils.hf_raise_for_status'):
        yield calls


@contextmanager
def device_child(auth, tmp_path, mode="success", instruction=None):
    receipt = tmp_path / "child.json"
    started = []
    def spawn(argv, **kwargs):
        process = REAL_POPEN([sys.executable, "-c", CHILD, json.dumps({"receipt": str(receipt), "mode": mode, "instruction": instruction})], **kwargs)
        started.append((process, argv, kwargs))
        return process
    with patch.object(auth.subprocess, "Popen", side_effect=spawn):
        yield receipt, started


def assert_cleaned(receipt, started):
    assert started and started[0][0].poll() is not None
    assert not Path(json.loads(receipt.read_text())["home"]).exists()


def test_valid_explicit_secret_never_uses_oauth_or_implicit_environment(auth, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_staleEnvironment")
    messages = []
    with hub_api() as calls, patch.object(auth, "_device_token", side_effect=AssertionError("OAuth must not run")):
        assert auth.authenticate(RELEASE, hf_token="hf_explicitSecret", notify=messages.append) == "hf_explicitSecret"
    assert calls == [("token", "hf_explicitSecret"), ("repository", "hf_explicitSecret")]
    assert "test-account" in " ".join(messages)
    assert "example/private-material" in " ".join(messages)
    assert "hf_explicitSecret" not in " ".join(messages)


def test_colab_secrets_are_queried_before_device_login(auth):
    names = []
    userdata = SimpleNamespace(get=lambda name: names.append(name) or "hf_colabSecret")
    with patch.dict(sys.modules, {"google.colab": SimpleNamespace(userdata=userdata)}), hub_api(), \
            patch.object(auth, "_device_token", side_effect=AssertionError("OAuth must not run")):
        assert auth.authenticate(RELEASE, notify=lambda _: None) == "hf_colabSecret"
    assert names == ["HF_TOKEN"]


@pytest.mark.parametrize("status", [None, 401, 403, 404])
def test_missing_or_unusable_secret_falls_back_and_reverifies_oauth(auth, status):
    messages = []
    with hub_api(invalid=status) as calls, patch.object(auth, "_secret_token", return_value=None), \
            patch.object(auth, "_device_token", return_value="hf_fixtureDeviceToken"):
        token = auth.authenticate(RELEASE, hf_token=None if status is None else "hf_unusableSecret", notify=messages.append)
    assert token == "hf_fixtureDeviceToken"
    assert calls[-2:] == [("token", "hf_fixtureDeviceToken"), ("repository", "hf_fixtureDeviceToken")]
    assert "hf_" not in " ".join(messages)


@pytest.mark.parametrize("changes", [{"id": "example/other"}, {"sha": "c" * 40}, {"private": False}, {"private": None}])
def test_wrong_repository_revision_or_privacy_is_a_hard_failure(auth, changes):
    info = SimpleNamespace(id=RELEASE["dataset_repo"], sha="b" * 40, private=True)
    info.__dict__.update(changes)
    with hub_api(info=info), patch.object(auth, "_device_token", side_effect=AssertionError("must not bypass verification")):
        with pytest.raises((ValueError, RuntimeError), match="私有|版本|仓库"):
            auth.authenticate(RELEASE, hf_token="hf_explicitSecret", notify=lambda _: None)


def test_mutable_revision_is_rejected_before_credentials_or_network(auth):
    with patch.object(auth, "_secret_token", side_effect=AssertionError("too early")), \
            patch("huggingface_hub.HfApi", side_effect=AssertionError("too early")):
        with pytest.raises(ValueError):
            auth.authenticate({**RELEASE, "dataset_revision": "main"})

def test_sdk_401_never_requeries_colab_vault_while_validating_an_explicit_token(auth):
    import httpx2
    client=SimpleNamespace(get=lambda *a,**kw:httpx2.Response(401,
        request=httpx2.Request('GET','https://huggingface.co/api/whoami-v2'),json={'error':'Invalid token'}))
    with patch('huggingface_hub.hf_api.get_session',return_value=client), \
            patch('huggingface_hub.utils.get_session',return_value=client), \
            patch('huggingface_hub.hf_api._get_token_from_google_colab',side_effect=AssertionError('Unexpected Colab vault requery')) as lookup:
        with pytest.raises(auth._Unavailable):auth._verify(RELEASE,'hf_unitInvalid')
    lookup.assert_not_called()

def test_real_sdk_staging_and_custom_oauth_app_cannot_escape_temporary_home(auth,tmp_path,monkeypatch):
    monkeypatch.setenv('HUGGINGFACE_CO_STAGING','1')
    monkeypatch.setenv('HF_DEVICE_CODE_OAUTH_CLIENT_ID','unexpected_app')
    child='''import os,pathlib
from huggingface_hub import constants
home=pathlib.Path(os.environ['HF_HOME'])
assert constants.ENDPOINT=='https://huggingface.co'
assert pathlib.Path(constants.HF_TOKEN_PATH)==home/'token'
assert pathlib.Path(constants.HF_STORED_TOKENS_PATH)==home/'stored_tokens'
assert constants.DEVICE_CODE_OAUTH_CLIENT_ID!='unexpected_app'
(home/'token').write_text('hf_fixtureDeviceToken')
'''
    processes=[]
    def spawn(argv,**kwargs):
        process=REAL_POPEN([sys.executable,'-c',child],**kwargs);processes.append((process,kwargs));return process
    with patch.object(auth.subprocess,'Popen',side_effect=spawn):
        assert auth._device_token(timeout=5,notify=lambda _:None)=='hf_fixtureDeviceToken'
    assert processes[0][0].poll()==0
    assert not Path(processes[0][1]['env']['HF_HOME']).exists()


def test_non_authentication_api_errors_are_coarse_and_do_not_launch_oauth(auth):
    with hub_api(invalid=500), patch.object(auth, "_device_token", side_effect=AssertionError("not an auth failure")):
        with pytest.raises(RuntimeError) as caught:
            auth.authenticate(RELEASE, hf_token="hf_explicitSecret", notify=lambda _: None)
    assert "hf_" not in str(caught.value)


def test_fresh_oauth_token_cannot_skip_private_revision_verification(auth):
    info = SimpleNamespace(id=RELEASE["dataset_repo"], sha="b" * 40, private=False)
    with hub_api(info=info), patch.object(auth, "_secret_token", return_value=None), \
            patch.object(auth, "_device_token", return_value="hf_fixtureDeviceToken"):
        with pytest.raises((ValueError, RuntimeError)):
            auth.authenticate(RELEASE, notify=lambda _: None)


def test_device_process_returns_token_only_after_private_cache_is_removed(auth, tmp_path, monkeypatch):
    for name in ("HF_TOKEN", "HF_TOKEN_PATH", "HUGGING_FACE_HUB_TOKEN", "HF_STORED_TOKENS_PATH", "GIT_CONFIG_COUNT", "GIT_CONFIG_KEY_0"):
        monkeypatch.setenv(name, "hf_staleEnvironment")
    messages = []
    with device_child(auth, tmp_path) as (receipt, started):
        assert auth._device_token(timeout=5, notify=messages.append) == "hf_fixtureDeviceToken"
    assert_cleaned(receipt, started)
    _, argv, options = started[0]
    assert argv == [sys.executable, "-m", "huggingface_hub.cli.hf", "auth", "login", "--force", "--format", "agent", "--no-add-to-git-credential"]
    env = options["env"]
    assert not any(name in env for name in ("HF_TOKEN", "HF_TOKEN_PATH", "HUGGING_FACE_HUB_TOKEN", "HF_STORED_TOKENS_PATH"))
    assert not any(name.startswith("GIT_CONFIG_") for name in env)
    assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert int(env["HF_HUB_DOWNLOAD_TIMEOUT"]) > 0
    assert options["stdin"] == subprocess.DEVNULL
    assert not Path(env["HF_HOME"]).is_relative_to(Path.cwd())
    assert "https://huggingface.co/" in " ".join(messages)
    assert "ABCD-EFGH" in " ".join(messages)
    assert "hf_" not in " ".join(messages)
    assert "raw private error" not in " ".join(messages)


def test_observed_official_short_domain_device_instruction_is_displayed(auth, tmp_path):
    instruction = ("Ask the user to open https://hf.co/oauth/device in a browser and enter the code ZJFD-W6FL. "
                   "The code expires in 300 seconds. Waiting for authorization...")
    messages = []
    with device_child(auth, tmp_path, instruction=instruction):
        assert auth._device_token(timeout=5, notify=messages.append) == "hf_fixtureDeviceToken"
    assert "https://hf.co/oauth/device" in " ".join(messages)
    assert "ZJFD-W6FL" in " ".join(messages)


@pytest.mark.parametrize("instruction", [
    "Ask the user to open https://hf.co.evil.example/oauth/device in a browser and enter the code ABCD-EFGH.",
    "Ask the user to open https://huggingface.co.evil.example/oauth/device in a browser and enter the code ABCD-EFGH.",
    "Ask the user to open https://huggingface.co/other/path in a browser and enter the code ABCD-EFGH.",
    "Ask the user to open https://huggingface.co/oauth/device in a browser and enter the code ABCD-EFGH. private error details",
])
def test_arbitrary_cli_lines_and_lookalike_urls_are_not_forwarded(auth, tmp_path, instruction):
    messages = []
    with device_child(auth, tmp_path, instruction=instruction):
        assert auth._device_token(timeout=5, notify=messages.append) == "hf_fixtureDeviceToken"
    assert messages == []


@pytest.mark.parametrize("mode", ["sleep", "denied", "large"])
def test_failed_device_child_has_bounded_wait_and_removes_all_cache(auth, tmp_path, mode):
    started_at = time.monotonic()
    with device_child(auth, tmp_path, mode) as (receipt, started):
        with pytest.raises((TimeoutError, RuntimeError)) as caught:
            auth._device_token(timeout=0.6 if mode == "sleep" else 5, notify=lambda _: None)
    assert time.monotonic() - started_at < 8
    assert "hf_" not in str(caught.value)
    assert_cleaned(receipt, started)


@pytest.mark.skipif(os.name == "nt", reason="Windows symlink requires an unrelated privilege")
def test_device_token_symlink_is_rejected(auth, tmp_path):
    with device_child(auth, tmp_path, "symlink") as (receipt, started):
        with pytest.raises(RuntimeError):
            auth._device_token(timeout=5, notify=lambda _: None)
    assert_cleaned(receipt, started)


def test_keyboard_interrupt_kills_owned_child_and_removes_cache(auth, tmp_path):
    def interrupt(message):
        if "https://huggingface.co/" in message:
            raise KeyboardInterrupt
    with device_child(auth, tmp_path, "sleep") as (receipt, started):
        with pytest.raises(KeyboardInterrupt):
            auth._device_token(timeout=5, notify=interrupt)
    assert_cleaned(receipt, started)


def test_secret_lookup_cannot_wait_forever(auth):
    def slow_secret(name):
        time.sleep(2)
        return "hf_lateSecret"
    userdata = SimpleNamespace(get=slow_secret)
    started = time.monotonic()
    with patch.dict(sys.modules, {"google.colab": SimpleNamespace(userdata=userdata)}), hub_api(), \
            patch.object(auth, "_device_token", return_value="hf_fixtureDeviceToken"):
        assert auth.authenticate(RELEASE, timeout=0.1, notify=lambda _: None) == "hf_fixtureDeviceToken"
    assert time.monotonic() - started < 1


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_unbounded_or_invalid_timeout_is_rejected_before_spawning(auth, timeout):
    with patch.object(auth.subprocess, "Popen", side_effect=AssertionError("must not spawn")):
        with pytest.raises(ValueError):
            auth._device_token(timeout=timeout)

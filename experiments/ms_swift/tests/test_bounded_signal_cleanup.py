"""CPU-only checks for termination of a detached evaluation worker."""
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from gemma_eval import bounded


PLAN = {"kind": "chat", "counts": {"ready": 1}, "model": {}}
REQUESTS = [{"id": "one", "status": "ready"}]

# Reap the child on group termination, so that group disappearance is observable.
WORKER = """
import os, signal, subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'])
def stop(signum, frame):
    child.wait(timeout=2)
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
ready = Path(sys.argv[1])
pending = ready.with_suffix('.pending')
pending.write_text(str(os.getpid()) + ' ' + str(child.pid))
pending.replace(ready)
time.sleep(20)
"""


def run_wrapper(directory):
    os.setsid()
    before = signal.getsignal(signal.SIGTERM)
    def launch(argv, **kwargs):
        return subprocess.Popen([sys.executable, "-c", WORKER, str(directory / "ready")], **kwargs)
    with patch.object(bounded, "load_plan", return_value=(PLAN, REQUESTS)):
        bounded.run_bounded(directory / "plan.json", directory / "out", max_seconds=15,
                            execute=True, popen_factory=launch)
    if signal.getsignal(signal.SIGTERM) != before:
        raise AssertionError("wrapper did not restore the previous signal handler")


class WorkerSignalTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "requires Linux process groups")
    def test_outer_sigterm_reaps_nested_worker_group_and_preserves_denominator(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "plan.json").write_text("{}")
            wrapper = multiprocessing.get_context("fork").Process(target=run_wrapper, args=(directory,))
            wrapper.start()
            worker = None
            try:
                deadline = time.monotonic() + 4
                while not (directory / "ready").exists() and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertTrue((directory / "ready").exists(), "worker did not start")
                worker, grandchild = map(int, (directory / "ready").read_text().split())
                self.assertEqual(os.getpgid(grandchild), worker)
                self.assertNotEqual(os.getpgid(worker), os.getpgid(wrapper.pid))
                os.killpg(wrapper.pid, signal.SIGTERM)
                wrapper.join(timeout=4)
                self.assertEqual(wrapper.exitcode, 0, "outer termination bypassed worker cleanup")
                with self.assertRaises(ProcessLookupError):
                    os.killpg(worker, 0)
                summary = json.loads((directory / "out/summary.json").read_text())
                self.assertEqual(summary["status"], "interrupted")
                self.assertTrue(summary["cleanup"]["cleanup_success"])
                self.assertEqual(summary["statuses"], {"interrupted_by_user": 1})
            finally:
                if worker is not None:
                    try:
                        os.killpg(worker, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                if wrapper.is_alive():
                    wrapper.kill()
                wrapper.join(timeout=1)

    def test_unexpected_monitor_failure_stops_acquired_worker_and_reraises(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "plan.json").write_text("{}")
            processes = []
            def launch(argv, **kwargs):
                proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"], **kwargs)
                processes.append(proc)
                return proc
            write = bounded._atomic_json
            def fail_while_worker_runs(path, data):
                if data["status"] == "running":
                    raise RuntimeError("unexpected manifest failure")
                write(path, data)
            try:
                with patch.object(bounded, "load_plan", return_value=(PLAN, REQUESTS)), \
                        patch.object(bounded, "_atomic_json", fail_while_worker_runs), \
                        self.assertRaisesRegex(RuntimeError, "unexpected manifest"):
                    bounded.run_bounded(directory / "plan.json", directory / "out", max_seconds=5,
                                        execute=True, popen_factory=launch)
                self.assertIsNotNone(processes[0].poll(), "worker survived a monitor exception")
            finally:
                for proc in processes:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait(timeout=1)

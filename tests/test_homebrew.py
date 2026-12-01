"""Exercise the Homebrew bootstrap without Homebrew, packages or model downloads."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


class HomebrewLauncherTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source = self.root / "Cellar with spaces" / "app"
        self.source.mkdir(parents=True)
        shutil.copy2(ROOT / "opinel", self.source / "opinel")
        for name in ("opinel_mac.py", "opinel_setup.py"):
            (self.source / name).write_text(
                'import json, os, sys\n'
                'print(json.dumps({"script": __file__, "args": sys.argv[1:], '
                '"python": os.environ.get("OPINEL_PYTHON"), '
                '"command": os.environ.get("OPINEL_COMMAND")}))\n')
        formula = (ROOT / "Formula" / "opinel.rb").read_text()
        embedded = re.search(r"  HOMEBREW_LAUNCHER = <<~'PYTHON'\.freeze\n(.*?)^  PYTHON$",
                             formula, re.DOTALL | re.MULTILINE)
        self.assertIsNotNone(embedded)
        self.launcher = self.root / "launcher.py"
        self.launcher.write_text(textwrap.dedent(embedded[1]))
        self.data = self.root / "user data"
        self.environment = {**os.environ, "OPINEL_HOME": str(self.data)}
        self.environment.pop("OPINEL_PYTHON", None)
        self.environment.pop("OPINEL_COMMAND", None)

    def launch(self, *arguments, version="1.0.0"):
        return subprocess.run([sys.executable, str(self.launcher), str(self.source), version, *arguments],
                              env=self.environment, capture_output=True, text=True, check=False)

    def setup(self, version="1.0.0"):
        result = self.launch("setup", version=version)
        self.assertEqual(result.returncode, 0, result.stderr)
        return self.data / "versions" / version

    def fake_environment(self, workspace, name):
        python = workspace / name / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        python.chmod(0o755)

    def test_version_and_help_work_without_creating_user_data(self):
        for arguments in (("--version",), ("chat", "--help"), ("setup", "--help")):
            with self.subTest(arguments=arguments):
                result = self.launch(*arguments)
                self.assertEqual(result.returncode, 0, result.stderr)
                payload = json.loads(result.stdout)
                self.assertEqual(payload["args"], list(arguments[1:] if arguments[0] == "setup" else arguments))
                self.assertFalse(self.data.exists())

    def test_setup_uses_homebrew_python_and_copies_source_outside_cellar(self):
        workspace = self.setup()
        self.assertEqual((workspace / "opinel").read_bytes(), (self.source / "opinel").read_bytes())
        self.assertTrue((workspace / "opinel").stat().st_mode & 0o111)
        result = self.launch("setup")
        payload = json.loads(result.stdout)
        self.assertEqual(payload["python"], sys.executable)
        self.assertEqual(payload["command"], "opinel")
        self.assertEqual(Path(payload["script"]).parent, workspace)
        self.assertFalse((self.source / "models").exists())
        self.assertFalse((self.source / ".cache").exists())

    def test_models_and_cache_survive_upgrade_but_environments_are_separate(self):
        old = self.setup()
        self.fake_environment(old, ".venv")
        (self.data / "models" / "keep").write_text("existing weights")
        (self.data / ".cache" / "keep").write_text("existing cache")
        new = self.setup("1.0.1")
        self.assertTrue((old / ".venv").exists())
        self.assertFalse((new / ".venv").exists())
        for name in ("models", ".cache"):
            self.assertEqual((old / name).resolve(), (new / name).resolve())
            self.assertTrue((new / name / "keep").is_file())

    def test_backend_arguments_and_prompt_are_forwarded_without_shell_interpretation(self):
        workspace = self.setup()
        for environment, backend in ((".venv", "torch"), (".venv-mlx", "mlx")):
            self.fake_environment(workspace, environment)
            for option in (("--backend", backend), (f"--backend={backend}",)):
                arguments = ("generate", *option, "--prompt", "a b; $(echo unchanged)")
                result = self.launch(*arguments)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["args"], list(arguments))

    def test_reinstall_preserves_existing_workspace(self):
        workspace = self.setup()
        marker = workspace / "local marker"
        marker.write_text("keep")
        self.setup()
        self.assertEqual(marker.read_text(), "keep")

    def test_concurrent_initialization_and_setup_are_serialized(self):
        (self.source / "opinel_setup.py").write_text(
            'import os, time\nfrom pathlib import Path\n'
            'guard = Path(__file__).parent / "setup busy"\n'
            'fd = os.open(guard, os.O_CREAT | os.O_EXCL | os.O_WRONLY)\n'
            'try:\n    time.sleep(0.1)\nfinally:\n    os.close(fd)\n    guard.unlink()\n')
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: self.launch("setup"), range(4)))
        self.assertTrue(all(result.returncode == 0 for result in results), results)
        self.assertEqual([p.name for p in (self.data / "versions").iterdir()], ["1.0.0"])
        self.assertEqual((self.data / "versions/1.0.0/models").resolve(), self.data / "models")

    def start_slow_setup(self):
        """A setup that runs until "release" exists, and takes a while to clean up after Ctrl+C."""
        (self.source / "opinel_setup.py").write_text(
            'import sys, time\nfrom pathlib import Path\n'
            'here = Path(__file__).parent\n'
            'try:\n'
            '    (here / "started").touch()\n'
            '    while not (here / "release").exists():\n        time.sleep(0.02)\n'
            'except KeyboardInterrupt:\n'
            '    time.sleep(1)\n    (here / "cleaned").touch()\n    sys.exit(130)\n')
        process = subprocess.Popen([sys.executable, str(self.launcher), str(self.source), "1.0.0", "setup"],
                                   env=self.environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   start_new_session=True)

        def stop():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()

        self.addCleanup(stop)
        workspace = self.data / "versions" / "1.0.0"
        deadline = time.monotonic() + 10
        while not (workspace / "started").exists():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.02)
        return process, workspace

    def test_other_commands_run_while_setup_is_in_progress(self):
        process, workspace = self.start_slow_setup()
        self.fake_environment(workspace, ".venv")
        result = subprocess.run([sys.executable, str(self.launcher), str(self.source), "1.0.0", "doctor"],
                                env=self.environment, capture_output=True, text=True, check=False, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNone(process.poll())
        (workspace / "release").touch()
        self.assertEqual(process.wait(timeout=10), 0)

    def test_second_setup_says_it_is_waiting(self):
        process, workspace = self.start_slow_setup()
        second = subprocess.Popen([sys.executable, str(self.launcher), str(self.source), "1.0.0", "setup"],
                                  env=self.environment, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self.addCleanup(second.stderr.close)
        self.addCleanup(second.kill)
        self.assertIn("attente", second.stderr.readline())
        (workspace / "release").touch()
        self.assertEqual(second.wait(timeout=10), 0)
        self.assertEqual(process.wait(timeout=10), 0)

    def test_interrupted_setup_is_awaited_before_releasing_the_lock(self):
        process, workspace = self.start_slow_setup()
        os.killpg(process.pid, signal.SIGINT)  # what Ctrl+C does in a terminal
        self.assertEqual(process.wait(timeout=10), 130)
        self.assertTrue((workspace / "cleaned").exists())

    def test_deleted_shared_folders_are_recreated(self):
        workspace = self.setup()
        for name in ("models", ".cache"):
            shutil.rmtree(self.data / name)
        self.setup()
        for name in ("models", ".cache"):
            self.assertTrue((workspace / name).is_dir())

    def test_failed_setup_explains_where_the_environments_are(self):
        (self.source / "opinel_setup.py").write_text("raise SystemExit(3)\n")
        result = self.launch("setup")
        self.assertEqual(result.returncode, 3)
        self.assertIn(str(self.data / "versions" / "1.0.0"), result.stderr)

    def test_failed_copy_can_be_retried_without_partial_workspace(self):
        (self.source / "models").mkdir()  # invalid source: reserved shared-data directory
        self.assertNotEqual(self.launch("setup").returncode, 0)
        self.assertEqual(list((self.data / "versions").iterdir()), [])
        (self.source / "models").rmdir()
        self.setup()

    def test_invalid_workspace_version_is_rejected_before_writing(self):
        self.assertNotEqual(self.launch("setup", version="../../escape").returncode, 0)
        self.assertFalse(self.data.exists())

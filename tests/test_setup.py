import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import opinel_setup
from opinel_mac import MODEL, REVISION, ROOT, local_source


def make_source(root):
    folder = root / "models" / "opinel-n8"
    folder.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        (folder / name).write_text("{}")
    return folder


def make_converted(root, revision=REVISION):
    folder = root / opinel_setup.CONVERTED
    folder.mkdir(parents=True)
    (folder / "OPINEL_PROVENANCE.json").write_text(json.dumps({
        "source_repository": MODEL, "source_revision": revision, "format": "mlx-n8", "verified_tensors": 1}))
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "model-1.safetensors"}}))
    (folder / "model-1.safetensors").write_text("")
    return folder


class SetupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("HF_HOME", None)
        os.environ.pop("HF_HUB_CACHE", None)

    def steps(self, outdated, space=10 ** 12):
        """Run setup with fake environments; return the commands it would execute."""
        commands = []
        usage = mock.Mock(free=space)
        with mock.patch.object(opinel_setup, "outdated_packages", lambda root, name, lock: outdated), \
                mock.patch.object(opinel_setup.shutil, "disk_usage", return_value=usage), \
                contextlib.redirect_stdout(io.StringIO()):
            opinel_setup.setup(self.root, run=lambda command, root: commands.append(
                " ".join(str(part).replace(str(self.root) + "/", "") for part in command[1:])))
        return commands

    def test_fresh_install_creates_environments_downloads_converts_and_checks(self):
        commands = self.steps(None)
        self.assertEqual([c.split()[-1] for c in commands],
                         [".venv", "requirements.lock.txt", ".venv-mlx", "requirements-mlx.lock.txt",
                          "download", "convert-mlx", "mlx"])

    def test_complete_install_only_runs_the_final_check(self):
        make_converted(self.root)
        self.assertEqual(self.steps([]), ["opinel_mac.py doctor --backend mlx"])

    def test_present_weights_are_not_downloaded_again(self):
        make_source(self.root)
        self.assertEqual(self.steps([])[0], "opinel_mac.py convert-mlx")

    def test_outdated_environment_is_reinstalled_without_being_recreated(self):
        make_converted(self.root)
        commands = self.steps(["mlx"])
        self.assertTrue(all("-m venv" not in c for c in commands))
        self.assertEqual(sum("pip install" in c for c in commands), 2)

    def test_invalid_conversion_stops_before_any_command(self):
        make_converted(self.root, revision="other")
        with self.assertRaisesRegex(opinel_setup.SetupError, "conversion complète"):
            self.steps(None)

    def test_missing_disk_space_stops_before_any_command(self):
        with self.assertRaisesRegex(opinel_setup.SetupError, "Espace disque"):
            self.steps(None, space=10 ** 9)

    def test_wrong_architecture_or_python_version_is_refused(self):
        for machine, version in (("x86_64", (3, 12)), ("arm64", (3, 13))):
            with self.assertRaises(opinel_setup.SetupError):
                opinel_setup.check_host("darwin", machine, version)
        opinel_setup.check_host("darwin", "arm64", (3, 12))

    def test_unusable_environment_is_reported_not_deleted(self):
        python = self.root / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text("#!/bin/sh\nexit 3\n")
        python.chmod(0o755)
        with self.assertRaisesRegex(opinel_setup.SetupError, "inutilisable") as raised:
            opinel_setup.outdated_packages(self.root, ".venv", "requirements.lock.txt")
        # An absolute path: copied from another folder, the command cannot delete that folder's .venv.
        self.assertIn(f"rm -rf {shlex.quote(str(self.root / '.venv'))})", str(raised.exception))
        self.assertTrue(python.exists())

    def test_lock_check_accepts_git_commit_from_vcs_info_or_local_build(self):
        commit = "87b7b583a697537aa68f47130b40884700b5f55f"
        packages = self.root / "site"
        installed = {  # name: (version, direct_url.json)
            "fake-vcs": ("0.1", {"url": "https://x", "vcs_info": {"vcs": "git", "commit_id": commit}}),
            "fake-local": (f"0.0.0+git.{commit[:8]}", {"url": "file:///tmp/src", "dir_info": {}}),
            "fake-other": ("0.0.0+git.deadbeef", {"url": "file:///tmp/src", "dir_info": {}}),
            "fake-pinned": ("1.0", None),
        }
        for name, (version, direct) in installed.items():
            info = packages / f"{name.replace('-', '_')}-{version}.dist-info"
            info.mkdir(parents=True)
            (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
            if direct:
                (info / "direct_url.json").write_text(json.dumps(direct))
        lock = self.root / "lock.txt"
        lock.write_text("".join(f"{name} @ git+https://example.org/{name}.git@{commit}\n"
                                for name in ("fake-vcs", "fake-local", "fake-other"))
                        + "fake-pinned==1.0\nfake-missing==2.0\n")
        result = subprocess.run([sys.executable, "-c", opinel_setup.CHECK_ENVIRONMENT, str(lock)],
                                capture_output=True, text=True, check=True,
                                env={**os.environ, "PYTHONPATH": str(packages)})
        self.assertEqual(result.stdout.split(), ["fake-other", "fake-missing"])

    def test_local_source_finds_the_pinned_hugging_face_snapshot(self):
        self.assertIsNone(local_source(self.root))
        snapshot = (self.root / ".cache" / "huggingface" / "hub" / f"models--{MODEL.replace('/', '--')}"
                    / "snapshots" / REVISION)
        snapshot.mkdir(parents=True)
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            (snapshot / name).write_text("{}")
        self.assertEqual(local_source(self.root), snapshot)
        self.assertEqual(local_source(self.root), snapshot)

    def launcher(self, *arguments, **environment):
        shutil.copyfile(ROOT / "opinel", self.root / "opinel")
        return subprocess.run(["sh", str(self.root / "opinel"), "setup", *arguments], text=True,
                              capture_output=True, env={**os.environ, **environment}, check=False)

    def test_launcher_runs_setup_with_the_chosen_python(self):
        python = self.root / "python"
        python.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
        python.chmod(0o755)
        script = str(self.root / "opinel_setup.py")
        result = self.launcher("--python", str(python))
        self.assertEqual(result.stdout.splitlines(), [script, "--python", str(python)])
        result = self.launcher(OPINEL_PYTHON=str(python))
        self.assertEqual(result.stdout.splitlines(), [script])

    def test_messages_name_the_installed_command(self):
        result = self.launcher("--python", str(self.root / "absent"), OPINEL_COMMAND="opinel")
        self.assertIn(": opinel setup --python", result.stderr)
        result = subprocess.run([sys.executable, str(ROOT / "opinel_setup.py"), "--help"], text=True,
                                capture_output=True, check=True, env={**os.environ, "OPINEL_COMMAND": "opinel"})
        self.assertIn("usage: opinel setup", result.stdout)

    def test_interrupted_step_is_awaited_instead_of_killed(self):
        script = self.root / "step.py"
        script.write_text("import os, signal, time\nfrom pathlib import Path\n"
                          "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
                          "os.kill(os.getppid(), signal.SIGINT)\n"
                          "time.sleep(1)\n"
                          "Path('cleaned').touch()\n")
        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, previous)
        with self.assertRaises(KeyboardInterrupt):
            opinel_setup.run([sys.executable, script], self.root)
        self.assertTrue((self.root / "cleaned").exists())

    def test_launcher_explains_a_missing_python(self):
        result = self.launcher("--python", str(self.root / "absent"))
        self.assertEqual(result.returncode, 1)
        self.assertIn("Python 3.12 introuvable", result.stderr)


if __name__ == "__main__":
    unittest.main()

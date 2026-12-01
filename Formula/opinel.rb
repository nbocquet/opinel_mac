class Opinel < Formula
  desc "Run the Opinel language model locally on Apple Silicon"
  homepage "https://github.com/nbocquet/opinel_mac"
  url "https://github.com/nbocquet/opinel_mac/releases/download/v1.0.1/opinel-1.0.1.tar.gz"
  sha256 "37ac38201d1484b25cfae3090bc622e4489b55b91c51a6fe599204a92a6e9fd2"
  license "Apache-2.0"

  depends_on arch: :arm64
  depends_on "git"
  depends_on :macos
  depends_on "python@3.12"

  # A bootstrap tap: setup retains the release's two locked Python environments.
  # Keep mutable environments and weights out of the Cellar and across upgrades.
  HOMEBREW_LAUNCHER = <<~'PYTHON'.freeze
    import fcntl
    import os
    from pathlib import Path
    import re
    import shutil
    import subprocess
    import sys
    import tempfile


    def run_setup(root, workspace, arguments, environment):
        with (root / ".setup.lock").open("a") as lock:
            try:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    print("Un autre « opinel setup » est en cours : attente de sa fin (Ctrl+C pour abandonner).",
                          file=sys.stderr, flush=True)
                    fcntl.flock(lock, fcntl.LOCK_EX)
            except KeyboardInterrupt:
                return 130
            process = subprocess.Popen(["/bin/sh", str(workspace / "opinel"), *arguments], env=environment)
            while True:
                # Ctrl+C also reaches the child: keep the lock until it has cleaned up and exited.
                try:
                    status = process.wait()
                    break
                except KeyboardInterrupt:
                    pass
        if status < 0:
            status = 128 - status
        if status:
            # The release's own messages assume a source checkout.
            print(f"\nInstallation Homebrew : lire « ./opinel » comme « opinel ». Les chemins relatifs "
                  f"ci-dessus (.venv, .venv-mlx) sont dans {workspace} ; ne rien supprimer dans un autre dossier.",
                  file=sys.stderr, flush=True)
        return status


    def main():
        source, version, *arguments = sys.argv[1:]
        source = Path(source).resolve()
        if not re.fullmatch(r"\d+\.\d+\.\d+(?:_\d+)?", version):
            raise ValueError("Version Homebrew invalide.")
        environment = dict(os.environ)
        environment.setdefault("OPINEL_PYTHON", sys.executable)
        # Releases from 1.0.1 use it in their messages instead of "./opinel".
        environment.setdefault("OPINEL_COMMAND", "opinel")
        # Help and version must work immediately, without models or environments.
        if any(option in arguments for option in ("--version", "--help", "-h")):
            setup = arguments[:1] == ["setup"]
            script = source / ("opinel_setup.py" if setup else "opinel_mac.py")
            return subprocess.call([sys.executable, "-B", str(script), *(arguments[1:] if setup else arguments)],
                                   env=environment)
        root = Path(os.environ.get("OPINEL_HOME") or
                    Path.home() / "Library" / "Application Support" / "Opinel").expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        versions = root / "versions"
        versions.mkdir(exist_ok=True)
        workspace = versions / version
        # Held only while preparing folders, so that setup never blocks other commands.
        with (root / ".homebrew.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            # Recreated on each launch: the user may delete them to free space.
            for name in ("models", ".cache"):
                shared = root / name
                if not shared.is_symlink():
                    shared.mkdir(exist_ok=True)
            if not workspace.exists():
                staging = Path(tempfile.mkdtemp(prefix=".install-", dir=versions))
                try:
                    shutil.copytree(source, staging, dirs_exist_ok=True, symlinks=True)
                    for name in ("models", ".cache"):
                        (staging / name).symlink_to(root / name, target_is_directory=True)
                    staging.rename(workspace)
                finally:
                    if staging.exists():
                        shutil.rmtree(staging)
        # Setup writes shared models and environments: one at a time.
        if arguments[:1] == ["setup"]:
            return run_setup(root, workspace, arguments, environment)
        os.execvpe("/bin/sh", ["sh", str(workspace / "opinel"), *arguments], environment)


    if __name__ == "__main__":
        raise SystemExit(main())
  PYTHON

  def install
    # .brew_home is Homebrew's temporary build HOME, not part of the release.
    (libexec/"app").install buildpath.children.reject { |path| path.basename.to_s == ".brew_home" }
    (libexec/"homebrew_launcher.py").write HOMEBREW_LAUNCHER
    (bin/"opinel").write <<~SH
      #!/bin/sh
      exec "#{formula_opt_bin("python@3.12")}/python3.12" "#{libexec}/homebrew_launcher.py" "#{libexec}/app" "#{pkg_version}" "$@"
    SH
  end

  def caveats
    <<~EOS
      Prepare the Python environments and download/convert the models once:
        opinel setup
      Then run:
        opinel chat --backend mlx

      Data and environments are stored in:
        ~/Library/Application Support/Opinel
      Set OPINEL_HOME to choose another directory.
      Models and caches are shared between versions; environments are versioned.
      brew uninstall preserves these user data.
    EOS
  end

  test do
    ENV["OPINEL_HOME"] = (testpath/"user data").to_s
    assert_match "Opinel #{version}", shell_output("#{bin}/opinel --version")
    refute_path_exists testpath/"user data"
    refute_path_exists libexec/"app/.brew_home"
    assert_match "Installe Opinel", shell_output("#{bin}/opinel setup --help")
    refute_path_exists libexec/"app/__pycache__"
    assert_match "Environnement absent", shell_output("#{bin}/opinel doctor 2>&1", 1)
    workspace = testpath/"user data/versions/#{pkg_version}"
    assert_path_exists workspace/"opinel"
    assert_equal (testpath/"user data/models").realpath, (workspace/"models").realpath
    assert_equal (testpath/"user data/.cache").realpath, (workspace/".cache").realpath
  end
end

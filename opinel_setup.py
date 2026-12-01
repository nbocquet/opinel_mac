"""./opinel setup: both environments, the N8 weights and the MLX conversion, in one command.

Standard library only: this runs with the system Python 3.12, before any environment exists.
Every step first checks what is already there, so the command can be run again at any time.
"""

import argparse
import json
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys

from opinel_mac import COMMAND, MODEL, REVISION, ROOT, local_source

ENVIRONMENTS = ((".venv", "requirements.lock.txt"), (".venv-mlx", "requirements-mlx.lock.txt"))
CONVERTED = Path("models") / "opinel-n8-mlx-n8"
# Disk space each missing step needs, in bytes (measured sizes, rounded up).
SPACE = {".venv": 1.2e9, ".venv-mlx": 0.6e9, "download": 7.5e9, "convert": 7.5e9}

# Run inside an environment: print what differs from its lock file.
CHECK_ENVIRONMENT = """
import importlib.metadata as metadata, json, platform, sys
if sys.version_info[:2] != (3, 12) or platform.machine() != "arm64":
    sys.exit(3)
wrong = []
for line in open(sys.argv[1]):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    name, git, source = line.partition(" @ ")
    if not git:
        name, _, version = line.partition("==")
    try:
        installed = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        wrong.append(name)
        continue
    if git:
        direct = json.loads(installed.read_text("direct_url.json") or "{}")
        found, version = direct.get("vcs_info", {}).get("commit_id"), source.rpartition("@")[2]
        # Built from a local copy of the pinned commit: no vcs_info, but the version names the commit.
        if installed.version.endswith("+git." + version[:8]):
            found = version
    else:
        found = installed.version
    if found != version:
        wrong.append(name)
print(" ".join(wrong))
"""


class SetupError(Exception):
    """A step cannot be done; the message says what to do."""


def check_host(system=None, machine=None, version=None):
    system = system or sys.platform
    machine = machine or platform.machine()
    version = version or sys.version_info[:2]
    if system != "darwin":
        raise SetupError("Opinel demande un Mac Apple Silicon.")
    if machine != "arm64":
        raise SetupError(f"Python {machine} détecté : il faut un Python arm64 (Mac Apple Silicon, hors Rosetta). "
                         "Choisir un autre interpréteur avec --python CHEMIN.")
    if tuple(version) != (3, 12):
        raise SetupError(f"Python {version[0]}.{version[1]} détecté : il faut Python 3.12 "
                         "(brew install python@3.12, ou --python CHEMIN).")


def outdated_packages(root, environment, lock):
    """Names that differ from the lock file; None if the environment does not exist yet."""
    python = root / environment / "bin" / "python"
    if not python.exists():
        return None
    try:
        result = subprocess.run([str(python), "-c", CHECK_ENVIRONMENT, str(root / lock)],
                                capture_output=True, text=True, check=False)
    except OSError:
        result = None
    if result is None or result.returncode != 0:
        raise SetupError(f"{environment} est inutilisable (autre Python ou autre architecture). "
                         f"Le supprimer (rm -rf {shlex.quote(str(root / environment))}) puis relancer {COMMAND} setup.")
    return result.stdout.split()


def converted_is_valid(folder):
    try:
        manifest = json.loads((folder / "OPINEL_PROVENANCE.json").read_text())
        index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    except (OSError, ValueError, KeyError):
        return False
    return (manifest.get("source_repository") == MODEL and manifest.get("source_revision") == REVISION
            and manifest.get("format") == "mlx-n8" and bool(manifest.get("verified_tensors"))
            and all((folder / name).is_file() for name in set(index.values())))


def check_space(root, missing, free=None):
    needed = sum(SPACE[step] for step in missing)
    free = shutil.disk_usage(root).free if free is None else free
    if free < needed:
        raise SetupError(f"Espace disque insuffisant : environ {needed / 1e9:.0f} Go nécessaires, "
                         f"{free / 1e9:.1f} Go libres.")


def run(command, root):
    process = subprocess.Popen([str(part) for part in command], cwd=root)
    interrupted = False
    while True:
        # Ctrl+C also reaches the child: let it clean up instead of killing it, as subprocess.run would.
        try:
            status = process.wait()
            break
        except KeyboardInterrupt:
            interrupted = True
    if interrupted:
        raise KeyboardInterrupt
    if status != 0:
        raise SetupError(f"Étape interrompue (voir le message ci-dessus). Relancer {COMMAND} setup reprend ici.")


def setup(root=ROOT, run=run):
    converted = root / CONVERTED
    # Inspect everything before changing anything, so that errors show up at once.
    outdated = {name: outdated_packages(root, name, lock) for name, lock in ENVIRONMENTS}
    ready = converted_is_valid(converted)
    if converted.exists() and not ready:
        raise SetupError(f"{converted} existe mais n'est pas une conversion complète et vérifiée. "
                         f"Le déplacer ou le supprimer, puis relancer {COMMAND} setup.")
    source = local_source(root)
    missing = [name for name, packages in outdated.items() if packages is None]
    if not ready:
        missing += ["convert"] if source else ["download", "convert"]
    check_space(root, missing)

    for environment, lock in ENVIRONMENTS:
        python = root / environment / "bin" / "python"
        if outdated[environment] == []:
            print(f"{environment} : à jour.", flush=True)
            continue
        if outdated[environment] is None:
            print(f"{environment} : création.", flush=True)
            run([sys.executable, "-m", "venv", root / environment], root)
        print(f"{environment} : installation de {lock}.", flush=True)
        run([python, "-m", "pip", "install", "--disable-pip-version-check", "-r", root / lock], root)

    python = root / ".venv" / "bin" / "python"
    if ready:
        print(f"Conversion MLX : déjà faite ({CONVERTED}).", flush=True)
    else:
        if source:
            print(f"Poids N°8 : déjà présents ({source}).", flush=True)
        else:
            print("Poids N°8 : téléchargement, environ 7 Go.", flush=True)
            run([python, root / "opinel_mac.py", "download"], root)
        print("Conversion MLX.", flush=True)
        run([python, root / "opinel_mac.py", "convert-mlx"], root)
    run([root / ".venv-mlx" / "bin" / "python", root / "opinel_mac.py", "doctor", "--backend", "mlx"], root)
    print(f"Installation terminée. Essayer : {COMMAND} chat --backend mlx", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog=f"{COMMAND} setup", description="Installe Opinel : environnements, "
                                     "poids N°8 et conversion MLX. Peut être relancé sans risque.")
    parser.add_argument("--python", help="Python 3.12 arm64 à utiliser (ou variable OPINEL_PYTHON)")
    parser.parse_args(argv)
    try:
        check_host()
        if not shutil.which("git"):
            raise SetupError("git est absent (mlx-lm s'installe depuis Git) : xcode-select --install.")
        setup()
    except SetupError as error:
        print(f"Installation interrompue : {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(f"\nInstallation interrompue. Relancer {COMMAND} setup reprend ici.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

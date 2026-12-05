"""Run a command of a uv project on a rented GPU: `gpu-run {modal,runpod} [options] -- CMD ...` from its checkout.

    main()                 CLI entry point (`gpu-run`); `gpu-run runpod --reap` deletes finished detached pods;
                           `gpu-run runpod --image IMG -- CMD` runs CMD in IMG's own environment (no uv sync);
                           `gpu-run runpod --fetch RUN [--to DIR]` downloads /runs/RUN from the volume
    job(cmd, gpus, hours, groups, detach, pushed) -> runpod.Job   the HEAD commit of this checkout, to run
    modal_run(job) -> None                                run on Modal (below)
    runpod.runpod_run(job) -> None                        run on RunPod (runpod.py)
    needs_github(lock) -> bool                            uv.lock has github.com git sources (needs the secret)

Both providers run the command with the project's locked environment at HEAD (uncommitted tracked changes are
refused), with outputs under /runs persisting across runs and RUNS_DIR, GPU_RUN_COMMIT and HF_HOME set.

Modal: the command runs in /repo, a copy of the committed tree at HEAD (uncommitted tracked changes are refused), with the
project's locked environment (`uv sync --frozen`, root project not installed: /repo/src and /repo are on PYTHONPATH)
on an image with the CUDA 13.0 toolkit. Volumes: `gpu-infer-hf` (Hugging Face cache, shared by projects) at /cache
and `<project>-runs` at /runs, so a script writing under /runs keeps its outputs across preemptions (Modal restarts a
preempted input; scripts must resume) and `modal volume get <project>-runs PATH` fetches them. Environment:
GPU_RUN_COMMIT (the commit), RUNS_DIR=/runs. A lock with GitHub git dependencies needs the Modal secret `github`
(GITHUB_TOKEN with read access). Billing is per second while the container runs (`modal app list` / `modal app stop`).
"""

import argparse
import re
import shlex
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from gpu_infer import runpod

CUDA_IMAGE = "nvidia/cuda:13.0.2-devel-ubuntu24.04"
PYTHON = "3.12"
MAX_HOURS = 24  # Modal's function timeout limit; also gpu-run's cap on RunPod
# Global git credential helper for github.com; it reads $GITHUB_TOKEN from the build secret, so no token is stored
# in the image. (uv drops GIT_CONFIG_* variables, so this must be file config.)
GIT_AUTH = ("git config --global credential.https://github.com.helper "
            "'!f() { echo username=x-access-token; echo \"password=$GITHUB_TOKEN\"; }; f'")
TOKEN_CHECK = 'test -n "$GITHUB_TOKEN" || { echo "Modal secret github lacks GITHUB_TOKEN" >&2; exit 1; }'


def main() -> None:
    args = _parse_args()
    if args.backend == "runpod" and args.reap:
        print("deleted:", runpod.reap() or "nothing")
        return
    if args.backend == "runpod" and args.fetch:
        root = Path(_git("rev-parse", "--show-toplevel"))
        project = tomllib.loads((root / "pyproject.toml").read_text())["project"]["name"]
        print("fetched:", runpod.fetch(project, args.fetch, Path(args.to)))
        return
    if not args.cmd:
        sys.exit("gpu-run: give a command after --")
    j = job(args.cmd, args.gpu.split(","), args.hours, args.group, args.detach, pushed=args.backend == "runpod",
            image=getattr(args, "image", None))
    if not 0 < j.hours <= MAX_HOURS:
        raise SystemExit(f"--hours must be in (0, {MAX_HOURS}]")
    print(f"gpu-run: {j.project} @ {j.commit[:9]} on {args.backend} {'|'.join(j.gpus)}: {shlex.join(j.cmd)}",
          flush=True)
    (modal_run if args.backend == "modal" else runpod.runpod_run)(j)


def job(cmd: list[str], gpus: list[str], hours: float, groups: list[str], detach: bool, pushed: bool,
        image: str | None = None) -> runpod.Job:
    """This checkout's HEAD as a job. `pushed`: the provider clones from GitHub, so HEAD must be on origin. `image`
    (RunPod): run in that container image's own environment instead of the locked one."""
    root, commit = _clean_checkout()
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]["name"]
    repo = _https(_git("remote", "get-url", "origin", cwd=root))
    if pushed and not _git("branch", "-r", "--contains", commit, cwd=root):
        raise SystemExit("gpu-run: push HEAD first (the pod clones it from GitHub)")
    return runpod.Job(project, repo, commit, cmd, gpus, hours, groups, detach, image)


def modal_run(job: "runpod.Job") -> None:
    """Run the job on one Modal GPU of the first available type in job.gpus (Modal names, e.g. "L40S"), streaming
    its output; raises if it exits nonzero. `detach` keeps it running if this process exits. Bills the workspace."""
    import modal
    with tempfile.TemporaryDirectory(prefix="gpu-run-") as tree:
        _export(Path(_git("rev-parse", "--show-toplevel")), Path(tree))
        image = _image(Path(tree), job.groups, job.commit)
        app = modal.App(f"{job.project}-gpu-run")
        volumes = {"/cache": modal.Volume.from_name("gpu-infer-hf", create_if_missing=True),
                   "/runs": modal.Volume.from_name(f"{job.project}-runs", create_if_missing=True)}

        def run(cmd: list[str]) -> None:  # nested, so Modal pickles it by value; runs in the container
            import os
            import subprocess
            print(f"gpu-run: commit {os.environ['GPU_RUN_COMMIT']}", flush=True)
            subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
            code = subprocess.run(cmd, cwd="/repo").returncode
            if code:  # Modal marks the run failed and does not retry it (only preemptions restart)
                raise RuntimeError(f"command exited with {code}")

        gpus = job.gpus
        remote = app.function(image=image, gpu=gpus if len(gpus) > 1 else gpus[0], volumes=volumes,
                              timeout=int(job.hours * 3600), serialized=True, name="run")(run)
        with modal.enable_output(), app.run(detach=job.detach):
            remote.remote(job.cmd)


def _clean_checkout() -> tuple[Path, str]:
    root = Path(_git("rev-parse", "--show-toplevel"))
    if _git("status", "--porcelain", "--untracked-files=no", cwd=root):
        raise SystemExit("gpu-run: commit or stash tracked changes first (the run uses HEAD)")
    return root, _git("rev-parse", "HEAD", cwd=root)


def _export(root: Path, tree: Path) -> None:
    """The committed tree at HEAD, without .git."""
    archive = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=root, check=True, capture_output=True)
    subprocess.run(["tar", "-x", "-C", str(tree)], input=archive.stdout, check=True)


def _image(tree: Path, groups: list[str], commit: str):
    import modal
    lock = (tree / "uv.lock").read_text() if (tree / "uv.lock").exists() else ""
    secrets = [modal.Secret.from_name("github")] if needs_github(lock) else []
    image = modal.Image.from_registry(CUDA_IMAGE, add_python=PYTHON).apt_install("git")
    if secrets:
        image = image.run_commands(GIT_AUTH).run_commands(TOKEN_CHECK, secrets=secrets)
    return (image.uv_sync(str(tree), groups=groups, frozen=True, secrets=secrets)
            .env({"HF_HOME": "/cache/hf", "RUNS_DIR": "/runs", "GPU_RUN_COMMIT": commit, "PYTHONPATH": "/repo/src:/repo",
                  "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "VLLM_NO_USAGE_STATS": "1",
                  "CUDA_HOME": "/usr/local/cuda"})
            .add_local_dir(str(tree), "/repo"))


def needs_github(lock: str) -> bool:
    """Whether a uv.lock has git sources on github.com (`source = { git = "https://github.com/..." }`)."""
    return re.search(r'git = "https://github\.com/', lock) is not None


def _https(url: str) -> str:
    """GitHub remote as an https URL (git@github.com:o/r.git -> https://github.com/o/r.git)."""
    return re.sub(r"^git@github\.com:", "https://github.com/", url)


def _git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="gpu-run", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="backend", required=True)
    for name, gpu, names in (("modal", "L40S", "Modal names, e.g. L40S,A100-80GB"),
                             ("runpod", "NVIDIA A40,NVIDIA L40S", 'RunPod ids, e.g. "NVIDIA A40,NVIDIA L4"')):
        m = sub.add_parser(name, help=f"run on {name}")
        m.add_argument("--gpu", default=gpu, help=f"GPU type, or a comma list tried in order ({names})")
        m.add_argument("--hours", type=float, default=6.0, help="timeout")
        m.add_argument("--group", action="append", default=[], help="extra uv dependency group (repeatable)")
        m.add_argument("--detach", action="store_true", help="keep running if this process exits")
        if name == "runpod":
            m.add_argument("--image", help="container image whose own Python environment runs CMD, skipping uv and "
                                           "the locked environment (e.g. vllm/vllm-openai:v0.32.0)")
            m.add_argument("--reap", action="store_true", help="delete finished gpu-run pods and exit")
            m.add_argument("--fetch", metavar="RUN", help="download /runs/RUN of the volume to --to/RUN and exit")
            m.add_argument("--to", default="runs", help="local directory for --fetch (default: runs)")
        m.add_argument("cmd", nargs=argparse.REMAINDER, help="-- CMD ...")
    args = p.parse_args()
    args.cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    return args

"""RunPod backend of gpu-run: one Secure Cloud on-demand pod per run, deleted when the command ends.

    runpod_run(job) -> None          run job.cmd on the first placeable GPU type in job.gpus, streaming its output;
                                     raises SystemExit if it fails. Bills the RunPod balance while the pod exists.
    reap() -> list[str]              delete finished pods of gpu-run (named PREFIX...) that detached runs left behind
    fetch(project, path, dest) -> Path   download /runs/<path> of the volume into dest/<name of path>, via a CPU pod
    start_script(job, ...) -> str    the bash program the pod runs

The pod clones the project's pushed HEAD from GitHub (token: RunPod secret `github_token`, also used for private
dependencies), installs uv and the locked environment, and runs the command under `timeout`. With `Job.image` (e.g.
"vllm/vllm-openai:v0.32.0") the pod starts from that image instead and runs the command in the image's own Python
environment, skipping uv and the locked environment: for jobs whose dependencies the image already has. The global volume
`gpu-infer` (any data center) is mounted at /vol and /vol/runs/<project> is linked at /runs, so outputs persist and
scripts can resume. The Hugging Face cache (HF_HOME=/root/hf) is on the container disk: on the volume, an S3-backed
FUSE mount (geesefs), a freshly downloaded config.json read back empty. When the command ends the pod records its
exit code in /runs/.gpu-run/<pod>.exit, prints SENTINEL, and deletes itself with the pod-scoped RUNPOD_API_KEY RunPod
injects (stopping itself if that fails) after GRACE_S, so the log stream delivers its tail first; without `detach`
this process deletes it as soon as it reads SENTINEL, and on any exit. RunPod restarts
exited containers instead of marking them EXITED, so the script never exits (see start_script). GPU names are RunPod
ids (e.g. "NVIDIA A40"). Needs RUNPOD_API_KEY.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import secrets
import shlex
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

API = "https://api.runpod.io/v2"
IMAGE = "nvidia/cuda:13.0.2-devel-ubuntu24.04"
MIN_CUDA = "13.0"  # the image's toolkit; also what vLLM 0.30/0.32 wheels need
UV_VERSION = "0.9.5"
VOLUME = "gpu-infer"
PREFIX = "gpu-run-"
SENTINEL = "gpu-run: exit "
DISK_GB = 80  # container disk: uv cache and venv (vLLM + torch ~ 15 GB) and the Hugging Face cache
FINISHED = {"EXITED", "ERROR", "TERMINATED"}
POLL_S = 60  # status recheck interval while following a log stream; also the stream read timeout
GRACE_S = 90  # a pod waits this long after its sentinel before deleting itself: RunPod's log stream lags its pod
FETCH_CPU = {"id": "cpu3c", "vcpuCount": 2}  # cheapest Secure CPU flavor ($0.03/vCPU-h, 2026-11)
FETCH_IMAGE = "python:3.12-slim"
FETCH_PORT = 8000
FETCH_WAIT_S = 900  # how long fetch waits for the archive to be served


@dataclass
class Job:
    """What gpu-run runs: `cmd` in a clean checkout of `commit` of `repo` (an https GitHub URL)."""
    project: str
    repo: str
    commit: str
    cmd: list[str]
    gpus: list[str]
    hours: float
    groups: list[str]
    detach: bool
    image: str | None = None  # RunPod: a container image whose own Python environment runs `cmd` (no uv sync)


def runpod_run(job: Job) -> None:
    api = _Api(_key())
    volume = _volume(api)
    pod = _create(api, job, volume)
    print(f"gpu-run: pod {pod['id']} ({json.dumps(pod.get('gpu'))}, cost {pod.get('cost')} $/h)", flush=True)
    code = None
    try:
        code = _follow(api, pod["id"], deadline=time.time() + job.hours * 3600 + 1800)
    finally:
        if not job.detach:
            _delete(api, pod["id"])
    if code != 0:
        raise SystemExit(f"gpu-run: command failed (exit {code})")


def reap() -> list[str]:
    """Delete gpu-run pods (name starts with PREFIX) that are stopped or whose log shows the command ended; returns
    their ids. (A finished pod deletes itself; this catches ones whose self-delete failed.)"""
    api = _Api(_key())
    ours = [p for p in _list_pods(api) if p.get("name", "").startswith(PREFIX)]
    gone = [p["id"] for p in ours if p.get("status") in FINISHED or _finished(api, p["id"])]
    for pod_id in gone:
        _delete(api, pod_id)
    return gone


def fetch(project: str, path: str, dest: Path) -> Path:
    """Copy the run directory or file /runs/<project>/<path> of the global volume to dest/<basename> (replacing
    nothing: raises if it exists) and return that path. A 2-vCPU CPU pod (~$0.06/h, deleted on any exit) tars a
    copy of it (the geesefs mount changes mtimes under tar) and serves the archive and its sha256 over RunPod's HTTPS
    proxy under a random path; the download is verified before extraction. The pod deletes itself after
    FETCH_WAIT_S."""
    target = dest / PurePosixPath(path).name
    if target.exists():
        raise SystemExit(f"gpu-run: {target} exists")
    api = _Api(_key())
    token = secrets.token_urlsafe(24)
    pod = _create_fetch(api, project, path, token, _volume(api))
    print(f"gpu-run: fetch pod {pod['id']} (cpu {FETCH_CPU['id']}, cost {pod.get('cost')} $/h)", flush=True)
    try:
        base = f"https://{pod['id']}-{FETCH_PORT}.proxy.runpod.net/{token}"
        sha = _wait_text(f"{base}/out.sha256", time.time() + FETCH_WAIT_S).split()[0]
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "out.tgz"
            _download(f"{base}/out.tgz", archive)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != sha:
                raise SystemExit("gpu-run: fetched archive fails its sha256")
            dest.mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive) as tar:
                tar.extractall(Path(tmp) / "x", filter="data")
            shutil.move(Path(tmp) / "x" / PurePosixPath(path).name, target)
    finally:
        _delete(api, pod["id"])
    return target


def start_script(job: Job, timeout_s: int) -> str:
    """RunPod restarts a container that exits (pods never reach EXITED by themselves), so the script never exits:
    it records the exit code on the volume, deletes its pod (or stops it if that fails) and sleeps. A restart after
    the command finished only repeats that; a restart mid-run (host or container failure) reruns the command."""
    groups = " ".join(f"--group {shlex.quote(g)}" for g in job.groups)
    if job.image:  # the image supplies the environment: no uv, no locked environment
        setup, run = "", shlex.join(job.cmd)
    else:
        setup = (f"curl -LsSf https://astral.sh/uv/{UV_VERSION}/install.sh | env UV_INSTALL_DIR=/usr/local/bin "
                 f"INSTALLER_NO_MODIFY_PATH=1 sh > /dev/null\ncd /repo && uv sync --frozen {groups}")
        run = f"uv run --frozen --no-sync {shlex.join(job.cmd)}"
    done = f"/vol/runs/{job.project}/.gpu-run/$RUNPOD_POD_ID.exit"
    return f"""set -uo pipefail
export DEBIAN_FRONTEND=noninteractive
bye() {{
  sync
  sleep {GRACE_S}
  apt_curl
  s=$(curl -s -o /dev/null -w '%{{http_code}}' -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" "{API}/pods/$RUNPOD_POD_ID")
  case "$s" in 2*|404) ;; *) echo "gpu-run: self-delete failed ($s); stopping"
    curl -s -o /dev/null -X POST -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" \\
      -d '{{"action":"stop"}}' "{API}/pods/$RUNPOD_POD_ID/action";; esac
  exec sleep infinity
}}
apt_curl() {{ command -v curl > /dev/null || {{ apt-get update -qq && apt-get install -y -qq curl ca-certificates; }} > /dev/null; }}
if [ -f "{done}" ]; then echo "{SENTINEL}$(cat "{done}")"; bye; fi
finish() {{
  code=$?
  set +e
  mkdir -p "$(dirname "{done}")" && echo "$code" > "{done}"
  echo "{SENTINEL}$code"
  bye
}}
trap finish EXIT
set -e
apt-get update -qq && apt-get install -y -qq git curl ca-certificates > /dev/null
git config --global credential.https://github.com.helper '!f() {{ echo username=x-access-token; echo "password=$GITHUB_TOKEN"; }}; f'
git clone -q {shlex.quote(job.repo)} /repo && git -C /repo checkout -q {job.commit}
mkdir -p /vol/runs/{job.project} && ln -sfn /vol/runs/{job.project} /runs
{setup}
cd /repo
echo "gpu-run: commit {job.commit}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
timeout --signal=TERM --kill-after=60 {timeout_s} {run}
"""


class _Api:
    def __init__(self, key: str):
        self.key = key

    def call(self, method: str, path: str, body: dict | None = None, stream: bool = False):
        """JSON request; returns (status, parsed body) or, with `stream`, the open response. Retries 429 and 5xx."""
        for attempt in range(6):
            req = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode() if body else None,
                                         headers={"Authorization": f"Bearer {self.key}",
                                                  "Content-Type": "application/json"})
            try:
                resp = urllib.request.urlopen(req, timeout=POLL_S if stream else 60)
                if stream:
                    return resp
                raw = resp.read()
                return resp.status, json.loads(raw) if raw else None
            except urllib.error.HTTPError as e:
                if stream and not (e.code == 429 or e.code >= 500):
                    raise ConnectionError(f"RunPod {method} {path}: {e.code}") from e
                if e.code == 429 or e.code >= 500:
                    time.sleep(float(e.headers.get("Retry-After") or 2 ** attempt))
                    continue
                raw = e.read()
                try:
                    return e.code, json.loads(raw)
                except ValueError:
                    return e.code, raw.decode(errors="replace")
        raise RuntimeError(f"RunPod {method} {path}: still failing after retries")


def _key() -> str:
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        raise SystemExit("gpu-run runpod: set RUNPOD_API_KEY (RunPod console → Settings → API Keys)")
    return key


def _volume(api: _Api) -> str:
    """Id of the global volume VOLUME, created on first use."""
    status, body = api.call("GET", "/global-volumes")
    _ok(status, body, "list global volumes")
    for v in body["globalVolumes"]:
        if v["name"] == VOLUME:
            return v["id"]
    status, body = api.call("POST", "/global-volumes", {"name": VOLUME})
    _ok(status, body, "create global volume")
    return body["id"]


def _create(api: _Api, job: Job, volume: str) -> dict:
    """Create the pod on the first GPU type RunPod can place (it does not fall back across types itself)."""
    timeout_s = int(job.hours * 3600)
    env = {"GITHUB_TOKEN": "{{ RUNPOD_SECRET_github_token }}", "HF_HOME": "/root/hf", "RUNS_DIR": "/runs",
           "GPU_RUN_COMMIT": job.commit, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
           "VLLM_NO_USAGE_STATS": "1", "CUDA_HOME": "/usr/local/cuda", "UV_LINK_MODE": "copy"}
    errors = []
    for gpu in job.gpus:
        body = {"name": f"{PREFIX}{job.project}-{job.commit[:8]}", "image": job.image or IMAGE, "cloud": "SECURE",
                "gpu": {"id": gpu, "count": 1, "minCudaVersion": MIN_CUDA}, "disk": DISK_GB, "env": env,
                "mounts": {"global": [{"volumeId": volume, "path": "/vol"}]},
                "cmd": ["bash", "-c", start_script(job, timeout_s)]}
        if job.image:  # its ENTRYPOINT (e.g. `vllm serve`) would take the script as arguments
            body |= {"entrypoint": ["bash", "-c"], "cmd": body["cmd"][2:]}
        status, resp = api.call("POST", "/pods", body)
        if status == 201:
            return resp
        if status == 402:
            raise SystemExit(f"gpu-run runpod: insufficient balance ({resp})")
        if status in (400, 403):
            errors.append(f"{gpu}: {status} {resp}")
            continue
        _ok(status, resp, f"create pod on {gpu}")
    raise SystemExit("gpu-run runpod: no GPU type could be placed:\n  " + "\n  ".join(errors))


def _create_fetch(api: _Api, project: str, path: str, token: str, volume: str) -> dict:
    """The CPU pod of `fetch`: copies and tars the path, then serves /srv (an empty index hides the token) until
    FETCH_WAIT_S, then deletes itself."""
    src = shlex.quote(f"/vol/runs/{project}/{path.strip('/')}")
    name = shlex.quote(PurePosixPath(path).name)
    script = f"""set -euo pipefail
d=/srv/$FETCH_TOKEN; mkdir -p "$d" /tmp/x && touch /srv/index.html
cp -a {src} /tmp/x/{name}
tar czf "$d/out.tgz" -C /tmp/x {name}
sha256sum "$d/out.tgz" > "$d/out.part" && mv "$d/out.part" "$d/out.sha256"
timeout {FETCH_WAIT_S} python -m http.server {FETCH_PORT} -d /srv > /dev/null 2>&1 || true
python -c "import os,urllib.request as u; u.urlopen(u.Request('{API}/pods/'+os.environ['RUNPOD_POD_ID'], method='DELETE', headers={{'Authorization': 'Bearer '+os.environ['RUNPOD_API_KEY']}}))"
sleep infinity
"""
    body = {"name": f"{PREFIX}{project}-fetch", "image": FETCH_IMAGE, "cloud": "SECURE", "cpu": FETCH_CPU, "disk": 20,
            "env": {"FETCH_TOKEN": token}, "ports": [f"{FETCH_PORT}/http"],
            "mounts": {"global": [{"volumeId": volume, "path": "/vol"}]}, "cmd": ["bash", "-c", script]}
    status, resp = api.call("POST", "/pods", body)
    _ok(status, resp, "create fetch pod")
    return resp


def _wait_text(url: str, deadline: float) -> str:
    """GET `url` until it answers 200 (the proxy answers 404/502 while the pod starts); its body as text."""
    while time.time() < deadline:
        try:
            with _get(url, 30) as resp:
                return resp.read().decode()
        except (urllib.error.URLError, OSError, http.client.HTTPException):
            time.sleep(10)
    raise SystemExit(f"gpu-run: fetch not served within {FETCH_WAIT_S} s")


def _download(url: str, out: Path) -> None:
    with _get(url, 120) as resp, open(out, "wb") as f:
        shutil.copyfileobj(resp, f, 1 << 20)


def _get(url: str, timeout: float):
    """GET through RunPod's proxy, which answers urllib's default User-Agent with 403."""
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "gpu-run"}), timeout=timeout)


def _follow(api: _Api, pod_id: str, deadline: float) -> int | None:
    """Print the pod's container log until SENTINEL; returns the command's exit code (None if the pod ended or the
    deadline passed without one). The log stream stays open after its pod is deleted, so the pod's status is
    rechecked every POLL_S seconds; a dropped stream reconnects from the last event's timestamp."""
    since = None
    while time.time() < deadline:
        state = _status(api, pod_id)
        if state is None:  # deleted (by itself after finishing, or by someone else) before its sentinel was seen
            return None
        if state == "RUNNING":
            checked = time.time()
            try:
                for event in _events(api, pod_id, since):
                    if event:
                        since = event.get("ts", since)
                        line = event.get("line", "")
                        print(line, flush=True)
                        if line.startswith(SENTINEL):
                            return int(line[len(SENTINEL):].strip() or -1)
                    if time.time() - checked > POLL_S:
                        if _status(api, pod_id) != "RUNNING":
                            break
                        checked = time.time()
            except (OSError, http.client.HTTPException):
                pass  # stream dropped or idle: recheck the status and reconnect from `since`
        elif state in FINISHED:
            return None
        time.sleep(10)
    print("gpu-run: local deadline passed", file=sys.stderr)
    return None


def _status(api: _Api, pod_id: str) -> str | None:
    """The pod's status, or None if it no longer exists."""
    status, pod = api.call("GET", f"/pods/{pod_id}")
    if status == 404:
        return None
    return pod.get("status") if status == 200 else "UNKNOWN"


def _events(api: _Api, pod_id: str, since: str | None, tail: int = 5000):
    """Container log events (dicts; None for keepalives and other non-data lines) from `since`, else the last
    `tail` lines, then live. Raises TimeoutError after POLL_S seconds without any line."""
    query = {"source": "container"} | ({"since": since} if since else {"tail": str(tail)})
    with api.call("GET", f"/pods/{pod_id}/logs?{urllib.parse.urlencode(query)}", stream=True) as resp:
        for raw in resp:
            yield _event(raw)


def _finished(api: _Api, pod_id: str) -> bool:
    """Whether the pod's recent log shows SENTINEL (its command ended), reading for at most POLL_S seconds."""
    start = time.time()
    try:
        for event in _events(api, pod_id, None, tail=50):
            if event and event.get("line", "").startswith(SENTINEL):
                return True
            if time.time() - start > POLL_S:
                break
    except (OSError, http.client.HTTPException):
        pass
    return False


def _event(raw: bytes) -> dict | None:
    line = raw.decode(errors="replace").strip()
    if not line.startswith("data:"):
        return None
    try:
        return json.loads(line[5:])
    except ValueError:
        return None


def _list_pods(api: _Api) -> list[dict]:
    status, body = api.call("GET", "/pods")
    _ok(status, body, "list pods")
    return body["pods"] if isinstance(body, dict) else body


def _delete(api: _Api, pod_id: str) -> None:
    """Delete a pod; a 404 means it is already gone."""
    status, body = api.call("DELETE", f"/pods/{pod_id}")
    if status not in (204, 404):
        print(f"gpu-run: could not delete pod {pod_id} ({status} {body}); delete it in the RunPod console",
              file=sys.stderr)
    else:
        print(f"gpu-run: pod {pod_id} deleted", flush=True)


def _ok(status: int, body, what: str) -> None:
    if not 200 <= status < 300:
        raise SystemExit(f"gpu-run runpod: {what} failed: {status} {body}")

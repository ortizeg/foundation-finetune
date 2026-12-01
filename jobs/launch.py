"""Launch one self-sufficient run. A dry run by default: it rents and writes nothing.

    python jobs/launch.py --seed 3                 # dry run: offers, cost, commands
    python jobs/launch.py --seed 3 --smoke --go    # RENTS: 2 epochs, proves the loop
    python jobs/launch.py --seed 3 --go            # RENTS: the full run

``--go`` spends money. It uploads the pinned code and the job spec to GCS, signs one
URL per object, rents the cheapest matching vast.ai offer, and waits for the first
heartbeat (destroying the box if none comes). After that the box needs nothing
from this machine.

Needs for --go: ``gcloud`` signed in, ``vastai`` with an API key, a bucket and a
signing service account (jobs/setup_gcs.sh), the data bundle (jobs/stage_data.py),
and the commit pushed to origin. Settings come from flags or FFM_GCS, FFM_SIGNER,
FFM_GCS_REGION.
"""

from __future__ import annotations

import argparse
import ast
import base64
import gzip
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import box  # noqa: E402
import monitor  # noqa: E402
from stage_data import DEFAULT_NAME  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ONSTART_LIMIT = 4048  # vast.ai's documented limit on the onstart field
MAX_SIGN_SECONDS = 12 * 3600  # gcloud's limit when signing by impersonation
CODE_PATHS = ("common", "models/mmgdino", "jobs")
# object name in the run folder, HTTP verb
OBJECTS = {
    "code": ("code.tar.gz", "GET"),
    "heartbeat": ("heartbeat.json", "PUT"),
    "checkpoint": ("best.tar", "PUT"),
    "run": ("run.tar.gz", "PUT"),
    "done": ("DONE", "PUT"),
    "failed": ("FAILED", "PUT"),
}


class LaunchError(Exception):
    pass


def sh(cmd: list[str]) -> str:
    try:
        done = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=600, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise LaunchError(f"{cmd[0]}: {e}") from e
    if done.returncode:
        raise LaunchError(f"{' '.join(cmd[:4])} failed: {done.stderr.strip()[-600:]}")
    return done.stdout


def vastai() -> list[str]:
    if shutil.which("vastai"):
        return ["vastai"]
    if shutil.which("uvx"):
        return ["uvx", "--from", "vastai", "vastai"]
    raise LaunchError("no vastai CLI (install it, or uv)")


# --- pinned code and onstart -------------------------------------------------------


def resolve_commit(rev: str) -> str:
    return sh(["git", "rev-parse", "--verify", f"{rev}^{{commit}}"]).strip()


def is_pushed(commit: str) -> bool:
    return bool(sh(["git", "branch", "-r", "--contains", commit]).strip())


def pack_code(commit: str, dest: Path) -> str:
    sh(["git", "archive", "--format=tar.gz", "-o", str(dest), commit, "--", *CODE_PATHS])
    return box.sha256(dest)


def at_commit(commit: str, path: str) -> str:
    return sh(["git", "show", f"{commit}:{path}"])


def strip_python(source: str) -> str:
    """Drop docstrings and comments so the script fits in the onstart field."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and body:
            first = body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def strip_shell(source: str) -> str:
    lines = [ln for ln in source.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    return "\n".join(lines)


def boot_script(settings: dict[str, str], destroy_py: str, bootstrap_sh: str) -> str:
    exports = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in settings.items())
    return (
        exports
        + 'W="${FFM_WORKDIR:-/workspace/job}"; mkdir -p "$W"\n'
        + "cat >\"$W/destroy.py\" <<'FFM_EOF'\n"
        + strip_python(destroy_py)
        + "\nFFM_EOF\n"
        + strip_shell(bootstrap_sh)
        + "\n"
    )


def onstart_command(script: str) -> str:
    blob = base64.b64encode(gzip.compress(script.encode(), 9, mtime=0)).decode()
    command = (
        f"echo {blob}|base64 -d|gunzip >/root/ffm_boot.sh;"
        "$(command -v setsid) nohup bash /root/ffm_boot.sh >/dev/null 2>&1 &"
    )
    if len(command) > ONSTART_LIMIT:
        raise LaunchError(f"onstart is {len(command)} characters; vast.ai allows {ONSTART_LIMIT}")
    return command


# --- GCS -------------------------------------------------------------------------


def sign(obj: str, verb: str, seconds: int, signer: str, region: str) -> str:
    cmd = [
        "gcloud", "storage", "sign-url", obj,
        f"--http-verb={verb}",
        f"--duration={seconds}s",
        f"--region={region}",
        f"--impersonate-service-account={signer}",
        "--format=json",
    ]  # fmt: skip
    if verb == "PUT":
        cmd.append(f"--headers=content-type={box.CONTENT_TYPE}")
    reply = json.loads(sh(cmd))
    for row in reply if isinstance(reply, list) else [reply]:
        url = row.get("signed_url")
        if url:
            return str(url)
    raise LaunchError(f"no signed_url in gcloud's reply for {obj}")


def data_sha256(gcs: str, name: str) -> str:
    manifest = json.loads(sh(["gcloud", "storage", "cat", f"{gcs}/data/{name}/manifest.json"]))
    if manifest["splits"]["test"]["annotations"] != 0:
        raise LaunchError("the staged bundle holds test labels")
    return str(manifest["sha256"])


def heartbeat_exists(run_url: str) -> bool:
    try:
        sh(["gcloud", "storage", "cat", f"{run_url}/heartbeat.json"])
    except LaunchError:
        return False
    return True


# --- offers and money ------------------------------------------------------------


def find_offer(job: dict[str, Any], offer_id: int | None) -> dict[str, Any]:
    out = sh(
        [*vastai(), "search", "offers", job["offer_query"], "--storage", str(job["disk_gb"]),
         "-o", "dph", "--raw"]
    )  # fmt: skip
    offers = [o for o in json.loads(out) if o["dph_total"] <= job["max_usd_per_hour"]]
    if offer_id is not None:
        offers = [o for o in offers if o["id"] == offer_id]
    if not offers:
        raise LaunchError(f"no offer at or under ${job['max_usd_per_hour']}/h for: {job['offer_query']}")
    best: dict[str, Any] = min(offers, key=lambda o: o["dph_total"])
    return best


def costs(job: dict[str, Any], mode: str, offer: dict[str, Any]) -> dict[str, float]:
    dph = float(offer["dph_total"])
    traffic = job["download_gb"] * float(offer.get("inet_down_cost") or 0) + job["upload_gb"] * float(
        offer.get("inet_up_cost") or 0
    )
    low, high = job[mode]["expected_minutes"]
    return {
        "low": round(dph * low / 60 + traffic, 2),
        "high": round(dph * high / 60 + traffic, 2),
        "ceiling": round(dph * job[mode]["ttl_minutes"] / 60 + traffic, 2),
    }


# --- the job -----------------------------------------------------------------------


def job_spec(
    job: dict[str, Any], a: argparse.Namespace, commit: str, usd_per_hour: float,
    run_id: str, code_hash: str, data_hash: str, urls: dict[str, str],
) -> dict[str, Any]:  # fmt: skip
    mode = "smoke" if a.smoke else "full"
    m = job[mode]
    return {
        "run_id": run_id,
        "slug": job["slug"],
        "arm": job["arm"],
        "seed": a.seed,
        "mode": mode,
        "commit": commit,
        "code_sha256": code_hash,
        "data_sha256": data_hash,
        "image": job["image"],
        "train_args": job["train_args"] + m.get("train_args", []),
        "deps": job["deps"],
        "ttl_seconds": m["ttl_minutes"] * 60,
        "reserve_seconds": m["reserve_minutes"] * 60,
        "heartbeat_seconds": job["heartbeat_seconds"],
        "usd_per_hour": round(usd_per_hour, 4),
        "urls": urls,
    }


def create_command(job: dict[str, Any], offer_id: int, label: str, onstart: str, spec_url: str) -> list[str]:
    return [
        *vastai(), "create", "instance", str(offer_id),
        "--image", job["image"],
        "--disk", str(job["disk_gb"]),
        "--ssh", "--direct", "--cancel-unavail",
        "--label", label,
        "--env", f"-e FFM_SPEC_URL={spec_url}",  # too long to share the onstart field
        "--onstart-cmd", onstart,
        "--raw",
    ]  # fmt: skip


def instances_labelled(label: str) -> list[int]:
    rows = json.loads(sh([*vastai(), "show", "instances", "--raw"]))
    return [int(r["id"]) for r in rows if r.get("label") == label]


def destroy_instance(instance: int) -> None:
    sh([*vastai(), "destroy", "instance", str(instance), "-y"])


def rent(command: list[str], label: str) -> int:
    """Create the instance. An unreadable reply must not leave a box nobody knows about."""
    try:
        reply = json.loads(sh(command))
        if reply.get("success"):
            return int(reply["new_contract"])
        problem = f"vast.ai refused: {reply}"
    except (LaunchError, ValueError, KeyError, AttributeError) as e:
        problem = f"no usable reply from vast.ai ({type(e).__name__})"
    # No other instance had this label before the call (checked), so any now is ours.
    try:
        strays = instances_labelled(label)
        for instance in strays:
            destroy_instance(instance)
    except (LaunchError, ValueError) as e:
        raise LaunchError(f"{problem}; CHECK `vastai show instances` for {label}: {e}") from e
    raise LaunchError(problem + (f"; destroyed {strays}" if strays else "; nothing was left running"))


def wait_for_boot(instance: int, run_url: str, minutes: float) -> None:
    """The one thing this machine still does: no first heartbeat in time, no box."""
    end = time.time() + minutes * 60
    pause = float(os.environ.get("FFM_POLL_SECONDS", "30"))
    try:
        while time.time() < end:
            if heartbeat_exists(run_url):
                return
            time.sleep(pause)
    except BaseException:
        print(f"interrupted before the first heartbeat; destroying instance {instance}")
        destroy_instance(instance)
        raise
    destroy_instance(instance)
    raise LaunchError(f"no heartbeat in {minutes:.0f} min; destroyed instance {instance}")


def launch(a: argparse.Namespace) -> None:
    commit = resolve_commit(a.commit)
    job = json.loads(at_commit(commit, a.job))
    mode = "smoke" if a.smoke else "full"
    name = f"{job['slug']}-{job['arm']}-s{a.seed}" + ("-smoke" if a.smoke else "")
    run_id = f"{name}-{commit[:7]}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    label = f"ffm-job-{name}"
    gcs = (a.gcs or "gs://BUCKET").rstrip("/")
    run_url = f"{gcs}/runs/{run_id}"
    pushed = is_pushed(commit)

    if a.go:
        if not (a.gcs and a.signer):
            raise LaunchError("--go needs --gcs (FFM_GCS) and --signer (FFM_SIGNER)")
        if not pushed:
            raise LaunchError(f"commit {commit[:7]} is not on origin; push it first")
        if not shutil.which("gcloud"):
            raise LaunchError("gcloud is not installed")
        running = instances_labelled(label)
        if running:
            raise LaunchError(f"{label} is already running as instance {running}")

    offer = find_offer(job, a.offer)
    money = costs(job, mode, offer)
    ttl = job[mode]["ttl_minutes"] * 60
    seconds = min(ttl + 3600, MAX_SIGN_SECONDS)
    if ttl >= MAX_SIGN_SECONDS:
        raise LaunchError("the TTL must be shorter than the 12 h a signed URL can live")
    print(
        f"run     {run_id}\ncommit  {commit}{'' if pushed else '   (NOT PUSHED: --go would refuse)'}\n"
        f"offer   {offer['id']}  {offer.get('gpu_name')}  ${offer['dph_total']:.3f}/h  "
        f"{offer.get('geolocation')}\n"
        f"cost    expected ${money['low']:.2f}-{money['high']:.2f}, ceiling ${money['ceiling']:.2f} "
        f"at the {ttl / 3600:g} h hard stop"
    )

    with tempfile.TemporaryDirectory() as tmp:
        code = Path(tmp) / "code.tar.gz"
        code_hash = pack_code(commit, code)
        if a.go:
            data_hash = data_sha256(gcs, a.data)
            sh(["gcloud", "storage", "cp", str(code), f"{run_url}/code.tar.gz"])
            urls = {
                k: sign(f"{run_url}/{obj}", verb, seconds, a.signer, a.region)
                for k, (obj, verb) in OBJECTS.items()
            }
            urls["data"] = sign(f"{gcs}/data/{a.data}/data.tar.gz", "GET", seconds, a.signer, a.region)
        else:
            data_hash = "<from the data manifest>"
            urls = {k: f"<signed {verb} {obj}>" for k, (obj, verb) in OBJECTS.items()}
            urls["data"] = "<signed GET data.tar.gz>"
        spec = job_spec(job, a, commit, offer["dph_total"], run_id, code_hash, data_hash, urls)
        spec_file = Path(tmp) / "job.json"
        spec_file.write_text(json.dumps(spec, indent=1))
        if a.go:
            sh(["gcloud", "storage", "cp", str(spec_file), f"{run_url}/job.json"])
            spec_url = sign(f"{run_url}/job.json", "GET", seconds, a.signer, a.region)
        else:
            spec_url = "<signed GET job.json>"

        settings = {"FFM_PROVIDER": "vast", "FFM_TTL_SECONDS": str(ttl)}
        script = boot_script(
            settings, at_commit(commit, "jobs/destroy.py"), at_commit(commit, "jobs/bootstrap.sh")
        )
        onstart = onstart_command(script)

    command = create_command(job, offer["id"], label, onstart, spec_url)
    if not a.go:
        shown = [f"<{len(onstart)} chars of {ONSTART_LIMIT}>" if c == onstart else c for c in command]
        print(
            f"code    {code_hash[:12]}  ({', '.join(CODE_PATHS)})\n"
            f"\nDRY RUN: nothing uploaded, nothing rented. With --go this would:\n"
            f"  1. read {gcs}/data/{a.data}/manifest.json (test labels must be absent)\n"
            f"  2. upload code.tar.gz and job.json to {run_url}/\n"
            f"  3. sign {len(OBJECTS) + 2} URLs, valid {seconds / 3600:g} h\n"
            f"  4. {shlex.join(shown)}\n"
            f"  5. wait {a.boot_wait_min:g} min for the first heartbeat, else destroy the box\n"
            f"job spec: {json.dumps({k: v for k, v in spec.items() if k != 'urls'})}"
        )
        return

    instance = rent(command, label)
    try:
        monitor.record(instance, ttl)
    except OSError as e:  # never abandon a rented box over a log line
        print(f"could not record instance {instance} for the monitor ({e}): expect an alert about it")
    print(f"rented instance {instance} ({label}); waiting for its first heartbeat")
    wait_for_boot(instance, run_url, a.boot_wait_min)
    print(
        f"the box is on its own; this machine can be switched off.\n"
        f"watch   gcloud storage cat {run_url}/heartbeat.json\n"
        f"result  gcloud storage ls {run_url}/\n"
        f"kill    vastai destroy instance {instance} -y"
    )


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default="jobs/mmgdino_peft.json", help="job file, read at the commit")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument(
        "--smoke", action="store_true", help="2 epochs and a 1 h TTL; every step runs, nothing to score"
    )
    ap.add_argument("--go", action="store_true", help="SPENDS MONEY: upload and rent")
    ap.add_argument("--offer", type=int, help="a specific offer id (default: cheapest match)")
    ap.add_argument("--gcs", default=os.environ.get("FFM_GCS"), help="gs://bucket[/prefix]")
    ap.add_argument("--signer", default=os.environ.get("FFM_SIGNER"), help="service account email")
    ap.add_argument("--region", default=os.environ.get("FFM_GCS_REGION", "us-central1"))
    ap.add_argument("--data", default=DEFAULT_NAME)
    ap.add_argument("--boot-wait-min", type=float, default=25)
    return ap


def main(argv: list[str] | None = None) -> int:
    try:
        launch(parser().parse_args(argv))
    except LaunchError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

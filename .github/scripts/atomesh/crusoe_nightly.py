#!/usr/bin/env python3
"""Run ATOMesh accuracy cells on Crusoe from a host outside the cluster.

    crusoe_nightly.py [--case NAME[,NAME...]] [--dry-run] [--collect JOB LOG_ROOT]

Crusoe's login nodes take only interactive ssh sessions, so every step feeds a
script to one. A run brings this branch's checkout on Crusoe up to date, pins
the newest ATOM image, and then, cell by cell, waits until the user's Spur jobs
leave room in the node budget, submits the cell with crusoe_submit.sh (which
returns once the job is queued), polls the scheduler until the job ends and
scores its gsm8k result against the cell's threshold. Results go to
<runs>/<IST date>/summary.md and result.json. --dry-run stops before submitting;
--collect scores a job that already ran.

Environment (defaults in parentheses):
  ATOMESH_HOST         the login node (USER@crs-spur.crusoe.amd.com)
  ATOMESH_SSH_KEY      ssh identity (~/.ssh/id_ed25519)
  ATOMESH_REMOTE_REPO  this branch's checkout on Crusoe (/shared_nfs/USER/atomesh/ATOM)
  ATOMESH_REPO_URL     where to clone it from (https://github.com/lcskrishna/ATOM.git)
  ATOMESH_BRANCH       the branch (csrikris-crusoe)
  ATOMESH_RUNS         local results directory (~/work/dist-inf-work/runs/atomesh)
  ATOMESH_MAX_NODES    node budget across all the user's Spur jobs (3)
  ATOMESH_SLURM_ACCOUNT, ATOMESH_SLURM_PARTITION, ATOMESH_SLURM_QOS,
  ATOMESH_LOG_ROOT, ATOMESH_MODEL_ROOT, ATOMESH_SLURM_EXCLUDE: for crusoe_submit.sh
"""
import argparse
import base64
import fcntl
import getpass
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
HOST = os.environ.get("ATOMESH_HOST") or f"{getpass.getuser()}@crs-spur.crusoe.amd.com"
SPUR_USER = HOST.rpartition("@")[0] or getpass.getuser()
SSH_KEY = os.path.expanduser(os.environ.get("ATOMESH_SSH_KEY", "~/.ssh/id_ed25519"))
REMOTE_REPO = os.environ.get("ATOMESH_REMOTE_REPO") or f"/shared_nfs/{SPUR_USER}/atomesh/ATOM"
REPO_URL = os.environ.get("ATOMESH_REPO_URL", "https://github.com/lcskrishna/ATOM.git")
BRANCH = os.environ.get("ATOMESH_BRANCH", "csrikris-crusoe")
RUNS = Path(os.path.expanduser(os.environ.get("ATOMESH_RUNS", "~/work/dist-inf-work/runs/atomesh")))
MAX_NODES = int(os.environ.get("ATOMESH_MAX_NODES", "3"))
SUBMIT_ENV = {k: os.environ.get(k, v) for k, v in {
    "ATOMESH_SLURM_ACCOUNT": "amd-aifw-di",
    "ATOMESH_SLURM_PARTITION": "amd-aig-sw-shared",
    "ATOMESH_SLURM_QOS": "amd-aifw-di-qos",
    "ATOMESH_LOG_ROOT": f"/shared_nfs/{SPUR_USER}/atomesh_logs",
    "ATOMESH_MODEL_ROOT": f"/shared_nfs/{SPUR_USER}/atomesh_models",
    "ATOMESH_SLURM_EXCLUDE": "",
}.items()}
IMAGE_REPO = "rocm/atom-dev"
POLL_S = 120
BUDGET_TIMEOUT_S = 6 * 3600
JOB_TIMEOUT_S = 4 * 3600

# Cells run by default, as named in models_atomesh.yaml, with the nodes each
# takes, its pass threshold and the env it needs on Crusoe.
CELLS = {
    "kimi-k3-mxfp4-1p1d-tp8-moriio-gsm8k": {
        "model": "Kimi-K3-MXFP4", "nodes": 2, "metric": "exact_match,flexible-extract", "threshold": 0.90,
        # MoRI IO pins the whole KV cache, and amdgpu on these nodes counts that
        # VRAM twice: sized from the case's 0.90, the GPUs run out on the first
        # transfers.
        "env": {"ATOMESH_ENV_MEM_FRACTION": "0.82"},
    },
    "kimi-k3-mxfp4-2p2d-dpa16-ep16-ll-moriio-gsm8k": {
        "model": "Kimi-K3-MXFP4", "nodes": 4, "metric": "exact_match,flexible-extract", "threshold": 0.90,
        # At the case's 0.70 the per-request state cache doesn't fit in the KV
        # budget; past about 0.78 the pinned memory counted twice runs the GPUs out.
        "env": {"ATOMESH_ENV_MEM_FRACTION": "0.75"},
    },
}


def say(msg):
    print(f"{datetime.now(IST):%F %T} atomesh: {msg}", flush=True)


def ssh(body, timeout=300):
    """Run body with bash in an interactive session on the login node; its output, or None."""
    b64 = base64.b64encode(body.encode()).decode()
    tmp = f"{SUBMIT_ENV['ATOMESH_LOG_ROOT']}/tmp"
    script = ("stty -echo; export TERM=dumb PAGER=cat PS1= PS2=; unset PROMPT_COMMAND\n"
              # Past 64 KiB bash spools a heredoc to TMPDIR; the login node's disk can be full.
              f"mkdir -p {tmp} 2>/dev/null && export TMPDIR={tmp}\n"
              "echo; echo \"@@BEG\"\"IN\"; bash -c \"$(base64 -d <<'@@B64'\n"
              + "".join(b64[i:i + 76] + "\n" for i in range(0, len(b64), 76))
              + "@@B64\n)\" < /dev/null; echo; echo \"@@EN\"\"D\"; exit\n")
    argv = ["ssh", "-tt", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
            "-i", SSH_KEY, "-o", "IdentitiesOnly=yes", HOST]
    try:
        p = subprocess.run(argv, input=script.encode(), capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    out = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", p.stdout.decode(errors="replace").replace("\r", ""))
    m = re.search(r"@@BEGIN\n(.*)@@END", out, re.S)
    return m.group(1) if m else None


def queued_jobs():
    """{job id: nodes} for the user's Spur jobs, running or pending; None if squeue failed."""
    out = ssh(f"echo MX_SQ_BEGIN; timeout 30 squeue -u {SPUR_USER} -h -o '%i %D'; echo \"MX_SQ_END rc=$?\"\n")
    m = re.search(r"MX_SQ_BEGIN\n(.*?)MX_SQ_END rc=(\d+)", out or "", re.S)
    if not m or m.group(2) != "0":
        return None
    return {f[0]: int(f[1]) for f in (line.split() for line in m.group(1).splitlines()) if len(f) == 2 and f[1].isdigit()}


def wait_for_room(nodes):
    """Until the cell fits in the budget, or, for one bigger than the budget, until the user holds no nodes."""
    deadline, last = time.time() + BUDGET_TIMEOUT_S, None
    while time.time() < deadline:
        jobs = queued_jobs()
        held = None if jobs is None else sum(jobs.values())
        if held is not None and (held + nodes <= MAX_NODES or (nodes > MAX_NODES and held == 0)):
            return True
        if held != last:
            say(f"waiting: your Spur jobs hold {'?' if held is None else held} node(s); the cell needs {nodes} of {MAX_NODES}")
            last = held
        time.sleep(POLL_S)
    return False


def stage():
    """Bring the checkout on Crusoe up to the branch; its commit, or None."""
    out = ssh(f"[ -d {REMOTE_REPO}/.git ] || git clone -q --depth 1 -b {BRANCH} {REPO_URL} {REMOTE_REPO}\n"
              f"git -C {REMOTE_REPO} fetch -q --depth 1 origin {BRANCH} && git -C {REMOTE_REPO} reset -q --hard FETCH_HEAD"
              f" && echo \"MX_COMMIT $(git -C {REMOTE_REPO} log -1 --format='%h %s')\"\n", timeout=600)
    m = re.search(r"MX_COMMIT (.+)", out or "")
    return m.group(1).strip() if m else None


def newest_image():
    """IMAGE_REPO:latest pinned to its digest, or the tag itself if Docker Hub doesn't answer."""
    try:
        with urllib.request.urlopen(f"https://hub.docker.com/v2/repositories/{IMAGE_REPO}/tags/latest", timeout=30) as r:
            return f"{IMAGE_REPO}@{json.load(r)['digest']}"
    except Exception as e:
        say(f"WARN: could not resolve {IMAGE_REPO}:latest ({e}); submitting the tag")
        return f"{IMAGE_REPO}:latest"


def submit(case, cell, image):
    """The job id and log root of the submitted cell, or (None, the submit output's tail)."""
    env = {**SUBMIT_ENV, **cell["env"], "ATOMESH_IMAGE": image}
    out = ssh(f"cd {REMOTE_REPO} && " + " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items() if v)
              + f" bash .github/scripts/atomesh/crusoe_submit.sh --suite accuracy --model {cell['model']}"
              f" --case {case} 2>&1 | tail -n 40\n", timeout=600)
    m = re.search(r"detached: Slurm job (\d+) runs on; logs in (\S+) ===", out or "")
    if m:
        return m.group(1), m.group(2)
    return None, " / ".join(line.strip() for line in (out or "ssh failed").splitlines()[-3:] if line.strip())


def wait_for_job(job):
    """True once the job leaves the queue; past JOB_TIMEOUT_S it is cancelled and this is False."""
    deadline = time.time() + JOB_TIMEOUT_S
    while time.time() < deadline:
        jobs = queued_jobs()
        if jobs is not None and job not in jobs:
            return True
        time.sleep(POLL_S)
    ssh(f"scancel {job}\n", timeout=60)
    return False


def collect(job, log_root, cell):
    out = ssh(f"sacct -j {job} -n --format=State%20,ExitCode 2>/dev/null | head -n 1 | sed 's/^/MX_STATE /'\n"
              f"grep -rhoE '\"exact_match,(strict-match|flexible-extract)\": [0-9.]+' {log_root}/slurm_job-{job}/eval_results"
              " 2>/dev/null | sed 's/^/MX_SCORE /'\n") or ""
    m = re.search(r"MX_STATE\s+(\S+)\s+(\S+)", out)
    scores = {k: float(v) for k, v in re.findall(r'MX_SCORE "([^"]+)": ([0-9.]+)', out)}
    result = {"job": job, "log_root": log_root, "state": m.group(1) if m else "unknown",
              "exit_code": m.group(2) if m else "-", "scores": scores}
    score = scores.get(cell["metric"])
    result["verdict"] = "PASS" if score is not None and score >= cell["threshold"] else "FAIL"
    if score is None:
        result["note"] = f"no gsm8k score; scheduler state {result['state']} {result['exit_code']}"
    elif score < cell["threshold"]:
        result["note"] = f"{cell['metric']} {score:.4f} below {cell['threshold']}"
    return result


def write_summary(out_dir, started, commit, image, results):
    (out_dir / "result.json").write_text(json.dumps(
        {"started": started, "commit": commit, "image": image, "cells": results}, indent=1) + "\n")
    rows = ["| Cell | Job | Result | gsm8k strict / flexible | Note |", "|---|---|---|---|---|"]
    for r in results:
        s = r.get("scores", {})
        score = " / ".join(f"{s[k]:.4f}" if k in s else "-"
                           for k in ("exact_match,strict-match", "exact_match,flexible-extract"))
        rows.append(f"| {r['case']} | {r.get('job') or '-'} | {r['verdict']} | {score} | {r.get('note', '')} |")
    logs = [f"- {r['case']}: `{r['log_root']}/slurm_job-{r['job']}`" for r in results if r.get("job")]
    (out_dir / "summary.md").write_text("\n".join(
        [f"# ATOMesh on Crusoe, run {out_dir.name}", "",
         f"- Started {started} IST; updated {datetime.now(IST):%H:%M} IST.",
         f"- Code: `{commit}` on {BRANCH}; image `{image}`.", "", *rows, "", "Logs on Crusoe:", *logs, ""]))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--case", default=",".join(CELLS), help="cells to run, comma-separated")
    p.add_argument("--dry-run", action="store_true", help="stage and pin the image, but submit nothing")
    p.add_argument("--collect", nargs=2, metavar=("JOB", "LOG_ROOT"), help="score a job that already ran")
    args = p.parse_args()
    cases = [c for c in args.case.split(",") if c]
    unknown = [c for c in cases if c not in CELLS]
    if unknown:
        p.error(f"unknown cell(s) {','.join(unknown)}; known: {','.join(CELLS)}")
    if args.collect:
        print(json.dumps(collect(*args.collect, CELLS[cases[0]]), indent=1))
        return 0

    RUNS.mkdir(parents=True, exist_ok=True)
    lock = open(RUNS / "nightly.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        say(f"another run holds {RUNS / 'nightly.lock'}; exiting")
        return 1
    started = f"{datetime.now(IST):%F %H:%M}"
    out_dir = RUNS / f"{datetime.now(IST):%F}"
    out_dir.mkdir(exist_ok=True)
    commit = stage()
    if not commit:
        say(f"ERROR: could not update {REMOTE_REPO} on {HOST}")
        return 1
    image = newest_image()
    say(f"code {commit}; image {image}; cells {','.join(cases)}")
    results = []
    for case in cases:
        cell = CELLS[case]
        if args.dry_run:
            jobs = queued_jobs()
            held = "?" if jobs is None else sum(jobs.values())
            say(f"dry run: your Spur jobs hold {held} node(s); {case} needs {cell['nodes']} of {MAX_NODES}")
            continue
        if not wait_for_room(cell["nodes"]):
            results.append({"case": case, "verdict": "NOT RUN", "note": "no room in the node budget"})
        else:
            job, log_root = submit(case, cell, image)
            if not job:
                results.append({"case": case, "verdict": "FAIL", "note": f"submit failed: {log_root}"})
            else:
                say(f"SUBMIT {case} job={job}")
                finished = wait_for_job(job)
                result = {"case": case, **collect(job, log_root, cell)}
                if not finished:
                    result["note"] = f"cancelled after {JOB_TIMEOUT_S // 3600} h"
                results.append(result)
        say(f"RESULT {case} {results[-1]['verdict']} {results[-1].get('scores', '')} {results[-1].get('note', '')}")
        write_summary(out_dir, started, commit, image, results)
    if not args.dry_run:
        write_summary(out_dir, started, commit, image, results)
        say(f"DONE: {sum(r['verdict'] == 'PASS' for r in results)} of {len(results)} cells passed; {out_dir / 'summary.md'}")
    return 0 if all(r["verdict"] == "PASS" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())

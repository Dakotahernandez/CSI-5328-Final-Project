#!/usr/bin/env python3
"""Bigger-model test (2026-12-07): the same held-out pipeline with a 70B-class generator.

Runs on the Mac. The pod only serves the model (vLLM, OpenAI API); retrieval, the five
source checks and the run records stay on the Mac, so every finished arm is already on
the Mac's disk and nothing lives only on the pod.

Stop rules (Dakota):
  * Mac side (primary): the pod is TERMINATED in a `finally` block when the arms finish,
    on any error, and on Ctrl-C.
  * Pod side (backstop): the pod's start command stops the pod itself after CAP_MIN
    minutes, whatever happens on the Mac (Mac asleep, session gone).
  * Spend cap: refuses to start if the balance is under MIN_BALANCE, and aborts the wait
    if the model is not being served within READY_MIN minutes.

Usage (from the project folder):  caffeinate -i python3 scripts/pod_bigmodel.py
The API key is read from RUNPOD_API_KEY or ~/.runpod/config.toml; it is never printed.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL = os.environ.get("MODEL", "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic")
GPU_TYPES = json.loads(os.environ.get("GPU_TYPES", json.dumps([
    "NVIDIA H200", "NVIDIA H100 80GB HBM3", "NVIDIA H100 NVL", "NVIDIA H100 PCIe",
])))
CLOUD = os.environ.get("CLOUD", "SECURE")
IMAGE = os.environ.get("IMAGE", "vllm/vllm-openai:latest")
MAX_LEN = int(os.environ.get("MAX_LEN", "12288"))
CAP_MIN = int(os.environ.get("CAP_MIN", "80"))        # pod stops itself after this
READY_MIN = int(os.environ.get("READY_MIN", "35"))    # give up if not serving by then
MIN_BALANCE = float(os.environ.get("MIN_BALANCE", "6"))
GPU_UTIL = os.environ.get("GPU_UTIL", "0.93")
MAX_SEQS = os.environ.get("MAX_SEQS", "8")
EXTRA_ARGS = os.environ.get("EXTRA_ARGS", "")
# Shell run before vLLM starts. v0.32.0-cu129 ships a torchcodec whose .so fails to load
# (OSError, which vLLM does not catch); removing it turns that into a handled ImportError.
PRE_CMD = os.environ.get("PRE_CMD", "")
PROMPTS = os.environ.get("PROMPTS", "focused2,default").split(",")
TAG = os.environ.get("TAG", "llama70b")
OUT = Path(os.environ.get("OUT", "artifacts/models/pod-bigmodel-20261207"))
LOG = OUT / "driver.log"

REST = "https://rest.runpod.io/v1"
GQL = "https://api.runpod.io/graphql"


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a") as fh:
        fh.write(line + "\n")


def api_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY", "")
    cfg = Path.home() / ".runpod" / "config.toml"
    if not key and cfg.exists():
        m = re.search(r'(?im)^\s*apikey\s*=\s*"([^"]+)"', cfg.read_text())
        key = m.group(1) if m else ""
    if not key:
        sys.exit("No RunPod API key in RUNPOD_API_KEY or ~/.runpod/config.toml")
    return key


KEY = ""


def call(method: str, url: str, body: dict | None = None, timeout: int = 60):
    req = urllib.request.Request(url, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": f"Bearer {KEY}",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw) if raw else {}


def balance() -> tuple[float, float]:
    d = call("POST", GQL, {"query": "query { myself { clientBalance currentSpendPerHr } }"})
    me = d["data"]["myself"]
    return float(me["clientBalance"]), float(me.get("currentSpendPerHr") or 0)


def start_cmd() -> str:
    # Backstop: the pod stops itself after CAP_MIN minutes using the key RunPod puts in the
    # pod's own environment. Then vLLM serves the model on port 8000.
    stopper = (
        "import os,urllib.request as u;"
        "k=os.environ.get('RUNPOD_API_KEY');p=os.environ.get('RUNPOD_POD_ID');"
        "r=u.Request(f'https://rest.runpod.io/v1/pods/{p}/stop',method='POST',"
        "headers={'Authorization':'Bearer '+k});print(u.urlopen(r,timeout=30).status)"
    )
    return (
        f"(sleep {CAP_MIN * 60}; python3 -c \"{stopper}\") > /tmp/selfstop.log 2>&1 & "
        + (f"{PRE_CMD}; " if PRE_CMD else "") +
        f"exec vllm serve {MODEL} --served-model-name bigmodel --port 8000 "
        f"--max-model-len {MAX_LEN} --gpu-memory-utilization {GPU_UTIL} --kv-cache-dtype fp8 "
        f"--max-num-seqs {MAX_SEQS} {EXTRA_ARGS}".rstrip()
    )


def create_pod() -> dict:
    body = {
        "name": f"ai-slides-{TAG}",
        "imageName": IMAGE,
        "gpuTypeIds": GPU_TYPES,
        "gpuTypePriority": "custom",
        "gpuCount": 1,
        "cloudType": CLOUD,
        "containerDiskInGb": 160,
        "volumeInGb": 0,
        "ports": ["8000/http"],
        "dockerEntrypoint": ["bash", "-c"],
        "dockerStartCmd": [start_cmd()],
        "env": {"HF_HUB_ENABLE_HF_TRANSFER": "0", "VLLM_NO_USAGE_STATS": "1"},
    }
    return call("POST", f"{REST}/pods", body)


def terminate(pod_id: str) -> None:
    for attempt in range(5):
        try:
            call("DELETE", f"{REST}/pods/{pod_id}")
            log(f"pod {pod_id} terminated")
            return
        except Exception as exc:  # noqa: BLE001
            log(f"terminate attempt {attempt + 1} failed: {exc}")
            time.sleep(10)
    log(f"!!! COULD NOT TERMINATE {pod_id}: stop it in the RunPod console")


def get(url: str, timeout: int = 20) -> str:
    # The RunPod proxy (Cloudflare) answers 403 to the default Python-urllib User-Agent.
    req = urllib.request.Request(url, headers={"User-Agent": "unnamed-eval/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode()


def metrics(base: str) -> dict:
    text = get(f"{base}/metrics")
    keys = ["vllm:generation_tokens_total", "vllm:prompt_tokens_total",
            "vllm:e2e_request_latency_seconds_sum", "vllm:e2e_request_latency_seconds_count",
            "vllm:time_to_first_token_seconds_sum", "vllm:request_decode_time_seconds_sum"]
    out = {}
    for k in keys:
        tot = 0.0
        for line in text.splitlines():
            if line.startswith(k + "{") or line.startswith(k + " "):
                tot += float(line.rsplit(" ", 1)[1])
        out[k] = tot
    return out


def main() -> None:
    global KEY
    os.chdir(Path(__file__).resolve().parent.parent)
    OUT.mkdir(parents=True, exist_ok=True)
    ext = os.environ.get("POD_ID")  # pod created/terminated outside (RunPod MCP); no local key
    if ext:
        bal0, spend0 = float(os.environ.get("BAL0", "0")), 0.0
    else:
        KEY = api_key()
        bal0, spend0 = balance()
    log(f"balance ${bal0:.2f}, current spend ${spend0:.2f}/hr")
    if spend0 > 0:
        log("WARNING: another pod is already billing; not starting a second one")
        sys.exit(1)
    if bal0 < MIN_BALANCE:
        sys.exit(f"balance ${bal0:.2f} under ${MIN_BALANCE}; not starting")

    uni = [".venv/bin/unnamed", "-e", "config/experiments/corpus2026.yaml"]
    common = ["--set", "retrieval.mode=dense",
              "--set", "retrieval.dense_model=artifacts/models/retriever_bge_hn",
              "--set", "eval.generation_sample=1000"]
    # Build the 2026 passage vectors on the Mac BEFORE paying for a GPU.
    log("warming retriever vectors locally")
    subprocess.run(uni + common + ["query", "Can police stop me without a warrant?"],
                   check=True, stdout=subprocess.DEVNULL)

    pod = ({"id": ext, "costPerHr": float(os.environ.get("POD_COST", "0")),
            "machine": {"gpuTypeId": os.environ.get("POD_GPU")}} if ext else create_pod())
    pod_id = pod["id"]
    t0 = time.time()
    log(f"pod {pod_id} created: gpu={pod.get('machine', {}).get('gpuTypeId') or pod.get('gpu')} "
        f"cost/hr={pod.get('costPerHr')}")
    (OUT / "pod.json").write_text(json.dumps({k: v for k, v in pod.items() if k != "env"}, indent=1))
    base = f"https://{pod_id}-8000.proxy.runpod.net"
    summary = {"model": MODEL, "pod_id": pod_id, "cost_per_hr": pod.get("costPerHr"),
               "gpu": pod.get("machine", {}).get("gpuTypeId"), "arms": {}}
    try:
        deadline = t0 + READY_MIN * 60
        while True:
            try:
                if "bigmodel" in get(f"{base}/v1/models", timeout=15):
                    break
            except Exception:  # noqa: BLE001
                pass
            if time.time() > deadline:
                raise RuntimeError(f"model not served after {READY_MIN} min")
            time.sleep(20)
        summary["ready_seconds"] = round(time.time() - t0)
        log(f"model served after {summary['ready_seconds']} s")

        for prompt in PROMPTS:
            label = f"heldout-{TAG}-{prompt}"
            m0 = metrics(base)
            a0 = time.time()
            cmd = uni + common + [
                "--set", "generation.backend=server",
                "--set", f"generation.server_url={base}",
                "--set", "generation.model=bigmodel",
                "--set", "generation.timeout_seconds=300",
                "--set", f"generation.prompt={prompt}",
                "eval", "generation", "--arms", "full", "--label", label,
                "--split", "test",
                "--questions", "data/eval/questions_iter_heldout.jsonl",
            ]
            rc = subprocess.run(cmd).returncode
            m1 = metrics(base)
            d = {k: m1[k] - m0[k] for k in m1}
            gen = d["vllm:generation_tokens_total"]
            n = d["vllm:e2e_request_latency_seconds_count"] or 1
            dec = d["vllm:request_decode_time_seconds_sum"] or d["vllm:e2e_request_latency_seconds_sum"]
            arm = {"rc": rc, "wall_seconds": round(time.time() - a0, 1), "requests": n,
                   "gen_tokens": gen, "prompt_tokens": d["vllm:prompt_tokens_total"],
                   "server_seconds_per_answer": round(d["vllm:e2e_request_latency_seconds_sum"] / n, 2),
                   "decode_tokens_per_min_single_stream": round(60 * gen / dec, 0) if dec else None,
                   "gen_tokens_per_answer": round(gen / n, 1)}
            # Newest eval-generation record = this arm. Copy it next to the summary.
            recs = sorted(Path("artifacts/runs").glob("*_eval-generation.json"),
                          key=lambda p: p.stat().st_mtime)
            if recs and recs[-1].stat().st_mtime > a0:
                shutil.copy2(recs[-1], OUT / recs[-1].name)
                arm["record"] = recs[-1].name
            summary["arms"][prompt] = arm
            (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
            log(f"arm {label} done: {arm}")
    finally:
        if ext:
            log(f"external pod {pod_id}: leaving termination to the caller (MCP)")
        else:
            terminate(pod_id)
        hours = (time.time() - t0) / 3600
        summary["pod_hours"] = round(hours, 3)
        try:
            summary["est_cost"] = round(hours * float(pod.get("costPerHr") or 0), 2)
            if ext:
                raise RuntimeError("no local key; balance read via MCP")
            time.sleep(30)
            summary["balance_after"] = round(balance()[0], 2)
        except Exception as exc:  # noqa: BLE001
            log(f"balance check failed: {exc}")
        summary["balance_before"] = round(bal0, 2)
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
        log(f"DONE: {json.dumps(summary)}")


if __name__ == "__main__":
    if "--print-start-cmd" in sys.argv:  # for creating the pod through the RunPod MCP
        print(start_cmd())
    else:
        main()

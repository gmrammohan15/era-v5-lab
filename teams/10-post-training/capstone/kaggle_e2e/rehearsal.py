"""Surrogate-model helper only: G10 rehearsal on small public models (TSAI, 30 Nov), short runs that show the loop
works end to end. Not for capstone dry-run-2 or main-run checkpoints (capstone GPU jobs run only via TSAI
`JOB_REQUEST.md`).

Qwen2.5-0.5B (dense)
  sft     Dolly SFT, one arm per call: full / lora / dt (loss falls). The full arm saves a resumable state every
          SFT_SAVE_EVERY updates; the run is killed once its first state exists and the same command resumes it.
  rl      DT then RL: objective_v1 on GSM8K from the DT model, paused after RL_PAUSE_AT updates (state saved) and
          resumed by the same command; score files: screen.json, evals.jsonl, metrics.jsonl, summary.json. The screen
          is record-only here: a NO_GO verdict is kept as screen_verdict.json and RL runs on unscreened prompts.
Granite-3.0-1B-A400M (MoE, 32 experts, 8 per token)
  router  RL on the toy task twice from the same seed: routers frozen, and a control with routers trainable. The
          frozen checksum must hold and the control's must move (the freeze is what holds it, not a zero gradient).

    python rehearsal.py prep --work W            (Qwen + Granite pinned downloads, Dolly + GSM8K through stage.py)
    python rehearsal.py smoke --work W           (every stage at a few steps, the kill/resume and pause/resume paths,
                                                  GPU memory; the long stages do not start if it fails)
    python rehearsal.py sft --arm full|lora|dt --work W [--gpu N]
    python rehearsal.py rl --work W [--gpu N]
    python rehearsal.py router --work W [--gpu N]

Everything is mechanics on surrogate models, never a quality claim. Models are deleted at the end of the stage that
needs them last; reports, logs and score files stay.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage  # noqa: E402

TEAM, PY = stage.TEAM, stage.PY
QWEN = ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", "model")
# retok.py marker map for Qwen2.5: its 22 added tokens (151643..151664) are the ones of the qwen3 profile, in order
QWEN_PROFILE = "qwen3"
GRANITE = ("ibm-granite/granite-3.0-1b-a400m-base", "d91cbed802d85eb1b32374623331f6ab2b37403a", "model")
GRANITE_ROUTER = r"(^|\.)block_sparse_moe\.router\.weight$"  # not matched by rl-loop's default router patterns
ATTENTION = r"self_attn\.(q|k|v|o)_proj\.weight$"  # Granite's trainable set: 1.38B in FP32 with AdamW does not fit a T4

SFT_STEPS, SFT_SAVE_EVERY = 30, 10
SFT_COMMON = ["--batch-target-tokens", "4000", "--max-tokens", "2048", "--micro-tokens", "2048", "--warmup", "3",
              "--log-every", "1", "--grad-checkpointing"]
LOSS_WINDOW = 5  # one batch's loss varies by about 0.4 on Dolly, so loss_fell compares window means
SFT_ARMS = {"full": ["--method", "full", "--lr", "2e-5"],
            "lora": ["--method", "lora", "--lr", "1e-3", "--lora-r", "16", "--lora-alpha", "32"],
            "dt": ["--method", "dt", "--lr", "2e-3"]}  # lrs: results/dt_sft_surrogate.md (dt), lora-arm jobs (1e-3)
RL_STEPS, RL_PAUSE_AT, RL_HELDOUT = 10, 5, 64
RL_SCREEN = {"n": 64, "k": 8, "min_mixed": 4, "max_truncated": 0.5}
ROUTER_STEPS = 10
MAX_GPU_SHARE = 0.90
KILL_TIMEOUT_S = 3600
# Kaggle caps /kaggle/working at about 20 GB; resume states (fp32 weights + AdamW, about 6 GB at 0.5B) go to /tmp
STATE_ROOT_ENV = "G10_STATE_ROOT"
SFT_FULL_FREE_GB, RL_STATE_FREE_GB = 9.0, 8.0


def sft_cmd(work: Path, arm: str, steps: int, out: Path, seed: int = 1, save_every: int = 0) -> list[str]:
    model = work / "src" / "model"
    return [PY, str(TEAM / "sft" / "bench" / "train.py"), "--train", str(work / "prep" / "sft_train.tok.jsonl"),
            "--model", str(model), "--revision", QWEN[1], "--tokenizer-dir", str(model),
            "--device", os.environ.get("G10_DEVICE", "cuda"), "--seed", str(seed), "--steps", str(steps),
            "--save-every", str(save_every), "--out", str(out), *SFT_COMMON, *SFT_ARMS[arm]]


def run_killed_then_resumed(cmd: list[str], state: Path, log: Path, env: dict | None = None,
                            timeout: float = KILL_TIMEOUT_S) -> dict:
    """Start cmd, kill it (SIGKILL: no clean-up runs) once `state` exists, run cmd again; returns where it resumed.
    The state file is written with os.replace, so its existence means a complete save."""
    log.parent.mkdir(parents=True, exist_ok=True)
    full_env = {**os.environ, **(env or {})}
    t0 = time.time()
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}   # first call, killed after its first saved state\n")
        f.flush()
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=full_env)
        while not state.exists():
            if proc.poll() is not None:
                raise RuntimeError(f"first call ended (exit {proc.returncode}) before {state.name} existed: "
                                   "nothing to resume")
            if time.time() - t0 > timeout:
                proc.kill()
                proc.wait()
                raise RuntimeError(f"no {state.name} after {timeout:.0f} s")
            time.sleep(1.0)
        proc.send_signal(signal.SIGKILL)
        proc.wait()
    killed_s = time.time() - t0
    mark = log.stat().st_size
    secs = stage.run(cmd, log, env=env)
    tail = log.read_text(errors="replace")[mark:]
    resumed = [json.loads(x)["resumed_from_step"] for x in tail.splitlines() if x.startswith('{"resumed_from_step"')]
    if not resumed:
        raise RuntimeError("second call did not resume from the saved state")
    return {"killed_after_s": round(killed_s, 1), "resumed_from_step": resumed[0], "resumed_run_s": round(secs, 1)}


def gpu_share_check(peak_mb: float | None, what: str) -> dict:
    import torch  # noqa: PLC0415

    if peak_mb is None or not torch.cuda.is_available():
        return {"what": what, "peak_mb": peak_mb, "checked": False}
    total = torch.cuda.get_device_properties(0).total_memory / 2**20
    if peak_mb > MAX_GPU_SHARE * total:
        raise RuntimeError(f"{what}: peak {peak_mb:.0f} MB is above {MAX_GPU_SHARE:.0%} of {total:.0f} MB")
    return {"what": what, "peak_mb": peak_mb, "total_mb": round(total), "share": round(peak_mb / total, 3), "checked": True}


def disk_check(path: Path, need_gb: float, what: str) -> dict:
    """Refuse to start a stage whose saves would not fit (a full disk fails torch.save midway, after the GPU time)."""
    path.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path).free / 2**30
    if free < need_gb:
        raise RuntimeError(f"{what}: {free:.1f} GB free at {path}, need {need_gb:.1f} GB")
    return {"path": str(path), "free_gb": round(free, 1), "need_gb": need_gb}


def state_root() -> Path:
    return Path(os.environ.get(STATE_ROOT_ENV, tempfile.gettempdir()))


def loss_windows(log: list[dict], window: int = LOSS_WINDOW) -> tuple[float, float]:
    """Mean loss of the first and last `window` logged steps (the windows do not overlap)."""
    if len(log) < 2 * window:
        raise ValueError(f"{len(log)} logged steps, need {2 * window} for two loss windows")
    return (sum(r["loss"] for r in log[:window]) / window, sum(r["loss"] for r in log[-window:]) / window)


def stage_sft(args, steps: int = SFT_STEPS, tag: str | None = None, save_every: int = SFT_SAVE_EVERY,
              keep_model: bool = False, require_loss_fall: bool = True) -> dict:
    work = Path(args.work)
    sd = work / (tag or f"sft_{args.arm}")
    env = stage.gpu_env(args.gpu)
    cmd = sft_cmd(work, args.arm, steps, sd, save_every=save_every if args.arm == "full" else 0)
    info = {"stage": sd.name, "arm": args.arm, "cmd": cmd[1:]}
    t0 = time.time()
    if args.arm == "full":  # bench: --save-every is not implemented for dt; lora/dt runs are short and restartable
        info["disk"] = disk_check(work, SFT_FULL_FREE_GB, sd.name)
        info["kill_and_resume"] = run_killed_then_resumed(cmd, sd / "train_state.pt", sd / "train.log", env)
        (sd / "train_state.pt").unlink(missing_ok=True)  # weights + AdamW moments; checked, no longer needed
    else:
        stage.run(cmd, sd / "train.log", env=env)
    info["seconds"] = round(time.time() - t0, 1)
    stage.install_template(sd / "model")
    rep = json.loads((sd / "train_report.json").read_text())
    info.update({k: rep.get(k) for k in ("first_loss", "last_loss", "train_seconds", "checks", "cuda_peak_allocated_mb")})
    if require_loss_fall:
        first, last = loss_windows(rep["log"])
        info.update(loss_first_window=round(first, 4), loss_last_window=round(last, 4), loss_fell=last < first)
    info["memory"] = gpu_share_check(rep.get("cuda_peak_allocated_mb"), sd.name)
    (sd / "summary.json").write_text(json.dumps(info, indent=1))
    stage.write_manifest(sd, {k: v for k, v in info.items() if k != "cmd"},
                         [sd / "train_report.json", sd / "summary.json", sd / "model" / "model.safetensors"])
    if not keep_model and args.arm != "dt":  # the dt model is the RL start; the rl stage deletes it
        shutil.rmtree(sd / "model", ignore_errors=True)
    if require_loss_fall and not info["loss_fell"]:
        raise RuntimeError(f"{sd.name}: loss did not fall (mean of {LOSS_WINDOW} steps {first:.4f} -> {last:.4f})")
    return info


def rl_config(work: Path, model: Path, out: Path, steps: int = RL_STEPS, pause_at: int = RL_PAUSE_AT,
              screen: dict | None = RL_SCREEN, device: str = "cuda", heldout: int = RL_HELDOUT,
              state_dir: Path | None = None) -> dict:
    prep = work / "prep"
    held = out / "heldout_ids.txt"
    out.mkdir(parents=True, exist_ok=True)
    held.write_text("".join(i + "\n" for i in (prep / "gsm_heldout_ids.txt").read_text().split()[:heldout]))
    train = {"algo": "objective_v1", "steps": steps, "prompts_per_step": 8, "k": 8, "max_new": 256,
             "temperature": 1.0, "lr": 5.0e-6, "ppo_epochs": 1, "grad_clip": 1.0, "eval_every": pause_at, "eval_k": 1,
             "sampler": "hf_batch", "sampler_max_rows": 64, "micro_rows": 2, "time_sync": device.startswith("cuda"),
             "state_dir": str(state_dir or out / "state"), "state_every": 1, "max_steps_this_call": pause_at}
    if screen:
        train["screen"] = dict(screen)
    return {"seed": 1234, "device": device, "out_dir": str(out),
            "model": {"kind": "hf", "path": str(model), "dtype": "float32", "stop_at_eos": True,
                      "stop_token": stage.STOP_TOKEN, "dense": True},
            "task": {"kind": "math", "tasks": str(prep / "gsm_tasks.jsonl"), "train_ids": str(prep / "gsm_train_ids.txt"),
                     "heldout_ids": str(held), "instruction_file": None, "chat_template_kwargs": {"effort": stage.EFFORT}},
            "train": train}


def run_paused_then_resumed(cfg: dict, sd: Path, env: dict | None = None) -> dict:
    """Two calls of rl-loop/train.py with the same config: the first pauses after max_steps_this_call updates (state
    saved, status.json PAUSED_AT_DEADLINE), the second resumes from that state and finishes."""
    import yaml  # noqa: PLC0415

    cfg_path = sd / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    cmd = [PY, str(TEAM / "rl-loop" / "train.py"), "--config", str(cfg_path)]
    log = sd / "train.log"
    first_s = stage.run(cmd, log, env=env)
    summary = sd / "summary.json"
    if summary.exists():  # a screen stop (NO_GO_*) ends the run in the first call
        return {"first_call_s": round(first_s, 1), "result": json.loads(summary.read_text())}
    paused = json.loads((sd / "status.json").read_text())
    if paused.get("status") != "PAUSED_AT_DEADLINE":
        raise RuntimeError(f"first call did not pause: {paused}")
    mark = log.stat().st_size
    second_s = stage.run(cmd, log, env=env)
    resumed = [json.loads(x) for x in log.read_text(errors="replace")[mark:].splitlines() if x.startswith('{"resumed_from"')]
    if not resumed:
        raise RuntimeError("second call did not resume from the saved state")
    return {"first_call_s": round(first_s, 1), "paused": paused, "resumed_at_step": resumed[0]["step"],
            "second_call_s": round(second_s, 1), "result": json.loads(summary.read_text())}


def stage_rl(args, steps: int = RL_STEPS, pause_at: int = RL_PAUSE_AT, tag: str = "rl_dt",
             screen: dict | None = RL_SCREEN, model: Path | None = None, heldout: int = RL_HELDOUT) -> dict:
    work = Path(args.work)
    sd = work / tag
    sd.mkdir(parents=True, exist_ok=True)
    model = model or work / "sft_dt" / "model"
    device = os.environ.get("G10_DEVICE", "cuda")
    state = state_root() / f"g10_{tag}_state"
    shutil.rmtree(state, ignore_errors=True)
    info = {"stage": tag, "start_model": str(model), "disk": disk_check(state_root(), RL_STATE_FREE_GB, tag)}
    cfg = rl_config(work, model, sd, steps, pause_at, screen, device, heldout, state)
    run = run_paused_then_resumed(cfg, sd, stage.gpu_env(args.gpu))
    status = run["result"].get("status")
    if status and str(status).startswith("NO_GO"):
        # record-only screen (rehearsal: mechanics, not quality): keep its files, train on unscreened prompts
        (sd / "summary.json").rename(sd / "screen_verdict.json")
        (sd / "config.yaml").rename(sd / "config_screen.yaml")
        info["screen_verdict"] = status
        cfg = rl_config(work, model, sd, steps, pause_at, None, device, heldout, state)
        run = run_paused_then_resumed(cfg, sd, stage.gpu_env(args.gpu))
    info.update(run)
    result = info["result"]
    if str(result.get("status", "")).startswith("NO_GO"):
        raise RuntimeError(f"{tag}: {result['status']} without a screen")
    if result.get("steps") != steps:
        raise RuntimeError(f"{tag}: {result.get('steps')} of {steps} updates done")
    files = [sd / n for n in ("config.yaml", "summary.json", "metrics.jsonl", "evals.jsonl", "screen.json")]
    if "screen_verdict" in info:
        files += [sd / "screen_verdict.json", sd / "config_screen.yaml"]
    missing = [p.name for p in files if not p.is_file() and not (p.name == "screen.json" and not screen)]
    if missing:
        raise RuntimeError(f"{tag}: score files missing: {missing}")
    info["score_files"] = [p.name for p in files if p.is_file()]
    info["heldout_curve"] = result.get("heldout_curve")
    (sd / "rehearsal.json").write_text(json.dumps(info, indent=1, default=str))
    stage.write_manifest(sd, {"stage": tag}, files + [sd / "rehearsal.json"])
    shutil.rmtree(state, ignore_errors=True)  # 6 GB of fp32 weights and AdamW moments at 0.5B
    return info


def router_config(model: Path, out: Path, router_trainable: bool, steps: int = ROUTER_STEPS,
                  device: str = "cuda", vocab: int = 49152) -> dict:
    return {"seed": 1234, "device": device, "out_dir": str(out), "router_patterns": [GRANITE_ROUTER],
            "model": {"kind": "hf", "path": str(model), "dtype": "float32", "stop_at_eos": True},
            "task": {"kind": "toy", "vocab": vocab, "low": 1000, "prompt_len": 8, "rule": "parity",
                     "n_train": 256, "n_heldout": 64, "seed": 7},
            "train": {"algo": "objective_v1", "steps": steps, "prompts_per_step": 8, "k": 8, "max_new": 1,
                      "temperature": 1.0, "lr": 1.0e-5, "ppo_epochs": 1, "grad_clip": 1.0, "eval_every": steps,
                      "eval_k": 4, "trainable": [ATTENTION], "router_trainable": router_trainable,
                      "time_sync": device.startswith("cuda")}}


def router_verdict(frozen: dict, control: dict) -> dict:
    """The freeze holds only if the frozen run's router checksum is unchanged AND the control's moved (a control that
    did not move means no gradient reached the routers, and the frozen result proves nothing)."""
    if frozen.get("router_trainable") or not control.get("router_trainable"):
        raise ValueError("frozen run must have router_trainable false and the control true")
    if not frozen.get("router_params_frozen"):
        raise RuntimeError("frozen run froze no router parameters")
    if not frozen.get("router_unchanged"):
        raise RuntimeError("router changed in the frozen run")
    if control.get("router_unchanged"):
        raise RuntimeError("control router did not move: no gradient reached the routers, the check is inconclusive")
    if frozen.get("router_checksum_before") != control.get("router_checksum_before"):
        raise RuntimeError("the two runs did not start from the same router weights")
    return {"frozen_routers": len(frozen["router_params_frozen"]), "frozen_unchanged": True, "control_moved": True,
            "checksum_start": frozen["router_checksum_before"], "checksum_control_end": control["router_checksum_after"]}


def stage_router(args, steps: int = ROUTER_STEPS, tag: str = "router", model: Path | None = None,
                 patch=None) -> dict:
    import yaml  # noqa: PLC0415

    work = Path(args.work)
    sd = work / tag
    model = model or work / "src" / "granite"
    device = os.environ.get("G10_DEVICE", "cuda")
    vocab = json.loads((model / "config.json").read_text())["vocab_size"]
    info, results = {"stage": tag, "model": GRANITE[0], "revision": GRANITE[1]}, {}
    for name, trainable in (("frozen", False), ("control", True)):
        out = sd / name
        out.mkdir(parents=True, exist_ok=True)
        cfg = router_config(model, out, trainable, steps, device, vocab)
        if patch is not None:  # tests: a tiny model needs a smaller toy task
            patch(cfg)
        cfg_path = out / "config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        secs = stage.run([PY, str(TEAM / "rl-loop" / "train.py"), "--config", str(cfg_path)], out / "train.log",
                         env=stage.gpu_env(args.gpu))
        results[name] = json.loads((out / "summary.json").read_text())
        info[f"{name}_seconds"] = round(secs, 1)
        info[f"{name}_steps"] = results[name].get("steps")
    info["verdict"] = router_verdict(results["frozen"], results["control"])
    (sd / "rehearsal.json").write_text(json.dumps(info, indent=1))
    stage.write_manifest(sd, {"stage": tag}, [sd / n / f for n in ("frozen", "control")
                                              for f in ("config.yaml", "summary.json", "metrics.jsonl")])
    return info


def download_all(work: Path) -> dict:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    src = stage.download(work, QWEN, None)
    src["granite"] = Path(snapshot_download(GRANITE[0], revision=GRANITE[1], local_dir=work / "src" / "granite",
                                            allow_patterns=["*.json", "*.safetensors", "*.txt"]))
    return src


def stage_prep(args) -> dict:
    info = stage.stage_prep(args, QWEN, None)
    granite = download_all(Path(args.work))["granite"]
    info["granite_files"] = {p.name: stage.sha256_file(p) for p in sorted(granite.glob("*.safetensors"))}
    (Path(args.work) / "prep" / "rehearsal_pins.json").write_text(json.dumps(
        {"qwen": QWEN, "granite": GRANITE, "qwen_tokenizer_sha256": info["tokenizer_sha256"],
         "granite_files": info["granite_files"]}, indent=1))
    return info


def stage_smoke(args) -> dict:
    """Every stage at a few steps on GPU 0, including both resume paths; the long stages only start if this passes."""
    work = Path(args.work)
    sd = work / "smoke"
    sd.mkdir(parents=True, exist_ok=True)
    log = sd / "smoke.log"
    tests = {}
    for target in ("rl-loop/test_stop_token.py", "rl-loop/test_hybrid_optim_rl.py", "capstone/kaggle_e2e/test_rehearsal.py"):
        t0 = time.time()
        try:
            stage.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(TEAM / target)], log)
            tests[target] = {"pass": True, "seconds": round(time.time() - t0, 1)}
        except RuntimeError as exc:
            tests[target] = {"pass": False, "error": str(exc).splitlines()[0]}
    info = {"stage": "smoke", "tests": tests}
    g0 = argparse.Namespace(**{**vars(args), "gpu": 0})
    for arm in ("full", "lora", "dt"):
        a = argparse.Namespace(**{**vars(g0), "arm": arm})
        info[f"sft_{arm}"] = stage_sft(a, steps=4, tag=f"smoke_sft_{arm}", save_every=2, keep_model=arm == "dt",
                                     require_loss_fall=False)  # 4 steps in warmup: mechanics only
    info["rl"] = stage_rl(g0, steps=2, pause_at=1, tag="smoke_rl", screen=None, model=work / "smoke_sft_dt" / "model",
                          heldout=8)
    info["router"] = stage_router(g0, steps=2, tag="smoke_router")
    (sd / "summary.json").write_text(json.dumps(info, indent=1, default=str))
    shutil.rmtree(work / "smoke_sft_dt" / "model", ignore_errors=True)
    failed = [k for k, v in tests.items() if not v["pass"]]
    if failed:
        raise RuntimeError(f"smoke: tests failed on the GPU box: {failed}")
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("fetch", "prep", "smoke", "sft", "rl", "router"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--arm", choices=tuple(SFT_ARMS), default="full")
    ap.add_argument("--gpu", type=int)
    args = ap.parse_args(argv)
    os.environ["G10_SURROGATE_PROFILE"] = QWEN_PROFILE  # inherited by retok.py, train.py and evaluate.py
    fn = {"fetch": lambda a: {"stage": "fetch", **{k: str(v) for k, v in download_all(Path(a.work)).items()}},
          "prep": stage_prep, "smoke": stage_smoke, "sft": stage_sft, "rl": stage_rl, "router": stage_router}
    info = fn[args.stage](args)
    print(json.dumps({"stage": args.stage, "done": True, **{k: v for k, v in info.items() if k in ("seconds", "stage")}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

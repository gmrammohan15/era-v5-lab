"""Tests of rehearsal.py: commands and configs, the kill/resume and pause/resume drivers, the router verdict, and the
real rl-loop/train.py on a tiny random Granite-architecture MoE (CPU, no download).

    python -m pytest -q capstone/kaggle_e2e/test_rehearsal.py
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import push  # noqa: E402
import rehearsal  # noqa: E402

parametrize = pytest.mark.parametrize
fixture = pytest.fixture


# ---------------------------------------------------------------- commands and configs

@parametrize("arm, flag", [("full", "2e-5"), ("lora", "1e-3"), ("dt", "2e-3")])
def test_sft_cmd_per_arm(tmp_path, arm, flag):
    cmd = rehearsal.sft_cmd(tmp_path, arm, 30, tmp_path / "o", save_every=10 if arm == "full" else 0)
    assert cmd[cmd.index("--method") + 1] == arm and cmd[cmd.index("--lr") + 1] == flag
    assert cmd[cmd.index("--steps") + 1] == "30" and cmd[cmd.index("--revision") + 1] == rehearsal.QWEN[1]
    assert cmd[cmd.index("--save-every") + 1] == ("10" if arm == "full" else "0")
    assert "--grad-checkpointing" in cmd


def _log(losses):
    return [{"step": i + 1, "loss": x} for i, x in enumerate(losses)]


@parametrize("losses, fell", [
    ([2.0] * 5 + [1.5] * 5, True),
    ([1.97, 2.39, 2.12, 1.98, 2.3] + [1.9, 1.7, 1.8, 1.6, 2.0], True),  # last batch above the first, windows fall
    ([1.5] * 5 + [2.0] * 5, False),
])
def test_loss_windows_compare_means(losses, fell):
    first, last = rehearsal.loss_windows(_log(losses))
    assert (last < first) is fell


def test_loss_windows_refuse_a_short_log():
    with pytest.raises(ValueError, match="need 10"):
        rehearsal.loss_windows(_log([2.0, 1.9, 1.8, 1.7]))


def test_sft_logs_every_step_for_the_loss_windows(tmp_path):
    cmd = rehearsal.sft_cmd(tmp_path, "full", rehearsal.SFT_STEPS, tmp_path / "o")
    assert cmd[cmd.index("--log-every") + 1] == "1" and rehearsal.SFT_STEPS >= 2 * rehearsal.LOSS_WINDOW


def test_main_selects_the_qwen_marker_profile_for_every_stage(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setenv("G10_SURROGATE_PROFILE", "smollm2")  # restored after the test; main() overwrites it
    monkeypatch.setattr(rehearsal, "stage_prep", lambda a: seen.append(rehearsal.os.environ["G10_SURROGATE_PROFILE"]) or {})
    rehearsal.main(["prep", "--work", str(tmp_path)])
    assert seen == [rehearsal.QWEN_PROFILE]


_CHECK = textwrap.dedent("""
    import importlib.util, json, sys
    from tokenizers import Tokenizer, models
    spec = importlib.util.spec_from_file_location("retok", sys.argv[1])
    retok = importlib.util.module_from_spec(spec); spec.loader.exec_module(retok)
    specials = json.loads(sys.argv[2])
    vocab = {"t0": 0, **{s: 151643 + i for i, s in enumerate(specials)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="t0"))
    tok.add_special_tokens(specials)
    retok.check_tokenizer(tok)
""")
QWEN25_SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>",
                   "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>",
                   "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>",
                   "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"]


@parametrize("profile, ok", [(rehearsal.QWEN_PROFILE, True), ("smollm2", False)])
def test_qwen25_special_ids_pass_only_the_qwen_profile(profile, ok):
    import subprocess

    proc = subprocess.run([sys.executable, "-c", _CHECK, str(rehearsal.TEAM / "sft" / "bench" / "retok.py"),
                           json.dumps(QWEN25_SPECIALS)], capture_output=True, text=True,
                          env={**rehearsal.os.environ, "G10_SURROGATE_PROFILE": profile})
    assert (proc.returncode == 0) is ok, proc.stderr[-500:]
    if not ok:
        assert "expected [0]" in proc.stderr


def _prep(work: Path, n_held: int = 100) -> None:
    p = work / "prep"
    p.mkdir(parents=True)
    (p / "gsm_heldout_ids.txt").write_text("".join(f"h{i}\n" for i in range(n_held)))


def test_rl_config_pauses_saves_state_and_stops_on_the_chat_turn_end(tmp_path):
    _prep(tmp_path)
    cfg = rehearsal.rl_config(tmp_path, tmp_path / "m", tmp_path / "rl")
    t, m = cfg["train"], cfg["model"]
    assert (t["steps"], t["max_steps_this_call"], t["state_every"]) == (10, 5, 1) and t["state_dir"].endswith("state")
    assert t["screen"] == {"n": 64, "k": 8, "min_mixed": 4, "max_truncated": 0.5} and t["eval_every"] == 5
    assert m["stop_token"] == "<|im_end|>" and m["dense"] is True and m["kind"] == "hf"
    assert (tmp_path / "rl" / "heldout_ids.txt").read_text().split() == [f"h{i}" for i in range(64)]
    assert "screen" not in rehearsal.rl_config(tmp_path, tmp_path / "m", tmp_path / "rl2", screen=None)["train"]


def test_disk_check_passes_and_refuses(tmp_path):
    assert rehearsal.disk_check(tmp_path / "d", 0.001, "x")["free_gb"] > 0
    with pytest.raises(RuntimeError, match="GB free at"):
        rehearsal.disk_check(tmp_path / "d", 1e9, "x")


def _fake_rl(calls, verdicts):
    """Stand-in for run_paused_then_resumed: writes what train.py would, per call."""
    def run(cfg, sd, env=None):
        (sd / "config.yaml").write_text(json.dumps(cfg))
        calls.append(cfg)
        verdict = verdicts[len(calls) - 1]
        if "screen" in cfg["train"]:
            (sd / "screen.json").write_text("{}")
        if verdict:
            (sd / "summary.json").write_text(json.dumps({"status": verdict}))
            return {"result": {"status": verdict}}
        Path(cfg["train"]["state_dir"]).mkdir(parents=True, exist_ok=True)
        for n in ("metrics.jsonl", "evals.jsonl"):
            (sd / n).write_text("{}\n")
        res = {"steps": cfg["train"]["steps"], "heldout_curve": [[0, 0.0]]}
        (sd / "summary.json").write_text(json.dumps(res))
        return {"paused": {"status": "PAUSED_AT_DEADLINE"}, "resumed_at_step": 5, "result": res}
    return run


def _rl_env(tmp_path, monkeypatch, verdicts):
    _prep(tmp_path / "w")
    monkeypatch.setenv(rehearsal.STATE_ROOT_ENV, str(tmp_path / "tmp"))
    monkeypatch.setattr(rehearsal, "RL_STATE_FREE_GB", 0.001)
    calls = []
    monkeypatch.setattr(rehearsal, "run_paused_then_resumed", _fake_rl(calls, verdicts))
    return _ns(tmp_path / "w"), calls


def _ns(work, **kw):
    return argparse.Namespace(work=str(work), gpu=None, **kw)


def test_rl_state_lives_outside_the_output_folder_and_is_removed(tmp_path, monkeypatch):
    args, calls = _rl_env(tmp_path, monkeypatch, [None])
    info = rehearsal.stage_rl(args, model=tmp_path / "m")
    state = Path(calls[0]["train"]["state_dir"])
    assert state.parent == tmp_path / "tmp" and not state.exists() and "screen_verdict" not in info
    assert "screen.json" in info["score_files"]


@parametrize("verdict", ["NO_GO_TRUNCATED", "NO_GO_MIXED_BAND"])
def test_a_no_go_screen_is_recorded_and_rl_runs_unscreened(tmp_path, monkeypatch, verdict):
    args, calls = _rl_env(tmp_path, monkeypatch, [verdict, None])
    info = rehearsal.stage_rl(args, model=tmp_path / "m")
    sd = tmp_path / "w" / "rl_dt"
    assert info["screen_verdict"] == verdict and info["resumed_at_step"] == 5
    assert "screen" in calls[0]["train"] and "screen" not in calls[1]["train"]
    assert json.loads((sd / "screen_verdict.json").read_text())["status"] == verdict
    assert {"screen.json", "screen_verdict.json", "config_screen.yaml"} <= set(info["score_files"])


def test_a_no_go_without_a_screen_is_refused(tmp_path, monkeypatch):
    args, _ = _rl_env(tmp_path, monkeypatch, ["NO_GO_MIXED_BAND", "NO_GO_MIXED_BAND"])
    with pytest.raises(RuntimeError, match="without a screen"):
        rehearsal.stage_rl(args, model=tmp_path / "m")


def test_full_sft_deletes_its_resume_state_after_the_check(tmp_path, monkeypatch):
    work = tmp_path / "w"
    sd = work / "sft_full"

    def fake_kill(cmd, state, log, env=None):
        (sd / "model").mkdir(parents=True)
        state.write_bytes(b"x")
        log_ = [{"step": i + 1, "loss": 2.0 - 0.05 * i} for i in range(10)]
        (sd / "train_report.json").write_text(json.dumps({"log": log_, "first_loss": 2.0, "last_loss": 1.55}))
        return {"resumed_from_step": 10}

    monkeypatch.setattr(rehearsal, "run_killed_then_resumed", fake_kill)
    monkeypatch.setattr(rehearsal, "SFT_FULL_FREE_GB", 0.001)
    monkeypatch.setattr(rehearsal.stage, "write_manifest", lambda *a, **k: None)
    info = rehearsal.stage_sft(_ns(work, arm="full"))
    assert info["loss_fell"] and not (sd / "train_state.pt").exists() and not (sd / "model").exists()


@parametrize("trainable", [False, True])
def test_router_config_names_granite_routers_and_trains_attention(tmp_path, trainable):
    cfg = rehearsal.router_config(tmp_path / "g", tmp_path / "o", trainable)
    assert cfg["router_patterns"] == [rehearsal.GRANITE_ROUTER] and cfg["train"]["router_trainable"] is trainable
    assert cfg["train"]["trainable"] == [rehearsal.ATTENTION] and cfg["task"]["rule"] == "parity"
    assert "dense" not in cfg["model"]


# ---------------------------------------------------------------- kill / resume driver

FAKE = textwrap.dedent('''
    import json, os, sys, time
    out, mode = sys.argv[1], sys.argv[2]
    st = os.path.join(out, "train_state.pt")
    if os.path.exists(st):
        print(json.dumps({"resumed_from_step": int(open(st).read())}), flush=True)
        sys.exit(0)
    if mode == "early":
        sys.exit(0)
    if mode == "never":
        time.sleep(60)
    if mode == "noresume":
        open(st, "w").write("2"); time.sleep(60)
    open(st + ".tmp", "w").write("2"); os.replace(st + ".tmp", st)
    time.sleep(60)
''')


def _fake(tmp_path, mode):
    script = tmp_path / "fake.py"
    script.write_text(FAKE.replace('if os.path.exists(st):', 'if os.path.exists(st) and mode != "noresume":'))
    return [sys.executable, str(script), str(tmp_path), mode]


def test_kill_after_first_state_then_resume(tmp_path):
    r = rehearsal.run_killed_then_resumed(_fake(tmp_path, "ok"), tmp_path / "train_state.pt", tmp_path / "log", timeout=30)
    assert r["resumed_from_step"] == 2 and r["killed_after_s"] < 30


def test_a_run_that_ends_before_any_state_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="nothing to resume"):
        rehearsal.run_killed_then_resumed(_fake(tmp_path, "early"), tmp_path / "train_state.pt", tmp_path / "log", timeout=30)


def test_no_state_within_the_timeout_kills_and_refuses(tmp_path):
    with pytest.raises(RuntimeError, match="no train_state.pt after"):
        rehearsal.run_killed_then_resumed(_fake(tmp_path, "never"), tmp_path / "train_state.pt", tmp_path / "log", timeout=2)


def test_a_second_call_that_does_not_resume_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(rehearsal.stage, "run", lambda cmd, log, env=None, timeout=None: 0.0)
    with pytest.raises(RuntimeError, match="did not resume"):
        rehearsal.run_killed_then_resumed(_fake(tmp_path, "noresume"), tmp_path / "train_state.pt", tmp_path / "log",
                                          timeout=30)


# ---------------------------------------------------------------- router verdict

def _summary(trainable, before="a", after="a", frozen=("r0", "r1")):
    return {"router_trainable": trainable, "router_params_frozen": [] if trainable else list(frozen),
            "router_checksum_before": before, "router_checksum_after": after, "router_unchanged": before == after}


def test_verdict_holds_when_frozen_is_unchanged_and_control_moved():
    v = rehearsal.router_verdict(_summary(False), _summary(True, after="b"))
    assert v["frozen_unchanged"] and v["control_moved"] and v["frozen_routers"] == 2


@parametrize("frozen, control, match", [
    (_summary(False), _summary(True), "inconclusive"),
    (_summary(False, after="b"), _summary(True, after="b"), "changed in the frozen run"),
    (_summary(False, frozen=()), _summary(True, after="b"), "froze no router"),
    (_summary(False), _summary(True, before="c", after="b"), "same router weights"),
])
def test_verdict_refuses(frozen, control, match):
    with pytest.raises(RuntimeError, match=match):
        rehearsal.router_verdict(frozen, control)


def test_verdict_refuses_swapped_runs():
    with pytest.raises(ValueError, match="router_trainable"):
        rehearsal.router_verdict(_summary(True, after="b"), _summary(False))


# ---------------------------------------------------------------- real train.py on a tiny Granite MoE

def tiny_granite(path: Path, vocab: int = 64) -> Path:
    import torch  # noqa: PLC0415
    from tokenizers import Tokenizer, models  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        GraniteMoeConfig,
        GraniteMoeForCausalLM,
        PreTrainedTokenizerFast,
    )

    torch.manual_seed(0)
    cfg = GraniteMoeConfig(vocab_size=vocab, hidden_size=32, intermediate_size=16, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, num_local_experts=4, num_experts_per_tok=2,
                           max_position_embeddings=64, eos_token_id=0, bos_token_id=None, pad_token_id=0)
    GraniteMoeForCausalLM(cfg).save_pretrained(str(path))
    words = {"<eos>": 0, **{f"t{i}": i for i in range(1, vocab)}}
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(words, unk_token="t1")),
                                  eos_token="<eos>", pad_token="<eos>")
    tok.save_pretrained(str(path))
    return path


@fixture(scope="module")
def granite(tmp_path_factory):
    pytest.importorskip("transformers")
    return tiny_granite(tmp_path_factory.mktemp("g") / "granite")


def _small(cfg):
    cfg["task"].update(low=1, prompt_len=4, n_train=32, n_heldout=8)
    cfg["train"].update(lr=1e-2, prompts_per_step=4, eval_k=2)


def test_router_stage_on_a_tiny_granite_moe(tmp_path, granite, monkeypatch):
    monkeypatch.setenv("G10_DEVICE", "cpu")
    info = rehearsal.stage_router(_ns(tmp_path), steps=3, model=granite, patch=_small)
    assert info["verdict"]["frozen_unchanged"] and info["verdict"]["control_moved"]
    assert info["verdict"]["frozen_routers"] == 2 and info["frozen_steps"] == info["control_steps"] == 3
    assert (tmp_path / "router" / "manifest.json").is_file()


def test_default_router_patterns_refuse_granite(granite):
    sys.path.insert(0, str(rehearsal.TEAM / "rl-loop"))
    import router  # noqa: PLC0415
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    m = AutoModelForCausalLM.from_pretrained(str(granite))
    with pytest.raises(ValueError, match="is this an MoE model"):
        router.freeze_router(m)
    assert router.freeze_router(m, (rehearsal.GRANITE_ROUTER,)) == [
        "model.layers.0.block_sparse_moe.router.weight", "model.layers.1.block_sparse_moe.router.weight"]


def test_pause_then_resume_through_train_py(tmp_path, granite):
    cfg = rehearsal.router_config(granite, tmp_path / "rl", False, 4, "cpu", 64)
    _small(cfg)
    cfg["train"].update(eval_every=2, state_dir=str(tmp_path / "rl" / "state"), state_every=1, max_steps_this_call=2)
    (tmp_path / "rl").mkdir()
    r = rehearsal.run_paused_then_resumed(cfg, tmp_path / "rl")
    assert r["paused"]["status"] == "PAUSED_AT_DEADLINE" and r["paused"]["steps_done"] == 2
    assert r["resumed_at_step"] == 2 and r["result"]["steps"] == 4 and r["result"]["router_unchanged"] is True
    rows = [json.loads(x) for x in (tmp_path / "rl" / "metrics.jsonl").read_text().splitlines() if x.strip()]
    assert [x["step"] for x in rows] == [1, 2, 3, 4]


# ---------------------------------------------------------------- kernel plan

def test_rehearsal_plan_runs_rehearsal_py_with_prep_and_smoke_blocking(tmp_path):
    plan = push.plans(100, 16200, "x")["rehearsal"]
    script, meta = push.kernel_files("rehearsal", "a" * 40, plan)
    compile(script, "kernel.py", "exec")
    assert plan["stage"].endswith("kaggle_e2e/rehearsal.py") and repr(plan["stage"]) in script
    assert [g[0][0] for g in plan["groups"]][:2] == ["prep", "smoke"] and meta["title"] == plan["title"]
    stages = [argv for g in plan["groups"] for argv in g]
    assert ["rl", "--gpu", "0"] in stages and ["router", "--gpu", "1"] in stages
    assert {a[2] for a in stages if a[0] == "sft"} == {"full", "lora", "dt"}
    rl_group = next(i for i, g in enumerate(plan["groups"]) if any(a[0] == "rl" for a in g))
    dt_group = next(i for i, g in enumerate(plan["groups"]) if ["sft", "--arm", "dt", "--gpu", "1"] in g)
    assert dt_group < rl_group  # the RL start is the DT model
    assert set(plan["keep"]) >= {"prep", "smoke", "sft_full", "sft_lora", "sft_dt", "rl_dt", "router"}
    assert plan["max_session_s"] == push.REHEARSAL_CAP_S <= 2.5 * 3600


SLOW_STAGE = """import json, os, sys, time
argv = sys.argv[1:]
with open(os.environ["CALLS"], "a") as f:
    f.write(json.dumps(argv) + "\\n")
if argv[0] == os.environ.get("SLOW", ""):
    time.sleep(60)
"""


def _rehearsal_kernel(tmp_path, cap_s: float, slow: str = ""):
    import subprocess  # noqa: PLC0415
    import time  # noqa: PLC0415

    plan = {**push.plans(100, 16200, "m")["rehearsal"], "max_session_s": cap_s}
    script, _ = push.kernel_files("rehearsal", "a" * 40, plan)
    root, repo = tmp_path / "k", tmp_path / "k" / "repo"
    (repo / push.REHEARSAL).parent.mkdir(parents=True)
    (repo / push.REHEARSAL).write_text(SLOW_STAGE)
    script = (script.replace("/kaggle/working", str(root / "working")).replace("/kaggle/repo", str(repo))
              .replace("/kaggle/input", str(root / "input")).replace("subprocess.run(cmd, shell=True, check=True)", "pass"))
    (root / "input").mkdir()
    (root / "kernel.py").write_text(script)
    calls = root / "calls.jsonl"
    t0 = time.time()
    proc = subprocess.run([sys.executable, str(root / "kernel.py")], capture_output=True, text=True, check=False,
                          env={"CALLS": str(calls), "SLOW": slow, "PATH": "/usr/bin:/bin"})
    status = json.loads((root / "working" / "status.json").read_text())
    return proc.returncode, status, [json.loads(x)[0] for x in calls.read_text().splitlines()], time.time() - t0


def test_rehearsal_kernel_runs_every_group_under_the_cap(tmp_path):
    code, status, names, _ = _rehearsal_kernel(tmp_path, cap_s=600)
    assert code == 0 and "capped_at_s" not in status
    assert names[:2] == ["prep", "smoke"] and sorted(names[2:4]) == ["sft", "sft"]
    assert sorted(names[4:6]) == ["rl", "sft"] and names[6:] == ["router"]


def test_rehearsal_kernel_kills_a_stage_still_running_at_the_cap(tmp_path):
    code, status, names, secs = _rehearsal_kernel(tmp_path, cap_s=3, slow="smoke")
    assert code == 1 and status["capped_at_s"] >= 3 and secs < 20  # killed, not waited for (60 s sleep)
    assert names == ["prep", "smoke"] and len(status["groups"]) == 2  # a killed smoke is a failed blocking stage
    assert status["groups"][1]["exit"][0] != 0


def test_rehearsal_kernel_skips_groups_after_the_cap(tmp_path):
    code, status, names, secs = _rehearsal_kernel(tmp_path, cap_s=4, slow="rl")
    assert code == 1 and status["capped_at_s"] >= 4 and secs < 20
    assert "router" not in names and status["groups"][-1] == {"argv": [["router", "--gpu", "1"]], "skipped": "session cap"}

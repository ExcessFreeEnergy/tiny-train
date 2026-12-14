"""Tests for Top-P/Top-K sampling correctness, multi-turn retry state, and harness telemetry/watchdog."""

from __future__ import annotations

import numpy as np
from tinygrad import Context, Tensor
from tinygrad.nn.state import safe_save

from src.chat_engine import GPTEngineManager, sample_logits_np
from src.config import ModelConfig
from src.harness import parse_telemetry_from_output, run_harness_config
from src.model import GPT


def test_top_p_keeps_head_not_tail():
    # Regression test: old tril matrix sampled the tail instead of the head!
    # Token 0 has prob ~0.82, tokens 1..9 share the remaining ~0.18.
    logits = np.full(10, -2.0, dtype=np.float32)
    logits[0] = 2.0
    rng = np.random.default_rng(0)

    samples = [sample_logits_np(logits, temp=1.0, top_k=10, top_p=0.5, rng=rng) for _ in range(50)]
    assert all(tok == 0 for tok in samples)


def test_greedy_and_repetition_penalty():
    logits = np.array([1.0, 3.0, 2.5, -1.0], dtype=np.float32)
    assert sample_logits_np(logits, temp=0.0) == 1

    # Strong repetition penalty on token 1 drops it below token 2
    tok = sample_logits_np(logits, temp=0.0, repetition_penalty=2.0, context_ids=[1])
    assert tok == 2


def test_retry_last_turn_does_not_duplicate_user_prompt(tmp_path):
    cfg = ModelConfig(
        model_size="15M",
        raw_vocab_size=256,
        vocab_size=256,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_len=64,
        use_swiglu=True,
        use_rope=True,
    )
    with Context(TRAINING=0, DEFAULT_FLOAT="float"):
        model = GPT(cfg)
        Tensor.realize(*model.weight_state_dict().values())
        ckpt = tmp_path / "m.safetensors"
        safe_save(model.weight_state_dict(), str(ckpt), metadata=cfg.to_metadata())

    mgr = GPTEngineManager(checkpoint_path=str(ckpt), max_context=64, use_jit=False)
    mgr.max_tokens = 3
    mgr.encode_text = lambda text: [10, 20, 30]
    mgr.decode_tokens = lambda ids: " ".join(map(str, ids))

    list(mgr.generate_stream("hello"))
    assert len(mgr.history) == 2
    assert mgr.history[0].role == "user"
    assert mgr.history[1].role == "assistant"
    assert mgr.history[0].start_pos == 0

    retried = mgr.retry_last_turn()
    assert retried == "hello"
    assert len(mgr.history) == 0
    assert mgr.start_pos == 0

    list(mgr.generate_stream(retried))
    assert len(mgr.history) == 2
    assert [t.role for t in mgr.history] == ["user", "assistant"]


def test_harness_telemetry_parser_and_nonblocking_timeout(tmp_path):
    # Must NOT false-positive NaN on substrings like "maintenance" or "banana"
    clean_log = """
    Running maintenance check on banana dataset...
    === HARNESS TELEMETRY METRICS ===
    {
      "step_time_ms": 120.5,
      "tokens_per_sec": 8000.0,
      "peak_gflops": 50000.0,
      "mfu_pct": 15.15,
      "final_loss": 4.2,
      "nan_detected": false
    }
    =================================
    """
    parsed = parse_telemetry_from_output(clean_log)
    assert parsed["nan_detected"] is False
    assert parsed["arithmetic_intensity"] is None
    assert parsed["status"] == "UNKNOWN"

    nan_log = "Step 2 | Loss: NaN | invalid loss"
    assert parse_telemetry_from_output(nan_log)["nan_detected"] is True

    # Verify non-blocking watchdog kills a silent hanging process cleanly (via timeout_sec=1)
    # Use a bogus config with a short timeout; even if python startup is slow/hangs, timeout works
    cfg = {"MODEL_SIZE": "15M", "NUM_STEPS": 4, "BEAM": 0}
    res = run_harness_config(cfg, timeout_sec=0, save_score=False)
    assert res["status"] == "TIMED_OUT"
    assert res["wait_timeout_detected"] is True

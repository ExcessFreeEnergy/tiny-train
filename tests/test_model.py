"""Tests for model presets, initialization scaling, KV-cache equivalence, and JIT buffer stability."""

from __future__ import annotations

import math

import numpy as np
from tinygrad import Context, Tensor, dtypes
from tinygrad.nn.state import safe_save

from src.chat_engine import GPTEngine
from src.config import ModelConfig
from src.model import GPT


def test_swiglu_presets_and_legacy_fallback(tmp_path):
    c125 = ModelConfig.from_preset("125M", raw_vocab_size=13970, use_swiglu=True)
    c28 = ModelConfig.from_preset("28M", raw_vocab_size=13970, use_swiglu=True)
    c15 = ModelConfig.from_preset("15M", raw_vocab_size=13970, use_swiglu=True)
    assert c125.d_ff == 2048
    assert c28.d_ff == 1408
    assert c15.d_ff == 768

    # Legacy checkpoint without __metadata__ should infer d_ff=3072 from h.0.mlp.w2 shape
    legacy_ckpt = tmp_path / "legacy_125m.safetensors"
    safe_save(
        {
            "wte": Tensor.zeros(14080, 768, dtype=dtypes.bfloat16),
            "h.0.mlp.w13": Tensor.zeros(768, 6144, dtype=dtypes.bfloat16),
            "h.0.mlp.w2": Tensor.zeros(3072, 768, dtype=dtypes.bfloat16),
            "h.11.attn.c_proj": Tensor.zeros(768, 768, dtype=dtypes.bfloat16),
        },
        str(legacy_ckpt),
    )
    loaded_cfg, _ = ModelConfig.from_checkpoint(str(legacy_ckpt))
    assert loaded_cfg.model_size == "125M"
    assert loaded_cfg.d_ff == 3072
    assert loaded_cfg.n_layers == 12
    assert loaded_cfg.use_swiglu is True


def test_residual_weight_init_scaling():
    with Context(DEFAULT_FLOAT="float"):
        cfg = ModelConfig(
            model_size="tiny",
            raw_vocab_size=256,
            vocab_size=256,
            d_model=128,
            n_layers=8,
            n_heads=4,
            d_ff=256,
            max_len=64,
            use_swiglu=True,
            use_rope=True,
        )
        model = GPT(cfg)
        c_attn_std = float(model.h[0].attn.c_attn.numpy().std())
        c_proj_std = float(model.h[0].attn.c_proj.numpy().std())
        w2_std = float(model.h[0].mlp.w2.numpy().std())

        expected_resid = 0.02 / math.sqrt(2 * 8)
        assert abs(c_attn_std - 0.02) < 0.003
        assert abs(c_proj_std - expected_resid) < 0.002
        assert abs(w2_std - expected_resid) < 0.002


def test_kv_cache_matches_full_forward_and_preserves_jit_buffer():
    Tensor.manual_seed(7)
    cfg = ModelConfig(
        model_size="tiny",
        raw_vocab_size=64,
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_len=32,
        use_swiglu=True,
        use_rope=True,
    )
    with Context(TRAINING=0, DEFAULT_FLOAT="float"):
        model = GPT(cfg)
        Tensor.realize(*model.weight_state_dict().values())

        tokens_np = np.array([[3, 11, 25, 7, 19]], dtype=np.int32)
        full_logits = model(Tensor(tokens_np)).numpy()

        engine = GPTEngine(model, max_context=32, use_jit=True)
        cache_ptr_before = model.h[0].attn.cache_kv

        # Prefill 3 tokens, then step token-by-token through @TinyJit
        _ = engine.forward_logits(Tensor(tokens_np[:, :3]), start_pos=0)
        logits_step3 = engine.forward_logits(Tensor(tokens_np[:, 3:4]), start_pos=3)
        logits_step4 = engine.forward_logits(Tensor(tokens_np[:, 4:5]), start_pos=4)

        np.testing.assert_allclose(logits_step3, full_logits[0, 3, :64], atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(logits_step4, full_logits[0, 4, :64], atol=1e-4, rtol=1e-4)

        # reset_cache must keep the same cache_kv buffer object for @TinyJit stability
        model.reset_cache()
        assert model.h[0].attn.cache_kv is cache_ptr_before

        # Run a second prompt through the warm JIT engine and confirm exact match
        tokens2_np = np.array([[9, 2, 14, 31]], dtype=np.int32)
        full_logits2 = model(Tensor(tokens2_np)).numpy()
        _ = engine.forward_logits(Tensor(tokens2_np[:, :2]), start_pos=0)
        _ = engine.forward_logits(Tensor(tokens2_np[:, 2:3]), start_pos=2)
        logits2_step3 = engine.forward_logits(Tensor(tokens2_np[:, 3:4]), start_pos=3)
        np.testing.assert_allclose(logits2_step3, full_logits2[0, 3, :64], atol=1e-4, rtol=1e-4)

"""Tests for first-class LoRA adapters, gradient isolation, and weight merging."""

from __future__ import annotations

import numpy as np
from tinygrad import Context, Tensor, dtypes

from src.config import ModelConfig
from src.model import GPT
from src.optim import MixedPrecisionAdamW


def test_lora_forward_gradients_and_merge():
    with Context(DEFAULT_FLOAT="float"):
        Tensor.manual_seed(11)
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
        model = GPT(cfg)
        Tensor.realize(*model.weight_state_dict().values())
        base_wte = model.wte.numpy().copy()
        base_attn = model.h[0].attn.c_attn.numpy().copy()

        x = Tensor(np.array([[1, 5, 12, 20]], dtype=np.int32))
        y = Tensor(np.array([[5, 12, 20, 3]], dtype=np.int32))
        base_logits = model(x).numpy().copy()

        lora_params = model.attach_lora(rank=4, alpha=8.0, target_modules=["c_attn", "c_proj", "w13", "w2"])
        assert len(lora_params) == 16  # 2 layers * 4 projections * (lora_A + lora_B)
        Tensor.realize(*lora_params)

        # With lora_B initialized to 0, initial output matches base model
        np.testing.assert_allclose(model(x).numpy(), base_logits, atol=1e-6)

        # Train 3 steps; only LoRA adapters should receive gradients and mutate
        opt = MixedPrecisionAdamW(model.named_trainable_parameters(), lr=1e-2, master_weights=False, weight_decay=0.0, n_layers=cfg.n_layers)
        with Context(TRAINING=1):
            for _ in range(3):
                opt.zero_grad()
                logits = model(x)
                loss = logits.reshape(-1, logits.shape[-1]).sparse_categorical_crossentropy(y.flatten())
                grads = loss.gradient(*opt.params)
                assert all(g is not None for g in grads)
                assert model.wte.grad is None
                assert model.h[0].attn.c_attn.grad is None
                _, nodes = opt.schedule_step(Tensor([1e-2], dtype=dtypes.float32), use_accum=False, grads=grads)
                Tensor.realize(*nodes)

        # Base weights remain untouched while LoRA weights changed and output diverges
        np.testing.assert_array_equal(model.wte.numpy(), base_wte)
        np.testing.assert_array_equal(model.h[0].attn.c_attn.numpy(), base_attn)
        lora_logits = model(x).numpy().copy()
        assert np.max(np.abs(lora_logits - base_logits)) > 1e-4

        # Merging LoRA produces identical forward logits without adapters
        model.merge_lora()
        assert not model.h[0].attn.lora
        merged_logits = model(x).numpy()
        np.testing.assert_allclose(merged_logits, lora_logits, atol=1e-5, rtol=1e-5)

"""Tests for gradient accumulation equivalence, FP32 master weights, CE precision, LLRD, warmup, and checkpointing."""

from __future__ import annotations

import copy

import numpy as np
from tinygrad import Context, Tensor, dtypes
from tinygrad.nn.state import load_state_dict

from src.config import ModelConfig
from src.model import GPT
from src.optim import MixedPrecisionAdamW, get_layer_depth
from src.train_production import (
    BatchSampler,
    load_checkpoint,
    make_step_functions,
    save_checkpoint,
    warmup_and_restore,
)


def _tiny_cfg() -> ModelConfig:
    return ModelConfig(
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


def test_grad_accumulation_matches_full_batch():
    with Context(DEFAULT_FLOAT="float"):
        Tensor.manual_seed(123)
        cfg = _tiny_cfg()

        m_full = GPT(cfg)
        Tensor.realize(*m_full.weight_state_dict().values())
        init_weights = {k: v.numpy().copy() for k, v in m_full.weight_state_dict().items()}

        m_accum = GPT(cfg)
        load_state_dict(m_accum, {k: Tensor(v.copy()) for k, v in init_weights.items()}, strict=False)
        Tensor.realize(*m_accum.weight_state_dict().values())

        opt_full = MixedPrecisionAdamW(m_full.named_trainable_parameters(), lr=1e-3, master_weights=False, n_layers=cfg.n_layers)
        opt_accum = MixedPrecisionAdamW(m_accum.named_trainable_parameters(), lr=1e-3, master_weights=False, n_layers=cfg.n_layers)

        _, _, single_fn, _, _ = make_step_functions(m_full, opt_full, grad_accum_steps=1, use_jit=True)
        accum_fn, opt_fn, _, _, step_loss = make_step_functions(m_accum, opt_accum, grad_accum_steps=4, use_jit=True)

        rng = np.random.default_rng(42)
        for _ in range(3):
            x_np = rng.integers(0, 64, size=(8, 8), dtype=np.int32)
            y_np = rng.integers(0, 64, size=(8, 8), dtype=np.int32)
            lr_t = Tensor([1e-3], dtype=dtypes.float32)

            loss_full, gnorm_full = single_fn(Tensor(x_np), Tensor(y_np), lr_t)
            for mb in range(4):
                accum_fn(Tensor(x_np[mb * 2 : (mb + 1) * 2]), Tensor(y_np[mb * 2 : (mb + 1) * 2]))
            loss_acc_val = float(step_loss.item())
            gnorm_acc = opt_fn(lr_t)

            np.testing.assert_allclose(loss_acc_val, float(loss_full.item()), atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(float(gnorm_acc.item()), float(gnorm_full.item()), atol=1e-4, rtol=1e-4)

        for k in init_weights:
            np.testing.assert_allclose(m_accum.weight_state_dict()[k].numpy(), m_full.weight_state_dict()[k].numpy(), atol=1e-5, rtol=1e-5)


def test_bf16_master_weights_avoid_underflow_at_small_lr():
    with Context(DEFAULT_FLOAT="bfloat16"):
        p_master = Tensor.full((4, 4), 1.0, dtype=dtypes.bfloat16).contiguous()
        p_nomaster = Tensor.full((4, 4), 1.0, dtype=dtypes.bfloat16).contiguous()

        opt_master = MixedPrecisionAdamW([("w", p_master)], lr=1e-4, master_weights=True, weight_decay=0.0, clip_norm=0.0, n_layers=1)
        opt_nomaster = MixedPrecisionAdamW([("w", p_nomaster)], lr=1e-4, master_weights=False, weight_decay=0.0, clip_norm=0.0, n_layers=1)

        with Context(TRAINING=1):
            for _ in range(100):
                p_master.grad = Tensor.full((4, 4), 1.0, dtype=dtypes.bfloat16)
                p_nomaster.grad = Tensor.full((4, 4), 1.0, dtype=dtypes.bfloat16)
                _, n1 = opt_master.schedule_step(Tensor([1e-4], dtype=dtypes.float32), use_accum=False)
                _, n2 = opt_nomaster.schedule_step(Tensor([1e-4], dtype=dtypes.float32), use_accum=False)
                Tensor.realize(*n1, *n2)

        # Pure BF16 gets stuck at 1.0 (ULP ~ 7.8e-3), whereas FP32 master weights accumulate to ~0.99
        assert float(p_nomaster.float().mean().item()) == 1.0
        assert float(p_master.float().mean().item()) < 0.995


def test_fp32_cross_entropy_accuracy_on_bf16_logits():
    logits_np = np.random.default_rng(0).normal(0, 2.0, size=(16, 2048)).astype(np.float32)
    targets_np = np.random.default_rng(1).integers(0, 2048, size=(16,), dtype=np.int32)

    # Exact FP64 reference over BF16-rounded logits
    bf16_logits = Tensor(logits_np, dtype=dtypes.bfloat16)
    bf16_np = bf16_logits.float().numpy().astype(np.float64)
    shifted = bf16_np - bf16_np.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    ref_ce = float(-log_probs[np.arange(16), targets_np].mean())

    fp32_ce = float(bf16_logits.float().sparse_categorical_crossentropy(Tensor(targets_np)).item())
    assert abs(fp32_ce - ref_ce) < 1e-4


def test_llrd_and_grad_clipping():
    with Context(DEFAULT_FLOAT="float"):
        cfg = _tiny_cfg()
        model = GPT(cfg)
        Tensor.realize(*model.weight_state_dict().values())

        opt = MixedPrecisionAdamW(
            model.named_trainable_parameters(),
            lr=1e-3,
            clip_norm=0.5,
            use_llrd=True,
            llrd_decay=0.8,
            n_layers=cfg.n_layers,
        )
        depth_map = {name: scale for name, scale in zip(opt.names, opt.lr_scales)}
        assert depth_map["wte"] < depth_map["h.0.attn.c_attn"] < depth_map["h.1.attn.c_attn"] < depth_map["rms_f.weight"]
        assert get_layer_depth("rms_f", cfg.n_layers) == cfg.n_layers + 1

        with Context(TRAINING=1):
            for p in opt.params:
                p.grad = Tensor.full(p.shape, 10.0, dtype=dtypes.float32)
            gnorm, nodes = opt.schedule_step(Tensor([1e-3], dtype=dtypes.float32), use_accum=False)
            Tensor.realize(gnorm, *nodes)
            assert float(gnorm.item()) > 0.5


def test_warmup_and_restore_preserves_weights_and_checkpoint_roundtrip(tmp_path):
    with Context(DEFAULT_FLOAT="bfloat16"):
        Tensor.manual_seed(99)
        cfg = _tiny_cfg()
        model = GPT(cfg)
        Tensor.realize(*model.weight_state_dict().values())
        init_weights = {k: v.float().numpy().copy() for k, v in model.weight_state_dict().items()}

        opt = MixedPrecisionAdamW(model.named_trainable_parameters(), lr=5e-4, master_weights=True, n_layers=cfg.n_layers)
        data = np.random.default_rng(5).integers(0, 64, size=(256,), dtype=np.uint16)
        train_sampler = BatchSampler(data, seq_len=8, seed=1)
        val_sampler = BatchSampler(data, seq_len=8, seed=2)

        accum_fn, opt_fn, single_fn, val_fn, step_loss = make_step_functions(model, opt, grad_accum_steps=2, use_jit=True)
        warmup_and_restore(
            model,
            opt,
            train_sampler,
            val_sampler,
            micro_batch_size=2,
            grad_accum_steps=2,
            max_lr=5e-4,
            accum_fn=accum_fn,
            opt_fn=opt_fn,
            single_fn=single_fn,
            val_fn=val_fn,
            step_loss=step_loss,
        )

        for k, v in model.weight_state_dict().items():
            np.testing.assert_array_equal(v.float().numpy(), init_weights[k])
        assert float(opt.b1_t.item()) == 1.0
        assert float(opt.m[0].abs().sum().item()) == 0.0

        # Take 1 real step, save checkpoint, load into fresh model & optimizer, verify exact match
        xb, yb = train_sampler.next_batch(2)
        accum_fn(Tensor(xb), Tensor(yb))
        xb, yb = train_sampler.next_batch(2)
        accum_fn(Tensor(xb), Tensor(yb))
        _ = opt_fn(Tensor([5e-4], dtype=dtypes.float32))

        ckpt_path = str(tmp_path / "model_tiny_step_1.safetensors")
        save_checkpoint(model, opt, step=1, phase_num=1, dataset_name="tinystories", ckpt_path=ckpt_path)

        loaded_cfg, meta = ModelConfig.from_checkpoint(ckpt_path)
        assert loaded_cfg.d_ff == cfg.d_ff
        assert meta["step"] == "1"

        model2 = GPT(loaded_cfg)
        Tensor.realize(*model2.weight_state_dict().values())
        opt2 = MixedPrecisionAdamW(model2.named_trainable_parameters(), lr=5e-4, master_weights=True, n_layers=cfg.n_layers)
        resumed = load_checkpoint(model2, opt2, ckpt_path)
        assert resumed == 1
        assert float(opt2.b1_t.item()) == float(opt.b1_t.item())
        np.testing.assert_allclose(opt2.m[0].numpy(), opt.m[0].numpy(), atol=1e-6)
        np.testing.assert_allclose(model2.weight_state_dict()["wte"].float().numpy(), model.weight_state_dict()["wte"].float().numpy(), atol=1e-6)


def test_batch_sampler_small_dataset_and_coverage():
    data = np.arange(33, dtype=np.uint16)
    sampler = BatchSampler(data, seq_len=8, seed=0)
    assert sampler.num_blocks == 4
    seen = set()
    for _ in range(2):
        xb, yb = sampler.next_batch(2)
        assert xb.shape == (2, 8)
        np.testing.assert_array_equal(yb, xb + 1)
        seen.update(xb.flatten().tolist())
    assert 0 in seen and len(seen) == 32

    # Tiny dataset shorter than seq_len + 1 should not raise ZeroDivisionError
    tiny_sampler = BatchSampler(np.array([1, 2, 3], dtype=np.uint16), seq_len=8, seed=0)
    xb, yb = copy.copy(tiny_sampler).next_batch(2)
    assert xb.shape == (2, 8) and yb.shape == (2, 8)

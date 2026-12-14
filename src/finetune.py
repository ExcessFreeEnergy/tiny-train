#!/usr/bin/env python3
"""
finetune.py - Mixed-Precision LoRA Fine-Tuning Engine for 15M / 28M / 125M Transformers.
Features:
  - Auto-detects base model architecture from safetensors metadata / tensor shapes
  - First-class LoRA adapters (no broken instance __call__ monkey-patching)
  - FP32 master weights, FP32 gradient accumulation, FP32 cross-entropy, and grad clipping
  - Zero-corruption JIT warmup & clean fused safetensors export
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import datetime
import os
import re
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

sys.setrecursionlimit(50000)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.config import ModelConfig, configure_tinygrad_env, load_json_config, load_vocab_map

_preload_cfg = load_json_config()
configure_tinygrad_env(_preload_cfg)

import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.device import Device
from tinygrad.helpers import DEFAULT_FLOAT
from tinygrad.nn.state import load_state_dict, safe_load, safe_save

from src.model import GPT
from src.optim import MixedPrecisionAdamW
from src.train_production import (
    BatchSampler,
    evaluate_validation,
    get_lr_schedule,
    make_step_functions,
    warmup_and_restore,
)


def save_lora_checkpoint(model: GPT, optimizer: MixedPrecisionAdamW, step: int, rank: int, alpha: float, ckpt_path: str) -> None:
    """Save LoRA adapter weights and optimizer state to safetensors."""
    lora_state = {k: v for k, v in model.weight_state_dict().items() if "lora_A" in k or "lora_B" in k}
    lora_state.update(optimizer.state_dict())
    lora_state["global_step"] = Tensor([step], dtype=dtypes.int32, device="CPU")

    Tensor.realize(*lora_state.values())
    Device[optimizer.device].synchronize()

    os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)
    meta = model.config.to_metadata(step=step, lora_rank=rank, lora_alpha=alpha)
    safe_save(lora_state, ckpt_path, metadata=meta)


def load_lora_checkpoint(model: GPT, optimizer: MixedPrecisionAdamW, ckpt_path: str) -> int:
    """Load saved LoRA adapter weights and optimizer state."""
    state = safe_load(ckpt_path)
    lora_keys = {k for k in model.weight_state_dict() if "lora_A" in k or "lora_B" in k}
    load_state_dict(model, {k: v for k, v in state.items() if k in lora_keys}, strict=False)
    lora_tensors = [v for k, v in model.weight_state_dict().items() if k in lora_keys]
    if lora_tensors:
        Tensor.realize(*lora_tensors)

    resumed_step = 0
    if "global_step" in state:
        resumed_step = int(state["global_step"].cast(dtypes.int32).to("CPU").item())

    restored_buffers = optimizer.load_state_dict(state)
    print(f"✅ Restored {restored_buffers} LoRA optimizer buffer pairs from '{ckpt_path}'", flush=True)
    return resumed_step


def save_fused_checkpoint(model: GPT, output_path: str) -> None:
    """Merge LoRA adapters into base weights and export clean safetensors checkpoint for inference."""
    model.merge_lora()
    clean_state = model.weight_state_dict()
    Tensor.realize(*clean_state.values())
    Device[next(iter(clean_state.values())).device].synchronize()

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    safe_save(clean_state, output_path, metadata=model.config.to_metadata(finetuned=True))
    print(f"💾 Saved fused fine-tuned model checkpoint to '{output_path}'", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mixed-Precision LoRA Fine-Tuning Engine")
    parser.add_argument("--base-checkpoint", type=str, default="checkpoints/model_125m_step_5500.safetensors", help="Base checkpoint path")
    parser.add_argument("--dataset-dir", type=str, default="data/OpenPlatypus", help="Fine-tuning dataset directory")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints_finetuned", help="Output checkpoint directory")
    parser.add_argument("--epochs", type=int, default=2, help="Target fine-tuning epochs")
    parser.add_argument("--total-steps", type=int, default=None, help="Explicit total training steps (overrides epochs)")
    parser.add_argument("--eval-interval", type=int, default=50, help="Steps between validation evaluations")
    parser.add_argument("--val-steps", type=int, default=8, help="Validation micro-batches per eval")
    parser.add_argument("--log-interval", type=int, default=10, help="Steps between training telemetry logs")
    parser.add_argument("--learning-rate", "--lr", type=float, default=3e-4, help="Peak learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument("--clip-norm", type=float, default=1.0, help="Global grad norm clip threshold")
    parser.add_argument("--lora-rank", "-r", type=int, default=8, help="LoRA adapter rank r")
    parser.add_argument("--lora-alpha", "-a", type=float, default=16.0, help="LoRA scaling factor alpha")
    parser.add_argument("--targets", type=str, default="c_attn,c_proj", help="Comma-separated LoRA target modules")
    parser.add_argument("--micro-batch-size", type=int, default=8, help="Micro-batch size per GPU step")
    parser.add_argument("--grad-accum-steps", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--seq-len", type=int, default=256, help="Sequence length for fine-tuning")
    parser.add_argument("--resume", action="store_true", default=False, help="Resume from latest adapter checkpoint")
    parser.add_argument("--resume-path", type=str, default=None, help="Explicit adapter checkpoint path to resume from")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--disable-debug", action="store_true", default=False, help="Disable verbose debugging")
    args = parser.parse_args()

    if args.disable_debug:
        os.environ["DEBUG"] = "0"

    DEFAULT_FLOAT.value = "bfloat16"
    mb = args.micro_batch_size
    ga = args.grad_accum_steps
    eff_batch = mb * ga
    seq_len = args.seq_len

    data_dir = os.path.abspath(args.dataset_dir)
    train_bin = os.path.join(data_dir, "train_trimmed.bin")
    if not os.path.exists(train_bin):
        train_bin = os.path.join(data_dir, "train.bin")
    valid_bin = os.path.join(data_dir, "valid_trimmed.bin")
    if not os.path.exists(valid_bin):
        valid_bin = os.path.join(data_dir, "valid.bin")

    if not os.path.exists(train_bin):
        raise FileNotFoundError(f"Fine-tuning dataset '{train_bin}' not found. Run `uv run python src/prepare_dataset.py` first.")

    train_data = np.memmap(train_bin, dtype=np.uint16, mode="r")
    valid_data = np.memmap(valid_bin, dtype=np.uint16, mode="r") if os.path.exists(valid_bin) else train_data

    tokens_per_step = eff_batch * seq_len
    steps_per_epoch = max(1, len(train_data) // tokens_per_step)
    total_steps = args.total_steps if args.total_steps is not None else steps_per_epoch * args.epochs

    max_lr = args.learning_rate
    min_lr = max_lr * 0.1
    warmup_iters = max(1, int(total_steps * 0.05)) if total_steps > 20 else 0

    if not os.path.exists(args.base_checkpoint):
        raise FileNotFoundError(f"Base model checkpoint '{args.base_checkpoint}' not found.")

    _, _, active_vocab = load_vocab_map(data_dir=data_dir)
    model_cfg, _ = ModelConfig.from_checkpoint(
        args.base_checkpoint,
        fallback_raw_vocab_size=active_vocab,
        fallback_max_len=max(seq_len, 1024),
    )

    model = GPT(model_cfg)
    ckpt_state = safe_load(args.base_checkpoint)
    model_keys = set(model.weight_state_dict().keys())
    load_state_dict(model, {k: v for k, v in ckpt_state.items() if k in model_keys}, strict=False)

    target_list = [t.strip() for t in args.targets.split(",") if t.strip()]
    lora_params = model.attach_lora(rank=args.lora_rank, alpha=args.lora_alpha, target_modules=target_list)
    if not lora_params:
        raise ValueError(f"No LoRA parameters attached for targets={target_list}")

    all_weights = list(model.weight_state_dict().values())
    for w in all_weights:
        w.replace(w.contiguous())
    Tensor.realize(*all_weights)

    total_model_params = model.num_params()
    total_lora_params = sum(p.numel() for p in lora_params)

    print("\n=======================================================", flush=True)
    print(f"🚀 INITIALIZING {model_cfg.model_size} LORA FINE-TUNING ENGINE", flush=True)
    print(f"Base Checkpoint: '{args.base_checkpoint}' (d_model={model.d_model}, d_ff={model.d_ff}, SwiGLU={model.use_swiglu})", flush=True)
    print(f"Dataset: '{data_dir}' ({len(train_data):,} tokens) | Total Steps: {total_steps:,}", flush=True)
    print(f"MB={mb} GA={ga} EffBatch={eff_batch} SeqLen={seq_len}", flush=True)
    print(
        f"LoRA r={args.lora_rank} alpha={args.lora_alpha} targets={target_list} | Trainable={total_lora_params:,} ({total_lora_params / total_model_params * 100:.2f}%)",
        flush=True,
    )
    print("=======================================================\n", flush=True)

    optimizer = MixedPrecisionAdamW(
        model.named_trainable_parameters(),
        lr=max_lr,
        b1=0.9,
        b2=0.95,
        eps=1e-8,
        weight_decay=args.weight_decay,
        clip_norm=args.clip_norm,
        master_weights=True,
        n_layers=model.n_layers,
    )

    size_tag = model_cfg.model_size.lower()
    resumed_step = 0
    ckpt_to_load = args.resume_path
    if not ckpt_to_load and args.resume and os.path.exists(args.checkpoint_dir):
        pattern = re.compile(rf"lora_{re.escape(size_tag)}_step_(\d+)\.safetensors$")
        max_step = -1
        for filename in os.listdir(args.checkpoint_dir):
            match = pattern.match(filename)
            if match and int(match.group(1)) > max_step:
                max_step = int(match.group(1))
                ckpt_to_load = os.path.join(args.checkpoint_dir, filename)

    resumed_opt_snapshot = None
    if ckpt_to_load:
        print(f"🔄 Resuming LoRA state from '{ckpt_to_load}'", flush=True)
        resumed_step = load_lora_checkpoint(model, optimizer, ckpt_to_load)
        resumed_opt_snapshot = {k: v.to("CPU").clone().realize() for k, v in optimizer.state_dict().items()}

    start_step = resumed_step + 1
    use_jit = bool(_preload_cfg.get("JIT", 1))
    device = optimizer.device

    train_sampler = BatchSampler(train_data, seq_len=seq_len, seed=args.seed)
    val_sampler = BatchSampler(valid_data, seq_len=seq_len, seed=args.seed + 10_000)

    accum_fn, opt_fn, single_fn, val_fn, step_loss = make_step_functions(model, optimizer, ga, use_jit=use_jit)
    warmup_and_restore(
        model=model,
        optimizer=optimizer,
        train_sampler=train_sampler,
        val_sampler=val_sampler,
        micro_batch_size=mb,
        grad_accum_steps=ga,
        max_lr=max_lr,
        accum_fn=accum_fn,
        opt_fn=opt_fn,
        single_fn=single_fn,
        val_fn=val_fn,
        step_loss=step_loss,
        resumed_opt_snapshot=resumed_opt_snapshot,
    )

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    start_time = time.time()
    start_datetime = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    last_loss_val = 0.0
    val_loss = 0.0
    steady_time_sec = 0.0
    steady_steps = 0
    window_steps = 0
    window_start = time.perf_counter()

    print("🔥 Starting LoRA Fine-Tuning Loop...\n", flush=True)
    for step in range(start_step, total_steps + 1):
        cur_lr = get_lr_schedule(step, total_steps, warmup_iters, max_lr, min_lr)
        lr_tensor = Tensor([cur_lr], dtype=dtypes.float32, device=device).realize()

        is_log = step == start_step or step == total_steps or step % args.log_interval == 0 or step % args.eval_interval == 0
        if ga > 1:
            for _ in range(ga):
                xb, yb = train_sampler.next_batch(mb)
                accum_fn(Tensor(xb, device=device), Tensor(yb, device=device))
            if is_log:
                last_loss_val = float(step_loss.item())
            grad_norm_t = opt_fn(lr_tensor)
        else:
            xb, yb = train_sampler.next_batch(mb)
            loss_t, grad_norm_t = single_fn(Tensor(xb, device=device), Tensor(yb, device=device), lr_tensor)
            if is_log:
                last_loss_val = float(loss_t.item())

        window_steps += 1
        if is_log:
            Device[device].synchronize()
            dt = time.perf_counter() - window_start
            grad_norm = float(grad_norm_t.item())
            if step > start_step and window_steps > 0 and dt > 0:
                steady_time_sec += dt
                steady_steps += window_steps
                tok_s = (window_steps * tokens_per_step) / dt
                step_ms = (dt / window_steps) * 1000.0
            else:
                tok_s = 0.0
                step_ms = 0.0
            print(
                f"Step {step:5d} / {total_steps} | Loss: {last_loss_val:.4f} | GradNorm: {grad_norm:.3f} | "
                f"LR: {cur_lr:.3e} | Step: {step_ms:.1f}ms | Tok/s: {tok_s:.0f}",
                flush=True,
            )
            window_steps = 0
            window_start = time.perf_counter()

        if step % args.eval_interval == 0 or step == total_steps:
            val_loss = evaluate_validation(val_fn, val_sampler, mb, args.val_steps, device)
            print(f"📊 Validation Loss at step {step}: {val_loss:.4f}", flush=True)
            adapter_ckpt = os.path.join(args.checkpoint_dir, f"lora_{size_tag}_step_{step}.safetensors")
            save_lora_checkpoint(model, optimizer, step, args.lora_rank, args.lora_alpha, adapter_ckpt)
            print(f"💾 Saved LoRA adapter checkpoint: '{adapter_ckpt}'", flush=True)
            Device[device].synchronize()
            window_steps = 0
            window_start = time.perf_counter()

    end_time = time.time()
    total_elapsed = end_time - start_time
    avg_step_ms = (steady_time_sec / steady_steps) * 1000.0 if steady_steps > 0 else 0.0
    print("\n=======================================================", flush=True)
    print(f"🏆 {model_cfg.model_size} LORA FINE-TUNING COMPLETE! ({start_datetime} -> {total_elapsed:.1f}s)", flush=True)
    print(f"Avg Step Time: {avg_step_ms:.2f} ms | Final Loss: {last_loss_val:.4f} | Val Loss: {val_loss:.4f}", flush=True)
    print("=======================================================\n", flush=True)

    fused_model_path = os.path.join(args.checkpoint_dir, f"model_{size_tag}_finetuned.safetensors")
    print("🔗 Merging LoRA adapters into base weights for standalone inference...", flush=True)
    save_fused_checkpoint(model, fused_model_path)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)

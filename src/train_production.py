#!/usr/bin/env python3
"""
train_production.py - Mixed-Precision Production Training Engine for 15M / 28M / 125M Transformers.
Features:
  - True split-@TinyJit gradient accumulation over all micro-batches
  - FP32 master weights, FP32 moments, FP32 cross-entropy, and global gradient norm clipping
  - Multi-phase curriculum progression with clean JIT re-warmup across phase boundaries
  - Zero-corruption JIT warmup & deferred host-device synchronization
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import sys
import time
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

sys.setrecursionlimit(50000)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.config import (
    CurriculumPhase,
    ModelConfig,
    compute_transformer_flops,
    configure_tinygrad_env,
    get_project_root,
    load_json_config,
    load_vocab_map,
    resolve_data_dir,
)

# Preload tinygrad env vars before importing tinygrad
_preload_cfg: dict[str, Any] = {}
for _i, _arg in enumerate(sys.argv):
    if _arg == "--config" and _i + 1 < len(sys.argv):
        _preload_cfg = load_json_config(sys.argv[_i + 1])
        break
if not _preload_cfg:
    _preload_cfg = load_json_config()

configure_tinygrad_env(_preload_cfg)

import numpy as np
from tinygrad import Context, Tensor, TinyJit, dtypes
from tinygrad.device import Device
from tinygrad.helpers import DEFAULT_FLOAT
from tinygrad.nn.state import load_state_dict, safe_load, safe_save

from src.model import GPT
from src.optim import MixedPrecisionAdamW


class BatchSampler:
    """Deterministic block-shuffled memmap batch sampler covering all tokens without skipping."""

    def __init__(self, data: np.ndarray, seq_len: int, seed: int = 42):
        self.data = data
        self.seq_len = seq_len
        self.seed = seed
        self.epoch = 0
        self.cursor = 0
        self.num_blocks = max(0, (len(data) - 1) // seq_len)
        self.order = self._make_order(self.epoch)

    def _make_order(self, epoch: int) -> np.ndarray:
        if self.num_blocks <= 0:
            return np.zeros((1,), dtype=np.int64)
        rng = np.random.default_rng(self.seed + epoch)
        return rng.permutation(self.num_blocks)

    def next_batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        if self.num_blocks <= 0:
            # Tiny synthetic fallback if dataset is shorter than seq_len + 1
            reps = (self.seq_len + 1 + max(1, len(self.data) - 1)) // max(1, len(self.data))
            tiled = np.tile(self.data, max(2, reps))[: self.seq_len + 1].astype(np.int32)
            x = np.broadcast_to(tiled[:-1], (batch_size, self.seq_len)).copy()
            y = np.broadcast_to(tiled[1:], (batch_size, self.seq_len)).copy()
            return x, y

        x_out = np.empty((batch_size, self.seq_len), dtype=np.int32)
        y_out = np.empty((batch_size, self.seq_len), dtype=np.int32)
        for i in range(batch_size):
            if self.cursor >= self.num_blocks:
                self.epoch += 1
                self.order = self._make_order(self.epoch)
                self.cursor = 0
            start = int(self.order[self.cursor]) * self.seq_len
            self.cursor += 1
            chunk = self.data[start : start + self.seq_len + 1].astype(np.int32)
            x_out[i] = chunk[:-1]
            y_out[i] = chunk[1:]
        return x_out, y_out


def get_lr_schedule(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    """Cosine decay with linear warmup (1-indexed step in [1, total_steps])."""
    if total_steps <= 1:
        return max_lr
    if warmup_steps > 0 and step <= warmup_steps:
        return max_lr * step / warmup_steps
    if step >= total_steps:
        return min_lr
    denom = max(1, total_steps - max(0, warmup_steps))
    decay_ratio = (step - max(0, warmup_steps)) / denom
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def load_dataset_split(
    dataset_name: str,
    data_dir_override: str | None,
    fallback_vocab_size: int,
) -> tuple[np.ndarray, np.ndarray, int, str]:
    data_dir = resolve_data_dir(dataset_name, data_dir_override)
    train_bin = os.path.join(data_dir, "train_trimmed.bin")
    if not os.path.exists(train_bin):
        train_bin = os.path.join(data_dir, "train.bin")

    valid_bin = os.path.join(data_dir, "valid_trimmed.bin")
    if not os.path.exists(valid_bin):
        valid_bin = os.path.join(data_dir, "valid.bin")

    _, _, active_vocab = load_vocab_map(dataset_name, data_dir=data_dir)
    vocab_size = active_vocab if active_vocab is not None else fallback_vocab_size

    if os.path.exists(train_bin):
        print(f"📦 Loading training dataset ({dataset_name}): '{train_bin}'", flush=True)
        train_data = np.memmap(train_bin, dtype=np.uint16, mode="r")
    else:
        print(f"⚠️ Training binary '{train_bin}' not found. Using deterministic synthetic tokens...", flush=True)
        rng = np.random.default_rng(12345)
        train_data = rng.integers(0, vocab_size, size=(2_000_000,), dtype=np.uint16)

    if os.path.exists(valid_bin):
        valid_data = np.memmap(valid_bin, dtype=np.uint16, mode="r")
    else:
        valid_data = train_data

    return train_data, valid_data, vocab_size, data_dir


def build_curriculum_phases(args: argparse.Namespace, config: dict[str, Any]) -> tuple[list[CurriculumPhase], dict[str, Any]]:
    curriculum_data = None
    if not args.no_curriculum:
        curr_path = args.curriculum
        if not curr_path:
            candidate = os.path.join(get_project_root(), f"conf/curriculum_{args.model_size}.json")
            if os.path.exists(candidate):
                curr_path = candidate
        if curr_path and os.path.exists(curr_path):
            with open(curr_path) as f:
                curriculum_data = json.load(f)
            print(f"📜 Loaded curriculum configuration: '{curr_path}'", flush=True)

    merged = dict(config)
    if curriculum_data:
        for k, v in curriculum_data.items():
            if k != "phases":
                merged[k.upper()] = v

    raw_phases = curriculum_data.get("phases", []) if curriculum_data else []
    default_mb = args.micro_batch_size or int(merged.get("MICRO_BATCH_SIZE", merged.get("BATCH_SIZE", 16)))
    default_ga = args.grad_accum_steps or int(merged.get("GRAD_ACCUMULATION_STEPS", 4))
    default_seq = args.seq_len or int(merged.get("SEQUENCE_LENGTH", 256))
    default_ds = args.dataset or str(merged.get("DATASET", "tinystories"))
    default_lr = args.learning_rate if args.learning_rate is not None else float(merged.get("PEAK_LEARNING_RATE", merged.get("LEARNING_RATE", 3e-4)))

    phases: list[CurriculumPhase] = []
    if raw_phases:
        for idx, p in enumerate(raw_phases):
            p_steps = int(p.get("steps", 500))
            phases.append(
                CurriculumPhase(
                    phase=int(p.get("phase", idx + 1)),
                    name=str(p.get("name", f"Phase {idx + 1}")),
                    steps=p_steps,
                    sequence_length=args.seq_len or int(p.get("sequence_length", default_seq)),
                    micro_batch_size=args.micro_batch_size or int(p.get("micro_batch_size", default_mb)),
                    grad_accumulation_steps=args.grad_accum_steps or int(p.get("grad_accumulation_steps", default_ga)),
                    dataset=args.dataset or p.get("dataset", default_ds),
                    data_dir=args.data_dir or p.get("data_dir"),
                    learning_rate=args.learning_rate if args.learning_rate is not None else p.get("learning_rate", default_lr),
                    warmup_steps=args.warmup_steps if args.warmup_steps is not None else p.get("warmup_steps"),
                )
            )
        if args.total_steps is not None:
            # Cap or trim phases proportionally to match explicit --total-steps
            remaining = args.total_steps
            capped: list[CurriculumPhase] = []
            for p in phases:
                if remaining <= 0:
                    break
                take = min(p.steps, remaining)
                p.steps = take
                capped.append(p)
                remaining -= take
            if remaining > 0 and capped:
                capped[-1].steps += remaining
            phases = capped
    else:
        steps = args.total_steps if args.total_steps is not None else int(merged.get("NUM_STEPS", 500))
        phases.append(
            CurriculumPhase(
                phase=1,
                name="Single Phase",
                steps=steps,
                sequence_length=default_seq,
                micro_batch_size=default_mb,
                grad_accumulation_steps=default_ga,
                dataset=default_ds,
                data_dir=args.data_dir,
                learning_rate=default_lr,
                warmup_steps=args.warmup_steps,
            )
        )

    return phases, merged


def save_checkpoint(model: GPT, optimizer: MixedPrecisionAdamW, step: int, phase_num: int, dataset_name: str, ckpt_path: str) -> None:
    state: dict[str, Tensor] = {}
    state.update(model.weight_state_dict())
    state.update(optimizer.state_dict())
    state["global_step"] = Tensor([step], dtype=dtypes.int32, device="CPU")

    Tensor.realize(*state.values())
    Device[optimizer.device].synchronize()

    meta = model.config.to_metadata(step=step, phase=phase_num, dataset=dataset_name)
    safe_save(state, ckpt_path, metadata=meta)
    print(f"💾 Checkpoint saved to '{ckpt_path}' (step {step})", flush=True)


def load_checkpoint(model: GPT, optimizer: MixedPrecisionAdamW, ckpt_path: str) -> int:
    state = safe_load(ckpt_path)
    model_keys = set(model.weight_state_dict().keys())
    model_state = {k: v for k, v in state.items() if k in model_keys}
    load_state_dict(model, model_state, strict=False)
    Tensor.realize(*model.weight_state_dict().values())

    resumed_step = 0
    if "global_step" in state:
        resumed_step = int(state["global_step"].cast(dtypes.int32).to("CPU").item())

    restored_opt = optimizer.load_state_dict(state)
    if restored_opt > 0:
        print(f"✅ Restored {restored_opt} optimizer momentum/variance buffer pairs", flush=True)
    else:
        print("⚠️ Checkpoint lacks optimizer buffers; moments start from zero.", flush=True)
    return resumed_step


def make_step_functions(model: GPT, optimizer: MixedPrecisionAdamW, grad_accum_steps: int, use_jit: bool):
    """Build split-@TinyJit step functions and persistent FP32 micro-loss accumulator."""
    device = optimizer.device
    step_loss = Tensor.zeros((), dtype=dtypes.float32, device=device).contiguous().is_param_(False).realize()

    def _accum_step(x_m: Tensor, y_m: Tensor) -> Tensor:
        logits = model(x_m)
        flat_logits = logits.reshape(-1, logits.shape[-1]).float()
        loss = flat_logits.sparse_categorical_crossentropy(y_m.flatten()) / grad_accum_steps
        grads = loss.gradient(*optimizer.params)
        acc_nodes = optimizer.accumulate_grads(grads)
        loss_node = step_loss.assign(step_loss + loss.detach())
        Tensor.realize(*acc_nodes, loss_node)
        return step_loss

    def _opt_step(lr_tensor: Tensor) -> Tensor:
        grad_norm, opt_nodes = optimizer.schedule_step(lr_tensor, use_accum=True)
        zero_loss = step_loss.assign(Tensor.zeros_like(step_loss))
        Tensor.realize(grad_norm, *opt_nodes, zero_loss)
        return grad_norm

    def _single_step(x_m: Tensor, y_m: Tensor, lr_tensor: Tensor) -> tuple[Tensor, Tensor]:
        optimizer.zero_grad()
        logits = model(x_m)
        flat_logits = logits.reshape(-1, logits.shape[-1]).float()
        loss = flat_logits.sparse_categorical_crossentropy(y_m.flatten())
        grads = loss.gradient(*optimizer.params)
        grad_norm, opt_nodes = optimizer.schedule_step(lr_tensor, use_accum=False, grads=grads)
        Tensor.realize(loss, grad_norm, *opt_nodes)
        return loss, grad_norm

    def _val_step(x_m: Tensor, y_m: Tensor) -> Tensor:
        logits = model(x_m)
        flat_logits = logits.reshape(-1, logits.shape[-1]).float()
        return flat_logits.sparse_categorical_crossentropy(y_m.flatten()).realize()

    if use_jit:
        accum_fn = TinyJit(Context(TRAINING=1)(_accum_step))
        opt_fn = TinyJit(Context(TRAINING=1)(_opt_step))
        single_fn = TinyJit(Context(TRAINING=1)(_single_step))
        val_fn = TinyJit(Context(TRAINING=0)(_val_step))
    else:
        accum_fn = Context(TRAINING=1)(_accum_step)
        opt_fn = Context(TRAINING=1)(_opt_step)
        single_fn = Context(TRAINING=1)(_single_step)
        val_fn = Context(TRAINING=0)(_val_step)

    return accum_fn, opt_fn, single_fn, val_fn, step_loss


def warmup_and_restore(
    model: GPT,
    optimizer: MixedPrecisionAdamW,
    train_sampler: BatchSampler,
    val_sampler: BatchSampler,
    micro_batch_size: int,
    grad_accum_steps: int,
    max_lr: float,
    accum_fn,
    opt_fn,
    single_fn,
    val_fn,
    step_loss: Tensor,
    resumed_opt_snapshot: dict[str, Tensor] | None = None,
) -> float:
    """Compile JIT graphs on 2 warmup steps, then restore exact initial weights & optimizer state."""
    device = optimizer.device
    weight_dict = model.weight_state_dict()
    orig_weights = {k: v.to("CPU").clone().realize() for k, v in weight_dict.items()}
    if resumed_opt_snapshot is None:
        orig_opt = None
    else:
        orig_opt = resumed_opt_snapshot

    w_start = time.time()
    for _ in range(2):
        w_lr = Tensor([max_lr], dtype=dtypes.float32, device=device).realize()
        if grad_accum_steps > 1:
            for _ in range(grad_accum_steps):
                xb, yb = train_sampler.next_batch(micro_batch_size)
                accum_fn(Tensor(xb, device=device), Tensor(yb, device=device))
            loss_val = float(step_loss.item())
            _ = opt_fn(w_lr)
        else:
            xb, yb = train_sampler.next_batch(micro_batch_size)
            w_loss, _ = single_fn(Tensor(xb, device=device), Tensor(yb, device=device), w_lr)
            loss_val = float(w_loss.item())

        if math.isnan(loss_val) or math.isinf(loss_val):
            raise RuntimeError(f"JIT warmup produced invalid loss: {loss_val}")

        vx, vy = val_sampler.next_batch(micro_batch_size)
        _ = val_fn(Tensor(vx, device=device), Tensor(vy, device=device))

    Device[device].synchronize()

    # Restore exact weights in-place so @TinyJit buffer pointers stay valid
    restored_weights = [v.assign(orig_weights[k].to(v.device)) for k, v in weight_dict.items()]
    Tensor.realize(*restored_weights)

    if orig_opt is not None:
        optimizer.load_state_dict(orig_opt)
    else:
        optimizer.reset_state()

    step_loss.assign(Tensor.zeros_like(step_loss)).realize()
    Device[device].synchronize()
    del orig_weights

    # Rewind samplers so Step 1 starts at epoch 0 cursor 0
    train_sampler.epoch = 0
    train_sampler.cursor = 0
    train_sampler.order = train_sampler._make_order(0)
    val_sampler.epoch = 0
    val_sampler.cursor = 0
    val_sampler.order = val_sampler._make_order(0)

    elapsed = time.time() - w_start
    sys.stderr.write(f"[train_production.py] JIT Warmup complete in {elapsed:.2f}s\n")
    return elapsed


def evaluate_validation(val_fn, val_sampler: BatchSampler, micro_batch_size: int, val_steps: int, device: str) -> float:
    total = 0.0
    for _ in range(val_steps):
        xv, yv = val_sampler.next_batch(micro_batch_size)
        v_loss = val_fn(Tensor(xv, device=device), Tensor(yv, device=device))
        total += float(v_loss.item())
    return total / max(1, val_steps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mixed-Precision Production Transformer Trainer")
    parser.add_argument("--model-size", choices=["15M", "28M", "125M"], default="125M", help="Target model parameter scale")
    parser.add_argument("--total-steps", type=int, default=None, help="Total training steps (overrides curriculum sum if set)")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Directory to save model checkpoints")
    parser.add_argument("--eval-interval", type=int, default=None, help="Steps between validation evaluations")
    parser.add_argument("--log-interval", type=int, default=10, help="Steps between training telemetry syncs/logs")
    parser.add_argument("--val-steps", "--eval-steps", type=int, default=None, help="Validation micro-batches per eval")
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience (0 to disable)")
    parser.add_argument("--config", type=str, default=None, help="Path to JSON configuration file")
    parser.add_argument("--curriculum", type=str, default=None, help="Path to curriculum JSON file")
    parser.add_argument("--no-curriculum", action="store_true", default=False, help="Disable curriculum auto-loading")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset alias (tinystories, fineweb, fineweb-edu, ...)")
    parser.add_argument("--data-dir", type=str, default=None, help="Explicit data directory override")
    parser.add_argument("--micro-batch-size", type=int, default=None, help="Override micro-batch size")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Override gradient accumulation steps")
    parser.add_argument("--seq-len", type=int, default=None, help="Override sequence length")
    parser.add_argument("--learning-rate", "--lr", type=float, default=None, help="Override peak learning rate")
    parser.add_argument("--warmup-steps", type=int, default=None, help="Override warmup step count")
    parser.add_argument("--weight-decay", type=float, default=None, help="Override AdamW weight decay (default 0.1)")
    parser.add_argument("--clip-norm", type=float, default=None, help="Global gradient norm clip threshold (default 1.0, 0 disables)")
    parser.add_argument("--use-llrd", action="store_true", default=None, help="Enable Layer-wise Learning Rate Decay (LLRD)")
    parser.add_argument("--no-llrd", action="store_false", dest="use_llrd", help="Disable LLRD")
    parser.add_argument("--llrd-decay", "--llrd-gamma", type=float, default=None, help="LLRD decay factor gamma")
    parser.add_argument("--master-weights", action="store_true", default=None, help="Enable FP32 master weights")
    parser.add_argument("--no-master-weights", action="store_false", dest="master_weights", help="Disable FP32 master weights")
    parser.add_argument("--stochastic-round", action="store_true", default=False, help="Use stochastic BF16 rounding when master weights are disabled")
    parser.add_argument("--resume", action="store_true", default=False, help="Resume from latest checkpoint in checkpoint-dir")
    parser.add_argument("--resume-path", type=str, default=None, help="Explicit checkpoint path to resume from")
    parser.add_argument("--init-weights-path", "--init-weights", type=str, default=None, help="Load initial model weights (step counter starts at 1)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--no-save", action="store_true", default=False, help="Skip saving checkpoints (useful for benchmarking)")
    parser.add_argument("--disable-debug", "--no-debug", action="store_true", default=False, help="Disable verbose step logging")
    parser.add_argument("--debug-level", "--debug", type=int, default=None, help="Set tinygrad DEBUG level")
    args = parser.parse_args()

    disable_debug = args.disable_debug or args.debug_level == 0 or os.environ.get("DEBUG") == "0"
    if args.debug_level is not None:
        os.environ["DEBUG"] = str(args.debug_level)
    elif disable_debug:
        os.environ["DEBUG"] = "0"

    config = load_json_config(args.config)
    phases, config = build_curriculum_phases(args, config)
    total_steps = sum(p.steps for p in phases)

    checkpoint_dir = args.checkpoint_dir or str(config.get("CHECKPOINT_DIR", "checkpoints"))
    eval_interval = args.eval_interval if args.eval_interval is not None else int(config.get("EVAL_INTERVAL", 50))
    patience = args.patience if args.patience is not None else int(config.get("PATIENCE", 10))
    val_steps = args.val_steps if args.val_steps is not None else int(config.get("VAL_STEPS", 32))
    use_llrd = args.use_llrd if args.use_llrd is not None else bool(config.get("USE_LLRD", 0))
    llrd_decay = args.llrd_decay if args.llrd_decay is not None else float(config.get("LLRD_DECAY", config.get("LLRD_GAMMA", 0.9)))
    weight_decay = args.weight_decay if args.weight_decay is not None else float(config.get("WEIGHT_DECAY", 0.1))
    clip_norm = args.clip_norm if args.clip_norm is not None else float(config.get("CLIP_NORM", 1.0))
    master_weights = args.master_weights if args.master_weights is not None else bool(config.get("MASTER_WEIGHTS", 1))
    use_jit = bool(config.get("JIT", 1))
    use_swiglu = bool(config.get("USE_SWIGLU", 1))
    use_rope = bool(config.get("USE_ROPE", 1))
    pad_vocab_mult = int(config.get("PAD_VOCAB_MULTIPLE", 128))
    pad_vocab_p2 = bool(config.get("PAD_VOCAB_POWER_OF_2", 0))

    default_float_str = str(config.get("DEFAULT_FLOAT", "BFLOAT16")).upper()
    if default_float_str in ("HALF", "FLOAT16"):
        DEFAULT_FLOAT.value = "half"
    elif default_float_str == "BFLOAT16":
        DEFAULT_FLOAT.value = "bfloat16"
    else:
        DEFAULT_FLOAT.value = "float"

    # Load initial dataset to get active vocabulary size
    first_ds = phases[0].dataset or "tinystories"
    train_data, valid_data, dataset_vocab_size, _ = load_dataset_split(first_ds, phases[0].data_dir, int(config.get("VOCAB_SIZE", 13970)))

    max_seq_len = max(max(p.sequence_length for p in phases), 512)
    explicit_d_ff = int(config["D_FF"]) if "D_FF" in config and args.no_curriculum and not use_swiglu else None
    model_cfg = ModelConfig.from_preset(
        model_size=args.model_size,
        raw_vocab_size=dataset_vocab_size,
        max_len=max_seq_len,
        use_swiglu=use_swiglu,
        use_rope=use_rope,
        d_ff=explicit_d_ff,
        pad_vocab_multiple=pad_vocab_mult,
        pad_vocab_power_of_2=pad_vocab_p2,
    )

    model = GPT(model_cfg)
    params = model.trainable_parameters()
    for p in params:
        p.replace(p.contiguous())
    Tensor.realize(*params)
    param_count = model.num_params()

    first_lr = phases[0].learning_rate or float(config.get("LEARNING_RATE", 3e-4))
    optimizer = MixedPrecisionAdamW(
        model.named_trainable_parameters(),
        lr=first_lr,
        b1=0.9,
        b2=0.95,
        eps=1e-8,
        weight_decay=weight_decay,
        clip_norm=clip_norm,
        master_weights=master_weights,
        stochastic_round=args.stochastic_round,
        use_llrd=use_llrd,
        llrd_decay=llrd_decay,
        n_layers=model.n_layers,
    )

    # Checkpoint resume or weight initialization
    resumed_step = 0
    ckpt_path_to_load = args.resume_path
    if not ckpt_path_to_load and args.resume and os.path.exists(checkpoint_dir):
        pattern = re.compile(rf"model_{args.model_size.lower()}_step_(\d+)\.safetensors$")
        max_step = -1
        for filename in os.listdir(checkpoint_dir):
            match = pattern.match(filename)
            if match and int(match.group(1)) > max_step:
                max_step = int(match.group(1))
                ckpt_path_to_load = os.path.join(checkpoint_dir, filename)

    resumed_opt_snapshot: dict[str, Tensor] | None = None
    if ckpt_path_to_load:
        if not os.path.exists(ckpt_path_to_load):
            raise FileNotFoundError(f"Checkpoint file '{ckpt_path_to_load}' not found.")
        print(f"🔄 Resuming training from checkpoint: '{ckpt_path_to_load}'", flush=True)
        loaded_step = load_checkpoint(model, optimizer, ckpt_path_to_load)
        if loaded_step > 0:
            resumed_step = loaded_step
        else:
            match = re.search(r"_step_(\d+)\.safetensors$", ckpt_path_to_load)
            if match:
                resumed_step = int(match.group(1))
        resumed_opt_snapshot = {k: v.to("CPU").clone().realize() for k, v in optimizer.state_dict().items()}
    elif args.init_weights_path:
        if not os.path.exists(args.init_weights_path):
            raise FileNotFoundError(f"Initial weights file '{args.init_weights_path}' not found.")
        print(f"🌱 Initializing weights from: '{args.init_weights_path}'", flush=True)
        init_state = safe_load(args.init_weights_path)
        model_keys = set(model.weight_state_dict().keys())
        load_state_dict(model, {k: v for k, v in init_state.items() if k in model_keys}, strict=False)
        Tensor.realize(*model.weight_state_dict().values())
        optimizer.reset_state()
        resumed_step = 0

    start_step = resumed_step + 1
    start_time = time.time()
    start_datetime = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print("\n=======================================================", flush=True)
    print(f"🚀 PRODUCTION TRAINER INITIALIZED ({args.model_size})", flush=True)
    print(f"Start Time: {start_datetime} | Phases: {len(phases)} | Total Steps: {total_steps}", flush=True)
    print(f"Params: {param_count:,} | d_model={model.d_model} d_ff={model.d_ff} | Vocab: {model.vocab_size} (raw {model.raw_vocab_size})", flush=True)
    print(
        f"Precision: {default_float_str} | Master FP32: {master_weights} | SwiGLU: {use_swiglu} | RoPE: {use_rope} | BEAM: {os.environ.get('BEAM', '0')}",
        flush=True,
    )
    print(f"AdamW: wd={weight_decay} clip={clip_norm} LLRD={use_llrd} (gamma={llrd_decay})", flush=True)
    print("=======================================================\n", flush=True)

    if not args.no_save:
        os.makedirs(checkpoint_dir, exist_ok=True)

    device = optimizer.device
    steady_time_sec = 0.0
    steady_steps = 0
    steady_tokens = 0
    steady_flops = 0.0
    last_loss_val = 0.0
    last_grad_norm = 0.0
    val_loss: float | None = None
    best_val_loss = float("inf")
    patience_counter = 0
    nan_detected = False
    stop_early = False

    # Build phase step boundaries
    phase_bounds: list[tuple[int, int, CurriculumPhase]] = []
    cur_start = 1
    for p in phases:
        cur_end = cur_start + p.steps - 1
        phase_bounds.append((cur_start, cur_end, p))
        cur_start = cur_end + 1

    active_ds = first_ds
    for p_start, p_end, phase in phase_bounds:
        if stop_early or start_step > p_end:
            continue

        phase_begin = max(start_step, p_start)
        phase_ds = phase.dataset or first_ds
        if phase_ds != active_ds or phase.data_dir is not None:
            train_data, valid_data, _, _ = load_dataset_split(phase_ds, phase.data_dir, model.raw_vocab_size)
            active_ds = phase_ds

        mb = phase.micro_batch_size
        ga = phase.grad_accumulation_steps
        seq_len = phase.sequence_length
        eff_batch = mb * ga
        phase_max_lr = phase.learning_rate if phase.learning_rate is not None else first_lr
        phase_min_lr = phase_max_lr * 0.1
        phase_warmup = phase.warmup_steps if phase.warmup_steps is not None else max(1, int(phase.steps * 0.05))
        if phase.steps <= 20 and phase.warmup_steps is None:
            phase_warmup = 0

        print(
            f"📌 Phase {phase.phase} ({phase.name}): steps {phase_begin}..{p_end} | "
            f"MB={mb} GA={ga} (Eff={eff_batch}) SeqLen={seq_len} LR={phase_max_lr:.3e} Dataset={phase_ds}",
            flush=True,
        )

        train_sampler = BatchSampler(train_data, seq_len=seq_len, seed=args.seed + phase.phase)
        val_sampler = BatchSampler(valid_data, seq_len=seq_len, seed=args.seed + 10_000 + phase.phase)

        accum_fn, opt_fn, single_fn, val_fn, step_loss = make_step_functions(model, optimizer, ga, use_jit=use_jit)
        warmup_and_restore(
            model=model,
            optimizer=optimizer,
            train_sampler=train_sampler,
            val_sampler=val_sampler,
            micro_batch_size=mb,
            grad_accum_steps=ga,
            max_lr=phase_max_lr,
            accum_fn=accum_fn,
            opt_fn=opt_fn,
            single_fn=single_fn,
            val_fn=val_fn,
            step_loss=step_loss,
            resumed_opt_snapshot=resumed_opt_snapshot if phase_begin == start_step else None,
        )
        resumed_opt_snapshot = None

        flops_per_step = compute_transformer_flops(model.config, param_count, eff_batch, seq_len)
        window_steps = 0
        window_start_time = time.perf_counter()

        for step in range(phase_begin, p_end + 1):
            local_step = step - p_start + 1
            cur_lr = get_lr_schedule(local_step, phase.steps, phase_warmup, phase_max_lr, phase_min_lr)
            lr_tensor = Tensor([cur_lr], dtype=dtypes.float32, device=device).realize()

            is_log_step = step == phase_begin or step == p_end or step % args.log_interval == 0 or step % eval_interval == 0

            if ga > 1:
                for _ in range(ga):
                    xb, yb = train_sampler.next_batch(mb)
                    accum_fn(Tensor(xb, device=device), Tensor(yb, device=device))
                if is_log_step:
                    # step_loss is already realized by final accum_step; reading before opt_fn avoids extra copy
                    last_loss_val = float(step_loss.item())
                grad_norm_t = opt_fn(lr_tensor)
            else:
                xb, yb = train_sampler.next_batch(mb)
                loss_t, grad_norm_t = single_fn(Tensor(xb, device=device), Tensor(yb, device=device), lr_tensor)
                if is_log_step:
                    last_loss_val = float(loss_t.item())

            window_steps += 1

            # Sync at step 1 (exclude 1st step overhead from steady-state benchmark), log steps, and eval/end steps
            if step == phase_begin and p_end > phase_begin:
                Device[device].synchronize()
                last_grad_norm = float(grad_norm_t.item())
                if math.isnan(last_loss_val) or math.isinf(last_loss_val):
                    nan_detected = True
                    raise RuntimeError(f"NaN/Inf loss detected at step {step}: {last_loss_val}")
                if not disable_debug:
                    print(
                        f"Step {step:6d} / {total_steps} | Loss: {last_loss_val:.4f} | GradNorm: {last_grad_norm:.3f} | LR: {cur_lr:.3e}",
                        flush=True,
                    )
                window_steps = 0
                window_start_time = time.perf_counter()
            elif is_log_step:
                Device[device].synchronize()
                window_dt = time.perf_counter() - window_start_time
                last_grad_norm = float(grad_norm_t.item())

                if math.isnan(last_loss_val) or math.isinf(last_loss_val):
                    nan_detected = True
                    raise RuntimeError(f"NaN/Inf loss detected at step {step}: {last_loss_val}")

                if window_steps > 0 and window_dt > 0:
                    steady_time_sec += window_dt
                    steady_steps += window_steps
                    steady_tokens += window_steps * eff_batch * seq_len
                    steady_flops += window_steps * flops_per_step
                    tok_sec = (window_steps * eff_batch * seq_len) / window_dt
                    step_ms_win = (window_dt / window_steps) * 1000.0
                else:
                    tok_sec = 0.0
                    step_ms_win = 0.0

                if not disable_debug:
                    print(
                        f"Step {step:6d} / {total_steps} | Loss: {last_loss_val:.4f} | GradNorm: {last_grad_norm:.3f} | "
                        f"LR: {cur_lr:.3e} | Step: {step_ms_win:.1f}ms | Tok/s: {tok_sec:.0f}",
                        flush=True,
                    )
                window_steps = 0
                window_start_time = time.perf_counter()

            # Validation & Checkpointing
            if step % eval_interval == 0 or step == total_steps:
                val_loss = evaluate_validation(val_fn, val_sampler, mb, val_steps, device)
                eval_tokens = val_steps * mb * seq_len
                print(f"📊 Validation Loss at step {step} ({val_steps} steps | {eval_tokens:,} tokens): {val_loss:.4f}", flush=True)

                if not args.no_save:
                    ckpt_path = os.path.join(checkpoint_dir, f"model_{args.model_size.lower()}_step_{step}.safetensors")
                    save_checkpoint(model, optimizer, step, phase.phase, phase_ds, ckpt_path)

                if patience > 0:
                    if val_loss < best_val_loss - 1e-4:
                        best_val_loss = val_loss
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        print(f"⚠️ Validation did not improve (best: {best_val_loss:.4f}). Patience: {patience_counter}/{patience}", flush=True)
                        if patience_counter >= patience:
                            print(f"🛑 Early stopping triggered at step {step}.", flush=True)
                            stop_early = True
                            break

                # Exclude eval/save duration from training throughput window
                Device[device].synchronize()
                window_steps = 0
                window_start_time = time.perf_counter()

    avg_step_ms = (steady_time_sec / steady_steps) * 1000.0 if steady_steps > 0 else 0.0
    avg_tokens_per_sec = (steady_tokens / steady_time_sec) if steady_time_sec > 0 else 0.0
    last_phase = phases[-1]
    last_eff_batch = last_phase.micro_batch_size * last_phase.grad_accumulation_steps
    avg_samples_per_sec = avg_tokens_per_sec / max(1, last_phase.sequence_length)
    avg_gflops = ((steady_flops / steady_time_sec) / 1e9) if steady_time_sec > 0 else 0.0
    avg_mfu = (avg_gflops / 330_000.0) * 100.0

    end_time = time.time()
    end_datetime = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_elapsed_sec = end_time - start_time
    total_elapsed_formatted = str(datetime.timedelta(seconds=round(total_elapsed_sec)))

    telemetry = {
        "start_time": start_datetime,
        "end_time": end_datetime,
        "total_elapsed_sec": round(total_elapsed_sec, 2),
        "total_elapsed_formatted": total_elapsed_formatted,
        "step_time_ms": round(avg_step_ms, 3),
        "tokens_per_sec": round(avg_tokens_per_sec, 1),
        "samples_per_sec": round(avg_samples_per_sec, 2),
        "peak_gflops": round(avg_gflops, 1),
        "mfu_pct": round(avg_mfu, 2),
        "final_loss": round(last_loss_val, 4),
        "grad_norm": round(last_grad_norm, 4),
        "nan_detected": nan_detected,
        "jit_active": use_jit,
        "llrd_active": use_llrd,
        "llrd_decay": llrd_decay if use_llrd else 1.0,
        "micro_batch_size": last_phase.micro_batch_size,
        "grad_accumulation_steps": last_phase.grad_accumulation_steps,
        "effective_batch_size": last_eff_batch,
        "sequence_length": last_phase.sequence_length,
        "padded_vocab_size": model.vocab_size,
        "num_params": param_count,
        "val_loss": round(val_loss, 4) if val_loss is not None else None,
        "val_steps": val_steps,
    }

    print("\n=======================================================", flush=True)
    print(f"🏆 {args.model_size} PRODUCTION TRAINING COMPLETE!", flush=True)
    print(f"Duration: {total_elapsed_formatted} ({total_elapsed_sec:.2f}s)", flush=True)
    print(f"Avg Step Time: {avg_step_ms:.2f} ms | Throughput: {avg_tokens_per_sec:,.0f} tok/s ({avg_samples_per_sec:.1f} smp/s)", flush=True)
    print(f"Avg Compute: {avg_gflops:.1f} GFLOPS ({avg_gflops / 1000.0:.2f} TFLOPS) | MFU: {avg_mfu:.2f}%", flush=True)
    print("=======================================================\n", flush=True)

    sys.stdout.write("\n=== HARNESS TELEMETRY METRICS ===\n")
    sys.stdout.write(json.dumps(telemetry, indent=2) + "\n")
    sys.stdout.write("=================================\n")
    sys.stdout.flush()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)

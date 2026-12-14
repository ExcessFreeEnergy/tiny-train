"""
optim.py - Mixed-precision AdamW optimizer with FP32 master weights,
FP32 gradient accumulation, global gradient norm clipping, and LLRD.
"""

from __future__ import annotations

import re

from tinygrad import Device, Tensor, dtypes
from tinygrad.helpers import TRAINING


def stochastic_round_bf16(x: Tensor) -> Tensor:
    """Stochastic rounding from FP32 to BF16 to reduce quantization bias when master weights are disabled."""
    bits = x.float().bitcast(dtypes.uint32)
    noise = (x.rand_like(dtype=dtypes.float32) * 0xFFFF).cast(dtypes.uint32)
    return ((bits + noise) & 0xFFFF0000).bitcast(dtypes.float32).cast(dtypes.bfloat16)


def get_layer_depth(param_name: str, n_layers: int) -> int:
    """Map parameter name to layer depth in [0, n_layers + 1] for LLRD."""
    if param_name.startswith(("wte", "wpe", "emb")):
        return 0
    match = re.match(r"^h\.(\d+)\.", param_name)
    if match:
        return int(match.group(1)) + 1
    return n_layers + 1


class MixedPrecisionAdamW:
    """AdamW optimizer maintaining FP32 master weights, moments, and gradient accumulation buffers."""

    def __init__(
        self,
        named_params: list[tuple[str, Tensor]],
        lr: float = 3e-4,
        b1: float = 0.9,
        b2: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        clip_norm: float = 1.0,
        master_weights: bool = True,
        stochastic_round: bool = False,
        use_llrd: bool = False,
        llrd_decay: float = 0.9,
        n_layers: int = 12,
    ):
        trainable = [(n, p) for n, p in named_params if p.is_param]
        if not trainable:
            raise ValueError("MixedPrecisionAdamW requires at least one trainable parameter (is_param=True).")

        self.names: list[str] = [n for n, _ in trainable]
        self.params: list[Tensor] = [p for _, p in trainable]
        self.device = self.params[0].device
        self.lr = lr
        self.b1 = b1
        self.b2 = b2
        self.eps = eps
        self.weight_decay = weight_decay
        self.clip_norm = clip_norm
        self.master_weights = master_weights
        self.stochastic_round = stochastic_round
        self.use_llrd = use_llrd
        self.llrd_decay = llrd_decay
        self.n_layers = n_layers

        total_layers = n_layers + 1
        self.wd_scales: list[float] = [weight_decay if p.ndim >= 2 else 0.0 for p in self.params]
        self.lr_scales: list[float] = [(llrd_decay ** (total_layers - get_layer_depth(name, n_layers))) if use_llrd else 1.0 for name in self.names]

        self.b1_t = Tensor.ones((1,), dtype=dtypes.float32, device=self.device).contiguous().is_param_(False)
        self.b2_t = Tensor.ones((1,), dtype=dtypes.float32, device=self.device).contiguous().is_param_(False)
        self.m: list[Tensor] = [Tensor.zeros(p.shape, dtype=dtypes.float32, device=self.device).contiguous().is_param_(False) for p in self.params]
        self.v: list[Tensor] = [Tensor.zeros(p.shape, dtype=dtypes.float32, device=self.device).contiguous().is_param_(False) for p in self.params]
        self.accum_grads: list[Tensor] = [Tensor.zeros(p.shape, dtype=dtypes.float32, device=self.device).contiguous().is_param_(False) for p in self.params]
        self.master_params: list[Tensor | None] = [
            p.detach().float().contiguous().is_param_(False) if (master_weights and p.dtype != dtypes.float32) else None for p in self.params
        ]
        self.realize_state()

    def realize_state(self) -> None:
        bufs: list[Tensor] = [self.b1_t, self.b2_t, *self.m, *self.v, *self.accum_grads]
        bufs.extend(mp for mp in self.master_params if mp is not None)
        Tensor.realize(*bufs)

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def accumulate_grads(self, grads: list[Tensor] | None = None) -> list[Tensor]:
        """Add current parameter gradients (in FP32) into persistent accumulation buffers and clear p.grad."""
        assigned: list[Tensor] = []
        src_grads = grads if grads is not None else [p.grad for p in self.params]
        for i, (p, acc) in enumerate(zip(self.params, self.accum_grads)):
            g = src_grads[i]
            if g is None:
                raise RuntimeError(f"Parameter gradient is None for '{self.names[i]}' during accumulate_grads().")
            acc.assign(acc + g.float())
            assigned.append(acc)
            p.grad = None
        return assigned

    def schedule_step(self, lr_tensor: Tensor, use_accum: bool = True, grads: list[Tensor] | None = None) -> tuple[Tensor, list[Tensor]]:
        """Schedule global grad clipping, FP32 AdamW update, param cast-back, and accum zeroing."""
        if not TRAINING:
            raise RuntimeError(f"TRAINING={TRAINING.value}, must be enabled (use @Context(TRAINING=1)).")

        fp32_grads: list[Tensor] = []
        for i, p in enumerate(self.params):
            if use_accum:
                fp32_grads.append(self.accum_grads[i])
            else:
                g = grads[i] if grads is not None else p.grad
                if g is None:
                    raise RuntimeError(f"Gradient is None for parameter '{self.names[i]}'.")
                fp32_grads.append(g.float())

        total_norm_sq = Tensor.stack(*[g.square().sum() for g in fp32_grads]).sum()
        grad_norm = total_norm_sq.sqrt()
        if self.clip_norm > 0.0:
            clip_coeff = (self.clip_norm / (grad_norm + 1e-6)).clip(max_=1.0)
        else:
            clip_coeff = Tensor.ones((), dtype=dtypes.float32, device=self.device)

        b1_t_new = self.b1_t * self.b1
        b2_t_new = self.b2_t * self.b2
        self.b1_t.assign(b1_t_new)
        self.b2_t.assign(b2_t_new)

        to_realize: list[Tensor] = [grad_norm, self.b1_t, self.b2_t]
        lr_fp32 = lr_tensor.float().reshape(())

        for i, p in enumerate(self.params):
            g = fp32_grads[i] * clip_coeff
            m_new = self.b1 * self.m[i] + (1.0 - self.b1) * g
            v_new = self.b2 * self.v[i] + (1.0 - self.b2) * (g * g)
            self.m[i].assign(m_new)
            self.v[i].assign(v_new)

            m_hat = m_new / (1.0 - b1_t_new)
            v_hat = v_new / (1.0 - b2_t_new)
            w_fp32 = self.master_params[i] if self.master_params[i] is not None else p.detach().float()

            eff_lr = lr_fp32 * self.lr_scales[i]
            up = m_hat / (v_hat.sqrt() + self.eps)
            if self.wd_scales[i] > 0.0:
                up = up + self.wd_scales[i] * w_fp32
            new_w = w_fp32 - eff_lr * up

            if self.master_params[i] is not None:
                self.master_params[i].assign(new_w)
                to_realize.append(self.master_params[i])

            if p.dtype == dtypes.bfloat16 and self.stochastic_round and self.master_params[i] is None:
                updated_p = stochastic_round_bf16(new_w)
            else:
                updated_p = new_w.cast(p.dtype)
            p.assign(updated_p)

            to_realize.extend((self.m[i], self.v[i], p))
            if use_accum:
                self.accum_grads[i].assign(Tensor.zeros_like(self.accum_grads[i]))
                to_realize.append(self.accum_grads[i])
            p.grad = None

        return grad_norm, to_realize

    def reset_state(self) -> None:
        """Zero moments/accumulators, reset bias-correction counters, and re-sync FP32 master weights from params."""
        self.b1_t.assign(Tensor.ones_like(self.b1_t))
        self.b2_t.assign(Tensor.ones_like(self.b2_t))
        to_realize: list[Tensor] = [self.b1_t, self.b2_t]
        for i, p in enumerate(self.params):
            self.m[i].assign(Tensor.zeros_like(self.m[i]))
            self.v[i].assign(Tensor.zeros_like(self.v[i]))
            self.accum_grads[i].assign(Tensor.zeros_like(self.accum_grads[i]))
            to_realize.extend((self.m[i], self.v[i], self.accum_grads[i]))
            if self.master_params[i] is not None:
                self.master_params[i].assign(p.detach().float())
                to_realize.append(self.master_params[i])
            p.grad = None
        Tensor.realize(*to_realize)
        Device[self.device].synchronize()

    def sync_master_from_params(self) -> None:
        """Refresh FP32 master weights from current model parameters (e.g. after loading weights)."""
        to_realize: list[Tensor] = []
        for p, mp in zip(self.params, self.master_params):
            if mp is not None:
                mp.assign(p.detach().float())
                to_realize.append(mp)
        if to_realize:
            Tensor.realize(*to_realize)
            Device[self.device].synchronize()

    def state_dict(self) -> dict[str, Tensor]:
        state: dict[str, Tensor] = {
            "opt.b1_t": self.b1_t,
            "opt.b2_t": self.b2_t,
        }
        for i, name in enumerate(self.names):
            state[f"opt.m.{name}"] = self.m[i]
            state[f"opt.v.{name}"] = self.v[i]
            if self.master_params[i] is not None:
                state[f"opt.master.{name}"] = self.master_params[i]
        return state

    def load_state_dict(self, state: dict[str, Tensor]) -> int:
        to_realize: list[Tensor] = []
        restored = 0

        # Support both new ("opt.b1_t") and legacy ("opt.decay.b1_t") keys
        b1_key = "opt.b1_t" if "opt.b1_t" in state else ("opt.decay.b1_t" if "opt.decay.b1_t" in state else None)
        b2_key = "opt.b2_t" if "opt.b2_t" in state else ("opt.decay.b2_t" if "opt.decay.b2_t" in state else None)
        if b1_key:
            self.b1_t.assign(state[b1_key].cast(self.b1_t.dtype).to(self.device))
            to_realize.append(self.b1_t)
        if b2_key:
            self.b2_t.assign(state[b2_key].cast(self.b2_t.dtype).to(self.device))
            to_realize.append(self.b2_t)

        for i, name in enumerate(self.names):
            m_key, v_key, master_key = f"opt.m.{name}", f"opt.v.{name}", f"opt.master.{name}"
            if m_key in state and v_key in state:
                self.m[i].assign(state[m_key].cast(self.m[i].dtype).to(self.device))
                self.v[i].assign(state[v_key].cast(self.v[i].dtype).to(self.device))
                to_realize.extend((self.m[i], self.v[i]))
                restored += 1
            if self.master_params[i] is not None:
                if master_key in state:
                    self.master_params[i].assign(state[master_key].cast(dtypes.float32).to(self.device))
                else:
                    self.master_params[i].assign(self.params[i].detach().float())
                to_realize.append(self.master_params[i])

        if to_realize:
            Tensor.realize(*to_realize)
            Device[self.device].synchronize()
        return restored

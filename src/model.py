"""
model.py - High-Performance Transformer Architecture for tinygrad.
Supports parameter-matched SwiGLU/GELU, Fused RoPE, RMSNorm, SDPA, static KV-cache, and first-class LoRA.
"""

from __future__ import annotations

import math

from tinygrad import Tensor, Variable, dtypes, nn
from tinygrad.nn.state import get_parameters, get_state_dict

from src.config import ModelConfig, default_d_ff


class LoRAAdapter:
    """Low-Rank Adaptation (LoRA) residual branch: (x @ lora_A @ lora_B) * (alpha / rank)."""

    def __init__(self, in_dim: int, out_dim: int, rank: int = 8, alpha: float = 16.0, dtype=None):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        w_dtype = dtype or dtypes.default_float
        self.lora_A = Tensor.normal(in_dim, rank, mean=0.0, std=1.0 / math.sqrt(rank), dtype=w_dtype)
        self.lora_B = Tensor.zeros(rank, out_dim, dtype=w_dtype)

    def __call__(self, x: Tensor) -> Tensor:
        return (x @ self.lora_A @ self.lora_B) * self.scaling

    def delta(self) -> Tensor:
        return (self.lora_A @ self.lora_B) * self.scaling


def _linear(x: Tensor, weight: Tensor, adapter: LoRAAdapter | None) -> Tensor:
    out = x @ weight
    return out + adapter(x) if adapter is not None else out


def precompute_freqs_cis(dim: int, max_len: int = 2048, theta: float = 10000.0) -> Tensor:
    """Precompute static RoPE cos/sin buffer up to max_len in default float dtype."""
    freqs = 1.0 / (theta ** (Tensor.arange(0, dim, 2, dtype=dtypes.float) / dim))
    freqs = Tensor.arange(max_len, dtype=dtypes.float).unsqueeze(1) * freqs.unsqueeze(0)
    return freqs.cos().cat(freqs.sin(), dim=-1).cast(dtypes.default_float).is_param_(False)


def apply_rope(x: Tensor, freqs_cis: Tensor) -> Tensor:
    """Apply precomputed Rotary Position Embeddings (RoPE) using pre-sliced freqs_cis of length T."""
    _, _, t, d = x.shape
    cos, sin = freqs_cis.reshape(1, 1, t, d).chunk(2, dim=-1)
    x1, x2 = x.chunk(2, dim=-1)
    return (x1 * cos - x2 * sin).cat(x2 * cos + x1 * sin, dim=-1)


def sdpa(q: Tensor, k: Tensor, v: Tensor, attn_mask: Tensor | None = None, is_causal: bool = False) -> Tensor:
    """Tensor-Core-friendly scaled dot-product attention with FP32 QK/softmax/WV accumulation."""
    scale = 1.0 / math.sqrt(q.shape[-1])
    qk = (q.matmul(k.transpose(-2, -1), dtype=dtypes.float32) * scale).contiguous()
    if is_causal:
        t = q.shape[-2]
        causal_mask = Tensor.full((1, 1, t, t), float("-inf"), dtype=dtypes.float32, device=q.device).triu(1)
        qk = qk + causal_mask
    elif attn_mask is not None:
        qk = qk + attn_mask.float()
    w = qk.softmax(-1).cast(q.dtype).contiguous()
    return w.matmul(v, dtype=dtypes.float32).cast(q.dtype)


class CausalSelfAttention:
    """Scaled Dot-Product Causal Self-Attention with static RoPE and persistent KV cache."""

    def __init__(self, d_model: int, n_heads: int, n_layers: int = 12, use_rope: bool = True):
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        resid_std = 0.02 / math.sqrt(2 * max(1, n_layers))
        self.c_attn = Tensor.normal(d_model, 3 * d_model, mean=0.0, std=0.02)
        self.c_proj = Tensor.normal(d_model, d_model, mean=0.0, std=resid_std)
        self.lora: dict[str, LoRAAdapter] = {}

    def allocate_cache(self, batch_size: int = 1, max_context: int = 1024, dtype=None) -> Tensor:
        cache_dtype = dtype or self.c_attn.dtype
        self.cache_kv = Tensor.zeros(2, batch_size, self.n_heads, max_context, self.head_dim, dtype=cache_dtype).contiguous().is_param_(False).realize()
        return self.cache_kv

    def reset_cache(self):
        """Preserve allocated KV cache buffer for @TinyJit pointer stability."""
        pass

    def clear_cache_memory(self):
        if hasattr(self, "cache_kv"):
            del self.cache_kv

    def __call__(self, x: Tensor, freqs_cis: Tensor | None = None, start_pos: int | Variable | None = None) -> Tensor:
        b, t, c = x.shape
        qkv = _linear(x, self.c_attn, self.lora.get("c_attn")).reshape(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if start_pos is None:
            if self.use_rope and freqs_cis is not None:
                freqs = freqs_cis[:t]
                q = apply_rope(q, freqs)
                k = apply_rope(k, freqs)
            y = sdpa(q, k, v, is_causal=True)
        else:
            if self.use_rope and freqs_cis is not None:
                freqs = freqs_cis[start_pos : start_pos + t]
                q = apply_rope(q, freqs)
                k = apply_rope(k, freqs)

            if not hasattr(self, "cache_kv"):
                max_context = freqs_cis.shape[0] if freqs_cis is not None else 1024
                self.allocate_cache(batch_size=b, max_context=max_context, dtype=k.dtype)

            kv_stacked = Tensor.stack(k, v).cast(self.cache_kv.dtype)
            self.cache_kv[:, :, :, start_pos : start_pos + t, :].assign(kv_stacked).realize()
            keys = self.cache_kv[0][:, :, : start_pos + t, :]
            values = self.cache_kv[1][:, :, : start_pos + t, :]

            mask = Tensor.full((1, 1, t, start_pos + t), float("-inf"), dtype=x.dtype).triu(start_pos + 1) if t > 1 else None
            y = sdpa(q, keys, values, attn_mask=mask)

        y = y.transpose(1, 2).reshape(b, t, c)
        return _linear(y, self.c_proj, self.lora.get("c_proj"))


class GELUMLP:
    """Feed-Forward Network with GELU activation."""

    def __init__(self, d_model: int, d_ff: int, n_layers: int = 12):
        resid_std = 0.02 / math.sqrt(2 * max(1, n_layers))
        self.c_fc = Tensor.normal(d_model, d_ff, mean=0.0, std=0.02)
        self.c_proj = Tensor.normal(d_ff, d_model, mean=0.0, std=resid_std)
        self.lora: dict[str, LoRAAdapter] = {}

    def __call__(self, x: Tensor) -> Tensor:
        h = _linear(x, self.c_fc, self.lora.get("c_fc")).gelu()
        return _linear(h, self.c_proj, self.lora.get("c_proj"))


class SwiGLUMLP:
    """Fused SwiGLU Gated Feed-Forward Network."""

    def __init__(self, d_model: int, d_ff: int, n_layers: int = 12):
        resid_std = 0.02 / math.sqrt(2 * max(1, n_layers))
        self.w13 = Tensor.normal(d_model, 2 * d_ff, mean=0.0, std=0.02)
        self.w2 = Tensor.normal(d_ff, d_model, mean=0.0, std=resid_std)
        self.lora: dict[str, LoRAAdapter] = {}

    def __call__(self, x: Tensor) -> Tensor:
        w13 = _linear(x, self.w13, self.lora.get("w13"))
        w1, w3 = w13.chunk(2, dim=-1)
        return _linear(w1.silu() * w3, self.w2, self.lora.get("w2"))


class Block:
    """Transformer Block with Pre-RMSNorm and Residual Connections."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, n_layers: int = 12, use_swiglu: bool = True, use_rope: bool = True, norm_eps: float = 1e-6):
        self.rms_1 = nn.RMSNorm(d_model, eps=norm_eps)
        self.attn = CausalSelfAttention(d_model, n_heads, n_layers=n_layers, use_rope=use_rope)
        self.rms_2 = nn.RMSNorm(d_model, eps=norm_eps)
        self.mlp = SwiGLUMLP(d_model, d_ff, n_layers=n_layers) if use_swiglu else GELUMLP(d_model, d_ff, n_layers=n_layers)

    def __call__(self, x: Tensor, freqs_cis: Tensor | None = None, start_pos: int | Variable | None = None) -> Tensor:
        x = x + self.attn(self.rms_1(x), freqs_cis=freqs_cis, start_pos=start_pos)
        x = x + self.mlp(self.rms_2(x))
        return x

    def allocate_cache(self, batch_size: int = 1, max_context: int = 1024, dtype=None):
        self.attn.allocate_cache(batch_size=batch_size, max_context=max_context, dtype=dtype)

    def reset_cache(self):
        self.attn.reset_cache()


class GPT:
    """Causal Transformer supporting 15M, 28M, and 125M presets, SwiGLU/GELU, RoPE, KV cache, and LoRA."""

    def __init__(
        self,
        config: ModelConfig | None = None,
        *,
        vocab_size: int = 13970,
        d_model: int = 288,
        n_layers: int = 6,
        n_heads: int = 6,
        d_ff: int | None = None,
        max_len: int = 512,
        use_swiglu: bool = True,
        use_rope: bool = True,
        norm_eps: float = 1e-6,
        pad_vocab_multiple: int = 128,
        pad_vocab_power_of_2: bool = False,
    ):
        if config is None:
            resolved_d_ff = d_ff if d_ff is not None else default_d_ff(d_model, use_swiglu)
            config = (
                ModelConfig.from_preset("15M", raw_vocab_size=vocab_size, max_len=max_len, use_swiglu=use_swiglu, use_rope=use_rope)
                if (d_model == 288 and n_layers == 6 and n_heads == 6 and d_ff is None and pad_vocab_multiple == 128)
                else None
            )
            if config is None:
                from src.config import infer_model_size_name, pad_vocab_size

                padded_vocab = pad_vocab_size(vocab_size, multiple=pad_vocab_multiple, power_of_two=pad_vocab_power_of_2)
                config = ModelConfig(
                    model_size=infer_model_size_name(d_model, n_layers),
                    raw_vocab_size=vocab_size,
                    vocab_size=padded_vocab,
                    d_model=d_model,
                    n_layers=n_layers,
                    n_heads=n_heads,
                    d_ff=resolved_d_ff,
                    max_len=max_len,
                    use_swiglu=use_swiglu,
                    use_rope=use_rope,
                    norm_eps=norm_eps,
                    pad_vocab_multiple=pad_vocab_multiple,
                    pad_vocab_power_of_2=pad_vocab_power_of_2,
                )

        self.config = config
        self.raw_vocab_size = config.raw_vocab_size
        self.vocab_size = config.vocab_size
        self.d_model = config.d_model
        self.n_layers = config.n_layers
        self.n_heads = config.n_heads
        self.d_ff = config.d_ff
        self.max_len = config.max_len
        self.use_swiglu = config.use_swiglu
        self.use_rope = config.use_rope

        self.wte = Tensor.normal(self.vocab_size, self.d_model, mean=0.0, std=0.02)
        if self.use_rope:
            self.freqs_cis = precompute_freqs_cis(self.d_model // self.n_heads, max_len=self.max_len)
            self.wpe = None
        else:
            self.wpe = Tensor.normal(self.max_len, self.d_model, mean=0.0, std=0.02)
            self.freqs_cis = None

        self.h = [
            Block(
                self.d_model,
                self.n_heads,
                self.d_ff,
                n_layers=self.n_layers,
                use_swiglu=self.use_swiglu,
                use_rope=self.use_rope,
                norm_eps=config.norm_eps,
            )
            for _ in range(self.n_layers)
        ]
        self.rms_f = nn.RMSNorm(self.d_model, eps=config.norm_eps)

    def allocate_cache(self, batch_size: int = 1, max_context: int | None = None, dtype=None):
        ctx = max_context or self.max_len
        for block in self.h:
            block.allocate_cache(batch_size=batch_size, max_context=ctx, dtype=dtype or self.wte.dtype)

    def reset_cache(self):
        for block in self.h:
            block.reset_cache()

    def __call__(self, idx: Tensor, start_pos: int | Variable | None = None) -> Tensor:
        _, t = idx.shape
        x = self.wte[idx]
        if not self.use_rope and self.wpe is not None:
            pos = Tensor.arange(0, t, dtype=dtypes.int32, device=idx.device)
            if start_pos is not None:
                pos = pos + start_pos
            x = x + self.wpe[pos]

        for block in self.h:
            x = block(x, freqs_cis=self.freqs_cis, start_pos=start_pos)

        x = self.rms_f(x)
        return x @ self.wte.T

    forward = __call__

    def weight_state_dict(self) -> dict[str, Tensor]:
        """Return persistent weights/LoRA tensors, excluding runtime buffers (freqs_cis, cache_kv)."""
        return {k: v for k, v in get_state_dict(self).items() if k != "freqs_cis" and not k.endswith(".cache_kv")}

    def trainable_parameters(self) -> list[Tensor]:
        return [p for p in get_parameters(self) if p.is_param]

    def named_trainable_parameters(self) -> list[tuple[str, Tensor]]:
        return [(k, v) for k, v in self.weight_state_dict().items() if v.is_param]

    def attach_lora(self, rank: int = 8, alpha: float = 16.0, target_modules: list[str] | None = None) -> list[Tensor]:
        """Freeze base model parameters and attach LoRA adapters cleanly to target linear layers."""
        targets = set(target_modules or ["c_attn", "c_proj"])

        for v in self.weight_state_dict().values():
            v.is_param_(False)

        for block in self.h:
            attn = block.attn
            attn.lora.clear()
            if "c_attn" in targets:
                attn.lora["c_attn"] = LoRAAdapter(attn.c_attn.shape[0], attn.c_attn.shape[1], rank=rank, alpha=alpha, dtype=attn.c_attn.dtype)
            if "c_proj" in targets:
                attn.lora["c_proj"] = LoRAAdapter(attn.c_proj.shape[0], attn.c_proj.shape[1], rank=rank, alpha=alpha, dtype=attn.c_proj.dtype)

            mlp = block.mlp
            mlp.lora.clear()
            if isinstance(mlp, SwiGLUMLP):
                if "w13" in targets:
                    mlp.lora["w13"] = LoRAAdapter(mlp.w13.shape[0], mlp.w13.shape[1], rank=rank, alpha=alpha, dtype=mlp.w13.dtype)
                if "w2" in targets:
                    mlp.lora["w2"] = LoRAAdapter(mlp.w2.shape[0], mlp.w2.shape[1], rank=rank, alpha=alpha, dtype=mlp.w2.dtype)
            else:
                if "c_fc" in targets:
                    mlp.lora["c_fc"] = LoRAAdapter(mlp.c_fc.shape[0], mlp.c_fc.shape[1], rank=rank, alpha=alpha, dtype=mlp.c_fc.dtype)
                if "c_proj" in targets:
                    mlp.lora["c_proj"] = LoRAAdapter(mlp.c_proj.shape[0], mlp.c_proj.shape[1], rank=rank, alpha=alpha, dtype=mlp.c_proj.dtype)

        return self.trainable_parameters()

    def merge_lora(self) -> None:
        """Merge attached LoRA adapter deltas into base weights and clear adapters."""
        to_realize: list[Tensor] = []
        for block in self.h:
            attn = block.attn
            for name, adapter in list(attn.lora.items()):
                base = getattr(attn, name)
                base.assign((base.float() + adapter.delta().float()).cast(base.dtype))
                to_realize.append(base)
            attn.lora.clear()

            mlp = block.mlp
            for name, adapter in list(mlp.lora.items()):
                base = getattr(mlp, name)
                base.assign((base.float() + adapter.delta().float()).cast(base.dtype))
                to_realize.append(base)
            mlp.lora.clear()

        if to_realize:
            Tensor.realize(*to_realize)

    def num_params(self) -> int:
        return sum(v.numel() for v in self.weight_state_dict().values())


if __name__ == "__main__":
    for scale in ("15M", "28M", "125M"):
        cfg = ModelConfig.from_preset(scale, raw_vocab_size=13970, use_swiglu=True)
        m = GPT(cfg)
        print(f"{scale} SwiGLU Params: {m.num_params():,} (d_model={cfg.d_model}, d_ff={cfg.d_ff}, vocab={cfg.vocab_size})")

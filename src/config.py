"""
config.py - Single source of truth for model presets, checkpoint metadata,
dataset registry, tinygrad environment configuration, and FLOPs accounting.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Any

MODEL_PRESETS: dict[str, dict[str, int]] = {
    "15M": {"d_model": 288, "n_layers": 6, "n_heads": 6},
    "28M": {"d_model": 512, "n_layers": 6, "n_heads": 8},
    "125M": {"d_model": 768, "n_layers": 12, "n_heads": 12},
}

DATASET_REGISTRY: dict[str, str] = {
    "tinystories": "data/TinyStories",
    "fineweb": "data/FineWeb",
    "fineweb-edu": "data/FineWebEdu",
    "fineweb_edu": "data/FineWebEdu",
    "bookcorpus": "data/BookCorpus",
    "book_corpus": "data/BookCorpus",
    "bookcorpus-fineweb-edu": "data/BookCorpusFineWebEdu",
    "bookcorpus_fineweb_edu": "data/BookCorpusFineWebEdu",
    "blend": "data/BookCorpusFineWebEdu",
    "cosmopedia": "data/CosmopediaV2",
    "cosmopedia-v2": "data/CosmopediaV2",
    "cosmopedia_v2": "data/CosmopediaV2",
    "open-platypus": "data/OpenPlatypus",
    "open_platypus": "data/OpenPlatypus",
    "platypus": "data/OpenPlatypus",
    "json-pretrain": "data/JSONPretrain",
    "json_pretrain": "data/JSONPretrain",
    "synth-apigen": "data/SynthAPIGen",
    "synth_apigen": "data/SynthAPIGen",
    "hermes-fc": "data/HermesFunctionCalling",
    "hermes_fc": "data/HermesFunctionCalling",
    "hermes": "data/HermesFunctionCalling",
    "router-blend": "data/RouterBlend",
    "router_blend": "data/RouterBlend",
    "router": "data/RouterBlend",
}


def get_project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def round_up(x: int, multiple: int) -> int:
    if multiple <= 1:
        return x
    return ((x + multiple - 1) // multiple) * multiple


def pad_vocab_size(vocab_size: int, multiple: int = 128, power_of_two: bool = False) -> int:
    """Pad vocabulary size to a power of 2 or multiple of `multiple` for Tensor Core alignment."""
    if power_of_two:
        p2 = 1 << (max(1, vocab_size) - 1).bit_length()
        return max(p2, multiple)
    return round_up(vocab_size, multiple)


def default_d_ff(d_model: int, use_swiglu: bool) -> int:
    """Return parameter-matched FFN inner dimension (8/3*d_model rounded to 128 for SwiGLU, 4*d_model for GELU)."""
    if use_swiglu:
        return round_up(int(d_model * 8 / 3), 128)
    return 4 * d_model


def infer_model_size_name(d_model: int, n_layers: int) -> str:
    for name, spec in MODEL_PRESETS.items():
        if spec["d_model"] == d_model and spec["n_layers"] == n_layers:
            return name
    return f"{d_model}x{n_layers}"


@dataclass
class ModelConfig:
    model_size: str
    raw_vocab_size: int
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    max_len: int = 1024
    use_swiglu: bool = True
    use_rope: bool = True
    norm_eps: float = 1e-6
    pad_vocab_multiple: int = 128
    pad_vocab_power_of_2: bool = False

    @classmethod
    def from_preset(
        cls,
        model_size: str = "125M",
        raw_vocab_size: int = 13970,
        max_len: int = 1024,
        use_swiglu: bool = True,
        use_rope: bool = True,
        d_ff: int | None = None,
        norm_eps: float = 1e-6,
        pad_vocab_multiple: int = 128,
        pad_vocab_power_of_2: bool = False,
    ) -> ModelConfig:
        if model_size not in MODEL_PRESETS:
            raise ValueError(f"Unknown model_size '{model_size}'. Choose from {list(MODEL_PRESETS)}.")
        preset = MODEL_PRESETS[model_size]
        d_model = preset["d_model"]
        n_layers = preset["n_layers"]
        n_heads = preset["n_heads"]
        resolved_d_ff = d_ff if d_ff is not None else default_d_ff(d_model, use_swiglu)
        padded_vocab = pad_vocab_size(raw_vocab_size, multiple=pad_vocab_multiple, power_of_two=pad_vocab_power_of_2)
        return cls(
            model_size=model_size,
            raw_vocab_size=raw_vocab_size,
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

    def to_metadata(self, **extra: Any) -> dict[str, str]:
        """Serialize ModelConfig and extra fields into safetensors-compatible str->str metadata."""
        meta = {"model_config": json.dumps(asdict(self))}
        for k, v in extra.items():
            meta[str(k)] = v if isinstance(v, str) else json.dumps(v)
        return meta

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        fallback_model_size: str | None = None,
        fallback_raw_vocab_size: int | None = None,
        fallback_max_len: int = 1024,
    ) -> tuple[ModelConfig, dict[str, str]]:
        """Load ModelConfig from safetensors __metadata__, falling back to tensor shape inspection for legacy checkpoints."""
        from tinygrad.nn.state import safe_load, safe_load_metadata

        _, _, header = safe_load_metadata(ckpt_path)
        raw_meta: dict[str, str] = header.get("__metadata__", {}) if isinstance(header, dict) else {}

        if "model_config" in raw_meta:
            data = json.loads(raw_meta["model_config"])
            cfg = cls(**data)
            if fallback_max_len > cfg.max_len:
                cfg.max_len = fallback_max_len
            return cfg, raw_meta

        # Legacy checkpoint fallback: inspect tensor shapes directly
        state = safe_load(ckpt_path)
        if "wte" not in state:
            raise ValueError(f"Checkpoint '{ckpt_path}' does not contain 'wte' weight tensor.")

        vocab_size, d_model = int(state["wte"].shape[0]), int(state["wte"].shape[1])

        layer_indices = []
        for k in state:
            m = re.match(r"^h\.(\d+)\.", k)
            if m:
                layer_indices.append(int(m.group(1)))
        n_layers = (max(layer_indices) + 1) if layer_indices else MODEL_PRESETS.get(fallback_model_size or "125M", MODEL_PRESETS["125M"])["n_layers"]

        model_size = infer_model_size_name(d_model, n_layers)
        if model_size in MODEL_PRESETS:
            n_heads = MODEL_PRESETS[model_size]["n_heads"]
        else:
            n_heads = max(1, d_model // 64)

        use_swiglu = "h.0.mlp.w13" in state
        if use_swiglu and "h.0.mlp.w2" in state:
            d_ff = int(state["h.0.mlp.w2"].shape[0])
        elif "h.0.mlp.c_proj" in state:
            d_ff = int(state["h.0.mlp.c_proj"].shape[0])
        else:
            d_ff = default_d_ff(d_model, use_swiglu)

        use_rope = "wpe" not in state
        max_len = int(state["wpe"].shape[0]) if "wpe" in state else fallback_max_len
        raw_vocab = fallback_raw_vocab_size if fallback_raw_vocab_size is not None else vocab_size
        is_p2 = (vocab_size & (vocab_size - 1) == 0) and vocab_size > 0

        cfg = cls(
            model_size=model_size,
            raw_vocab_size=raw_vocab,
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            max_len=max(max_len, fallback_max_len),
            use_swiglu=use_swiglu,
            use_rope=use_rope,
            pad_vocab_multiple=128,
            pad_vocab_power_of_2=is_p2,
        )
        return cfg, raw_meta


@dataclass
class CurriculumPhase:
    phase: int
    name: str
    steps: int
    sequence_length: int
    micro_batch_size: int
    grad_accumulation_steps: int
    dataset: str | None = None
    data_dir: str | None = None
    learning_rate: float | None = None
    warmup_steps: int | None = None


def load_json_config(config_path: str | None = None) -> dict[str, Any]:
    root = get_project_root()
    candidates = []
    if config_path:
        candidates.append(config_path)
        if not os.path.isabs(config_path):
            candidates.append(os.path.join(root, config_path))
    candidates.extend(
        [
            "conf/best_config.json",
            "conf/config.json",
            os.path.join(root, "conf/best_config.json"),
            os.path.join(root, "conf/config.json"),
        ]
    )
    for path in candidates:
        if path and os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    return {}


def resolve_data_dir(dataset_name: str, data_dir_override: str | None = None) -> str:
    if data_dir_override:
        return data_dir_override
    key = dataset_name.strip().lower()
    rel = DATASET_REGISTRY.get(key, "data/TinyStories")
    if os.path.exists(rel):
        return rel
    root_rel = os.path.join(get_project_root(), rel)
    return root_rel if os.path.exists(root_rel) else rel


def load_vocab_map(
    dataset_name: str = "tinystories",
    vocab_map_path: str | None = None,
    data_dir: str | None = None,
) -> tuple[dict[int, int] | None, list[int] | None, int | None]:
    """Load vocabulary map for trimming/restoring original token IDs.

    Returns (orig_to_new, new_to_orig, active_vocab_size).
    """
    candidates: list[str] = []
    if vocab_map_path:
        candidates.append(vocab_map_path)
    resolved_dir = resolve_data_dir(dataset_name, data_dir)
    candidates.append(os.path.join(resolved_dir, "vocab_map.json"))
    candidates.append(os.path.join(get_project_root(), resolved_dir, "vocab_map.json"))

    for p in candidates:
        if p and os.path.exists(p):
            with open(p) as f:
                vmap = json.load(f)
            orig_to_new = {int(k): int(v) for k, v in vmap.get("orig_to_new", {}).items()}
            new_to_orig = [int(x) for x in vmap.get("new_to_orig", [])]
            active_vocab = vmap.get("active_vocab_size", vmap.get("trimmed_vocab_size", len(new_to_orig) or None))
            return orig_to_new or None, new_to_orig or None, active_vocab
    return None, None, None


def find_latest_checkpoint(checkpoint_dir: str = "checkpoints", model_size: str = "125M") -> str | None:
    """Locate fused fine-tuned checkpoint or highest-step checkpoint matching `model_size`."""
    root = get_project_root()
    full_dir = checkpoint_dir if os.path.isabs(checkpoint_dir) else os.path.join(root, checkpoint_dir)
    search_dirs: list[str] = []
    for d in [checkpoint_dir, full_dir, os.path.join(root, "checkpoints_finetuned")]:
        if os.path.exists(d) and os.path.abspath(d) not in [os.path.abspath(x) for x in search_dirs]:
            search_dirs.append(d)

    if not search_dirs:
        return None

    size_tag = model_size.lower()
    for sdir in search_dirs:
        fused = os.path.join(sdir, f"model_{size_tag}_finetuned.safetensors")
        if os.path.exists(fused):
            return fused

    pattern = re.compile(rf"model_{re.escape(size_tag)}_step_(\d+)\.safetensors$")
    max_step = -1
    best_ckpt = None
    for sdir in search_dirs:
        for filename in os.listdir(sdir):
            match = pattern.match(filename)
            if match:
                s = int(match.group(1))
                if s > max_step:
                    max_step = s
                    best_ckpt = os.path.join(sdir, filename)
    return best_ckpt


def configure_tinygrad_env(
    config: dict[str, Any] | None = None,
    beam_override: int | None = None,
    fuse_optim_override: int | None = None,
) -> None:
    """Configure real tinygrad environment variables before/during setup (no placebo vars)."""
    cfg = config or {}
    os.environ["ALLOW_TF32"] = os.environ.get("ALLOW_TF32", str(cfg.get("ALLOW_TF32", 1)))
    os.environ["TC"] = os.environ.get("TC", "1")
    os.environ["CACHELEVEL"] = os.environ.get("CACHELEVEL", "2")
    if "DEFAULT_FLOAT" in cfg and "DEFAULT_FLOAT" not in os.environ:
        os.environ["DEFAULT_FLOAT"] = str(cfg["DEFAULT_FLOAT"])
    if beam_override is not None:
        os.environ["BEAM"] = str(beam_override)
    elif "BEAM" not in os.environ and "BEAM" in cfg:
        os.environ["BEAM"] = str(cfg["BEAM"])
    if fuse_optim_override is not None:
        os.environ["FUSE_OPTIM"] = str(fuse_optim_override)
    elif "FUSE_OPTIM" not in os.environ and "FUSE_OPTIM" in cfg:
        os.environ["FUSE_OPTIM"] = str(cfg["FUSE_OPTIM"])


def compute_transformer_flops(cfg: ModelConfig, total_params: int, eff_batch_size: int, seq_len: int) -> float:
    """Estimate training FLOPs per optimizer step (6*N*B*T + 12*L*D*T^2*B) from actual executed tokens."""
    tokens = eff_batch_size * seq_len
    return 6.0 * total_params * tokens + 12.0 * cfg.n_layers * cfg.d_model * (seq_len**2) * eff_batch_size

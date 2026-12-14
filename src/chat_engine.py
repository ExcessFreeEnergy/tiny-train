"""
chat_engine.py - Unified Stateful LLM Inference & Chat Engine for TinyGrad Checkpoints.
"""

from __future__ import annotations

import codecs
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import tiktoken
from tinygrad import Context, Tensor, TinyJit, Variable, dtypes
from tinygrad.helpers import GlobalCounters, Profiling, Timing
from tinygrad.nn.state import get_parameters, load_state_dict, safe_load

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.config import DATASET_REGISTRY, ModelConfig, find_latest_checkpoint, load_vocab_map
from src.model import GPT


class StreamingDecoder:
    """Incremental UTF-8 decoder buffer for streaming tokens without splitting multi-byte sequences."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def decode_token(self, token_id: int) -> str:
        token_bytes = self.tokenizer.decode_single_token_bytes(token_id)
        return self.decoder.decode(token_bytes, final=False)

    def flush(self) -> str:
        return self.decoder.decode(b"", final=True)


def sample_logits_np(
    logits: np.ndarray,
    temp: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    context_ids: list[int] | None = None,
    window_size: int = 64,
    rng: np.random.Generator | None = None,
) -> int:
    """Sample next token ID in FP32 NumPy with repetition penalty, Top-K, and prefix Top-P."""
    arr = np.asarray(logits, dtype=np.float32).copy()
    arr[~np.isfinite(arr)] = -np.inf

    if repetition_penalty != 1.0 and context_ids:
        recent = context_ids[-window_size:] if window_size > 0 else context_ids
        unique_ids = np.unique([tid for tid in recent if 0 <= tid < len(arr)])
        if len(unique_ids) > 0:
            vals = arr[unique_ids]
            arr[unique_ids] = np.where(vals > 0.0, vals / repetition_penalty, vals * repetition_penalty)

    if temp < 1e-6:
        return int(np.argmax(arr))

    arr = arr / max(temp, 1e-5)
    vocab_n = len(arr)

    if 0 < top_k < vocab_n:
        cand_idx = np.argpartition(arr, -top_k)[-top_k:]
        cand_idx = cand_idx[np.argsort(-arr[cand_idx], kind="stable")]
        cand_logits = arr[cand_idx]
    elif top_p < 1.0:
        cand_idx = np.argsort(-arr, kind="stable")
        cand_logits = arr[cand_idx]
    else:
        cand_idx = None
        cand_logits = arr

    shifted = cand_logits - np.max(cand_logits)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps)

    if top_p < 1.0:
        cum_probs = np.cumsum(probs)
        # Keep prefix up to and including the first token pushing cumulative mass >= top_p
        keep = (cum_probs - probs) < top_p
        keep[0] = True
        probs = probs * keep
        probs = probs / np.sum(probs)

    gen = rng if rng is not None else np.random.default_rng()
    choice_idx = int(gen.choice(len(probs), p=probs))
    return int(cand_idx[choice_idx]) if cand_idx is not None else choice_idx


def load_model_from_checkpoint(
    checkpoint_path: str,
    dataset: str = "tinystories",
    model_size: str | None = None,
    max_context: int = 1024,
) -> tuple[GPT, str, dict[int, int] | None, list[int] | None]:
    """Load GPT model and vocabulary map cleanly from safetensors metadata or shape inspection."""
    orig_to_new, new_to_orig, active_vocab = load_vocab_map(dataset_name=dataset)
    state = safe_load(checkpoint_path)
    ckpt_padded_vocab = int(state["wte"].shape[0])

    # Auto-detect dataset vocab map if checkpoint vocab size doesn't match requested dataset
    if active_vocab is None or abs(active_vocab - ckpt_padded_vocab) > 256:
        seen_dirs: set[str] = set()
        for ds_alias in dict.fromkeys([dataset, "tinystories", "fineweb-edu", "fineweb", "bookcorpus", *DATASET_REGISTRY.keys()]):
            c_o2n, c_n2o, c_active = load_vocab_map(dataset_name=ds_alias)
            if c_active and abs(c_active - ckpt_padded_vocab) <= 256 and ds_alias not in seen_dirs:
                seen_dirs.add(ds_alias)
                dataset = ds_alias
                orig_to_new, new_to_orig, active_vocab = c_o2n, c_n2o, c_active
                break

    model_cfg, _ = ModelConfig.from_checkpoint(
        checkpoint_path,
        fallback_model_size=model_size,
        fallback_raw_vocab_size=active_vocab,
        fallback_max_len=max_context,
    )

    ckpt_dtype = "bfloat16" if state["wte"].dtype == dtypes.bfloat16 else ("half" if state["wte"].dtype == dtypes.half else "float")
    with Context(TRAINING=0, DEFAULT_FLOAT=ckpt_dtype):
        model = GPT(model_cfg)
        model_keys = set(model.weight_state_dict().keys())
        load_state_dict(model, {k: v for k, v in state.items() if k in model_keys}, strict=False)
        Tensor.realize(*model.weight_state_dict().values())
        model.allocate_cache(batch_size=1, max_context=model_cfg.max_len)

    return model, dataset, orig_to_new, new_to_orig


class GPTEngine:
    """TinyGrad Inference Engine encapsulating static-buffer KV-cache @TinyJit logits + NumPy sampling."""

    def __init__(self, model: GPT, max_context: int = 1024, use_jit: bool = True):
        self.model = model
        self.max_context = max(max_context, model.max_len)
        self.raw_vocab_size = model.raw_vocab_size
        self.use_jit = use_jit
        self.model.allocate_cache(batch_size=1, max_context=self.max_context)
        self.step_jit = TinyJit(Context(TRAINING=0)(self._forward_last_logits)) if use_jit else None

    def _forward_last_logits(self, tokens: Tensor, start_pos: Variable | int) -> Tensor:
        logits = self.model(tokens, start_pos=start_pos)
        return logits[0, -1, : self.raw_vocab_size].float().realize()

    def forward_logits(self, tokens: Tensor, start_pos: int) -> np.ndarray:
        if tokens.shape == (1, 1) and self.step_jit is not None and start_pos > 0:
            v_start_pos = Variable("start_pos", 1, self.max_context - 1).bind(start_pos)
            out = self.step_jit(tokens, v_start_pos)
        else:
            with Context(TRAINING=0):
                out = self._forward_last_logits(tokens, start_pos)
        return out.numpy()

    def next_token(
        self,
        tokens: Tensor,
        start_pos: int,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        context_ids: list[int] | None = None,
    ) -> int:
        logits_np = self.forward_logits(tokens, start_pos=start_pos)
        return sample_logits_np(
            logits_np,
            temp=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            context_ids=context_ids,
        )


@dataclass
class ChatTurn:
    role: str
    text: str
    token_ids: list[int] = field(default_factory=list)
    start_pos: int = 0
    end_pos: int = 0


@dataclass
class TelemetryMetrics:
    ttft_ms: float = 0.0
    tok_per_sec: float = 0.0
    avg_latency_ms: float = 0.0
    total_sec: float = 0.0
    tokens_generated: int = 0
    vram_mb: float = 0.0
    mem_bw_gbs: float = 0.0


class GPTEngineManager:
    """Stateful Manager handling model initialization, KV cache lifecycle, and multi-turn chat."""

    def __init__(
        self,
        dataset: str = "tinystories",
        model_size: str = "125M",
        checkpoint_path: str | None = None,
        checkpoint_dir: str = "checkpoints",
        max_context: int = 1024,
        use_jit: bool = True,
        engine: GPTEngine | None = None,
    ):
        self.dataset = dataset
        self.model_size = model_size
        self.max_context = max_context
        self.use_jit = use_jit

        self.temperature = 0.8
        self.top_p = 0.9
        self.top_k = 40
        self.repetition_penalty = 1.15
        self.max_tokens = 256
        self.system_prompt = ""
        self.profile = False
        self.timing = False

        self.history: list[ChatTurn] = []
        self.start_pos = 0
        self.tokenizer = tiktoken.get_encoding("gpt2")

        if not checkpoint_path:
            checkpoint_path = find_latest_checkpoint(checkpoint_dir, model_size)
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"No checkpoint found for scale '{model_size}' in '{checkpoint_dir}'")
        self.checkpoint_path = checkpoint_path

        if engine is not None:
            self.model = engine.model
            self.engine = engine
            self.orig_to_new, self.new_to_orig, _ = load_vocab_map(dataset)
            self.load_time_ms = 0.0
        else:
            t_start = time.perf_counter()
            self.model, self.dataset, self.orig_to_new, self.new_to_orig = load_model_from_checkpoint(
                checkpoint_path, dataset=dataset, model_size=model_size, max_context=max_context
            )
            self.model_size = self.model.config.model_size
            self.load_time_ms = (time.perf_counter() - t_start) * 1000.0
            self.engine = GPTEngine(self.model, max_context=max_context, use_jit=use_jit)

        self.param_bytes = sum(p.nbytes() for p in get_parameters(self.model))
        self.num_params = self.model.num_params()
        self._warmup_jit()

    def _warmup_jit(self) -> None:
        """Warm up @TinyJit step graph with safe token ID 0 while preserving cache_kv buffer."""
        if not self.use_jit:
            return
        tok = Tensor([[0]], dtype=dtypes.int32).realize()
        for s in range(4):
            next_id = self.engine.next_token(tok, start_pos=s, temperature=0.0)
            tok = Tensor([[min(max(0, next_id), self.engine.raw_vocab_size - 1)]], dtype=dtypes.int32).realize()
        self.model.reset_cache()
        self.start_pos = 0

    def encode_text(self, text: str) -> list[int]:
        orig_ids = self.tokenizer.encode(text)
        if not orig_ids:
            orig_ids = [50256]
        if self.orig_to_new:
            return [self.orig_to_new.get(tid, 0) for tid in orig_ids]
        return list(orig_ids)

    def decode_tokens(self, token_ids: list[int]) -> str:
        if self.new_to_orig:
            orig_ids = [self.new_to_orig[tid] for tid in token_ids if tid < len(self.new_to_orig)]
        else:
            orig_ids = token_ids
        return self.tokenizer.decode(orig_ids)

    def _to_orig_id(self, token_id: int) -> int:
        if self.new_to_orig and 0 <= token_id < len(self.new_to_orig):
            return self.new_to_orig[token_id]
        return token_id

    def reset_context(self) -> None:
        self.model.reset_cache()
        self.start_pos = 0
        self.history.clear()
        if self.system_prompt:
            self._apply_system_prompt()

    def set_system_prompt(self, text: str) -> None:
        self.system_prompt = text.strip()
        self.reset_context()

    def _apply_system_prompt(self) -> None:
        if not self.system_prompt:
            return
        sys_tokens = self.encode_text(f"System: {self.system_prompt}\n")
        x_sys = Tensor([sys_tokens], dtype=dtypes.int32).realize()
        _ = self.engine.forward_logits(x_sys, start_pos=0)
        start = self.start_pos
        self.start_pos += len(sys_tokens)
        self.history.append(ChatTurn("system", self.system_prompt, sys_tokens, start, self.start_pos))

    def pop_last_turn(self) -> bool:
        if not self.history:
            return False
        if self.history and self.history[-1].role == "assistant":
            self.history.pop()
        if self.history and self.history[-1].role == "user":
            self.history.pop()
        if self.history:
            self.start_pos = self.history[-1].end_pos
        else:
            self.start_pos = 0
            self.model.reset_cache()
            if self.system_prompt:
                self._apply_system_prompt()
        return True

    def retry_last_turn(self) -> str | None:
        """Pop assistant and user turn and rewind start_pos to user_turn.start_pos to avoid duplicate prompts."""
        if not self.history:
            return None
        if self.history and self.history[-1].role == "assistant":
            self.history.pop()
        if not self.history or self.history[-1].role != "user":
            return None
        user_turn = self.history.pop()
        self.start_pos = user_turn.start_pos
        return user_turn.text

    def generate_stream(self, prompt: str):
        """Yield streamed UTF-8 text chunks and telemetry updates during generation."""
        prompt_tokens = self.encode_text(prompt)
        prompt_len = len(prompt_tokens)

        if self.start_pos + prompt_len + self.max_tokens >= self.max_context:
            yield "⚠️ Warning: Context window limit approaching! Consider running /clear.\n", None

        user_turn_start = self.start_pos
        user_turn_end = user_turn_start + prompt_len
        self.history.append(ChatTurn("user", prompt, prompt_tokens, user_turn_start, user_turn_end))

        context_ids: list[int] = []
        for turn in self.history:
            context_ids.extend(turn.token_ids)

        stream_decoder = StreamingDecoder(self.tokenizer)
        eos_id = 50256

        # 1. Batched prefill for prompt tokens
        t0 = time.perf_counter()
        x_prompt = Tensor([prompt_tokens], dtype=dtypes.int32).realize()
        next_id = self.engine.next_token(
            x_prompt,
            start_pos=self.start_pos,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            repetition_penalty=self.repetition_penalty,
            context_ids=context_ids,
        )
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        self.start_pos += prompt_len

        current_gen_ids = [next_id]
        context_ids.append(next_id)
        first_chunk = stream_decoder.decode_token(self._to_orig_id(next_id))
        yield first_chunk, TelemetryMetrics(ttft_ms=ttft_ms, tokens_generated=1)

        # 2. Autoregressive single-token generation
        t_gen_start = time.perf_counter()
        token_times = [ttft_ms]

        with Profiling(enabled=self.profile):
            for _ in range(1, self.max_tokens):
                if self.start_pos >= self.max_context - 1:
                    break

                GlobalCounters.reset()
                t_step_0 = time.perf_counter()
                with Timing("total", enabled=self.timing):
                    x_in = Tensor([[next_id]], dtype=dtypes.int32).realize()
                    next_id = self.engine.next_token(
                        x_in,
                        start_pos=self.start_pos,
                        temperature=self.temperature,
                        top_k=self.top_k,
                        top_p=self.top_p,
                        repetition_penalty=self.repetition_penalty,
                        context_ids=context_ids,
                    )

                step_ms = (time.perf_counter() - t_step_0) * 1000.0
                token_times.append(step_ms)
                self.start_pos += 1

                orig_id = self._to_orig_id(next_id)
                if next_id == eos_id or orig_id == eos_id:
                    break

                current_gen_ids.append(next_id)
                context_ids.append(next_id)
                chunk = stream_decoder.decode_token(orig_id)

                total_sec = time.perf_counter() - t_gen_start
                tok_per_sec = max(1, len(current_gen_ids) - 1) / total_sec if total_sec > 0 else 0.0
                avg_latency = float(sum(token_times[1:])) / len(token_times[1:]) if len(token_times) > 1 else ttft_ms
                mem_bw_gbs = (GlobalCounters.global_mem / (step_ms / 1000.0)) / 1e9 if step_ms > 0 else 0.0
                vram_mb = (self.param_bytes + GlobalCounters.global_mem) / 1e6

                metrics = TelemetryMetrics(
                    ttft_ms=ttft_ms,
                    tok_per_sec=tok_per_sec,
                    avg_latency_ms=avg_latency,
                    total_sec=total_sec,
                    tokens_generated=len(current_gen_ids),
                    vram_mb=vram_mb,
                    mem_bw_gbs=mem_bw_gbs,
                )
                yield chunk, metrics

        tail = stream_decoder.flush()
        if tail:
            yield tail, None

        full_response_text = self.decode_tokens(current_gen_ids)
        self.history.append(ChatTurn("assistant", full_response_text, current_gen_ids, user_turn_end, self.start_pos))

    def run_benchmark(self, num_tokens: int = 100) -> dict:
        """Run latency and bandwidth benchmark, restoring context afterwards."""
        self.model.reset_cache()
        prompt_ids = self.encode_text("Once upon a time in a benchmark test")
        context_ids = list(prompt_ids)

        t0 = time.perf_counter()
        x_prompt = Tensor([prompt_ids], dtype=dtypes.int32).realize()
        next_id = self.engine.next_token(
            x_prompt,
            start_pos=0,
            temperature=0.8,
            top_k=40,
            top_p=0.9,
            repetition_penalty=self.repetition_penalty,
            context_ids=context_ids,
        )
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        context_ids.append(next_id)

        step_times: list[float] = []
        mem_bws: list[float] = []
        pos = len(prompt_ids)

        t_gen_start = time.perf_counter()
        for _ in range(1, num_tokens):
            if pos >= self.max_context - 1:
                break
            GlobalCounters.reset()
            t_s = time.perf_counter()
            x_in = Tensor([[next_id]], dtype=dtypes.int32).realize()
            next_id = self.engine.next_token(
                x_in,
                start_pos=pos,
                temperature=0.8,
                top_k=40,
                top_p=0.9,
                repetition_penalty=self.repetition_penalty,
                context_ids=context_ids,
            )
            dt = (time.perf_counter() - t_s) * 1000.0
            pos += 1
            context_ids.append(next_id)
            step_times.append(dt)
            if dt > 0:
                mem_bws.append((GlobalCounters.global_mem / (dt / 1000.0)) / 1e9)

        total_sec = time.perf_counter() - t_gen_start
        tok_per_sec = len(step_times) / total_sec if total_sec > 0 else 0.0
        avg_step_ms = sum(step_times) / len(step_times) if step_times else 0.0
        avg_mem_bw = sum(mem_bws) / len(mem_bws) if mem_bws else 0.0

        self.reset_context()
        return {
            "tokens": num_tokens,
            "ttft_ms": ttft_ms,
            "tok_per_sec": tok_per_sec,
            "avg_step_ms": avg_step_ms,
            "total_sec": total_sec,
            "avg_mem_bw_gbs": avg_mem_bw,
            "vram_mb": self.param_bytes / 1e6,
            "num_params": self.num_params,
        }

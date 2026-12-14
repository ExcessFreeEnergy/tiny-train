#!/usr/bin/env python3
"""
run.py - Interactive & CLI Text Generation Engine for TinyGrad Transformer Checkpoints.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import tiktoken
from tinygrad import Tensor, dtypes
from tinygrad.helpers import GlobalCounters, Profiling, Timing
from tinygrad.nn.state import get_parameters

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.chat_engine import GPTEngine, StreamingDecoder, load_model_from_checkpoint
from src.config import find_latest_checkpoint


def generate_text(
    engine: GPTEngine,
    tokenizer,
    orig_to_new: dict[int, int] | None,
    new_to_orig: list[int] | None,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    profile: bool = False,
    timing: bool = False,
) -> str:
    """Autoregressively generate text given a starting prompt using KV-caching and @TinyJit."""
    engine.model.reset_cache()

    orig_prompt_ids = tokenizer.encode(prompt) or [50256]
    if orig_to_new:
        trimmed_prompt_ids = [orig_to_new.get(tid, 0) for tid in orig_prompt_ids]
    else:
        trimmed_prompt_ids = list(orig_prompt_ids)

    current_ids = list(trimmed_prompt_ids)
    prompt_len = len(trimmed_prompt_ids)
    stream_decoder = StreamingDecoder(tokenizer)

    print(f'\n📝 Prompt: "{prompt}"', flush=True)
    print("-------------------------------------------------------", flush=True)
    sys.stdout.write(prompt)
    sys.stdout.flush()

    param_bytes = sum(p.nbytes() for p in get_parameters(engine.model))

    with Profiling(enabled=profile):
        t0 = time.perf_counter()
        x_prompt = Tensor([trimmed_prompt_ids], dtype=dtypes.int32).realize()
        next_trimmed_id = engine.next_token(
            x_prompt,
            start_pos=0,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            context_ids=current_ids,
        )
        current_ids.append(next_trimmed_id)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        orig_id = new_to_orig[next_trimmed_id] if new_to_orig and next_trimmed_id < len(new_to_orig) else next_trimmed_id
        chunk = stream_decoder.decode_token(orig_id)
        if chunk:
            sys.stdout.write(chunk)
            sys.stdout.flush()

        start_pos = prompt_len
        token_times_ms = [ttft_ms]

        t_gen_start = time.perf_counter()
        for _ in range(1, max_new_tokens):
            if start_pos >= engine.max_context - 1:
                break
            GlobalCounters.reset()
            t_step_0 = time.perf_counter()

            with Timing(
                "total ",
                enabled=timing,
                on_exit=lambda x: f", {1e9 / x:.2f} tok/s, {GlobalCounters.global_mem / x:.2f} GB/s, param {param_bytes / x:.2f} GB/s",
            ):
                x_in = Tensor([[next_trimmed_id]], dtype=dtypes.int32).realize()
                next_trimmed_id = engine.next_token(
                    x_in,
                    start_pos=start_pos,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    context_ids=current_ids,
                )

            current_ids.append(next_trimmed_id)
            start_pos += 1
            token_times_ms.append((time.perf_counter() - t_step_0) * 1000.0)

            orig_id = new_to_orig[next_trimmed_id] if new_to_orig and next_trimmed_id < len(new_to_orig) else next_trimmed_id
            chunk = stream_decoder.decode_token(orig_id)
            if chunk:
                sys.stdout.write(chunk)
                sys.stdout.flush()

        tail = stream_decoder.flush()
        if tail:
            sys.stdout.write(tail)
            sys.stdout.flush()

    sys.stdout.write("\n-------------------------------------------------------\n")
    sys.stdout.flush()

    total_gen_sec = time.perf_counter() - t_gen_start
    gen_tok_per_sec = max(1, len(token_times_ms) - 1) / total_gen_sec if total_gen_sec > 0 else 0.0
    avg_per_token_ms = float(sum(token_times_ms[1:]) / len(token_times_ms[1:])) if len(token_times_ms) > 1 else ttft_ms

    print("\n=======================================================", flush=True)
    print("⚡ INFERENCE TELEMETRY METRICS", flush=True)
    print(f"Time To First Token (TTFT): {ttft_ms:.2f} ms", flush=True)
    print(f"Average Generation Speed:  {gen_tok_per_sec:.1f} tokens/sec", flush=True)
    print(f"Average Per-Token Latency: {avg_per_token_ms:.2f} ms/token", flush=True)
    print(f"Total Generation Duration: {total_gen_sec:.2f} s ({len(token_times_ms)} tokens)", flush=True)
    print("=======================================================\n", flush=True)

    full_orig_ids = [new_to_orig[tid] for tid in current_ids if tid < len(new_to_orig)] if new_to_orig else current_ids
    return tokenizer.decode(full_orig_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="TinyGrad Transformer Inference & Generation Engine")
    parser.add_argument("--dataset", type=str, default="fineweb-edu", help="Target dataset alias")
    parser.add_argument("--model-size", choices=["15M", "28M", "125M"], default="125M", help="Target model scale")
    parser.add_argument("--checkpoint", type=str, default=None, help="Explicit path to .safetensors checkpoint")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory containing checkpoints")
    parser.add_argument("--prompt", type=str, default="Once upon a time", help="Initial generation prompt")
    parser.add_argument("--max-tokens", type=int, default=100, help="Number of new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (0.0 for greedy)")
    parser.add_argument("--top-k", type=int, default=40, help="Top-k filtering threshold")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p (nucleus) threshold")
    parser.add_argument("--repetition-penalty", type=float, default=1.0, help="Repetition penalty scalar")
    parser.add_argument("--no-jit", action="store_true", default=False, help="Disable @TinyJit compilation")
    parser.add_argument("--timing", action="store_true", default=False, help="Print per-token timing")
    parser.add_argument("--profile", action="store_true", default=False, help="Enable detailed profiling telemetry")
    parser.add_argument("--interactive", action="store_true", default=False, help="Launch interactive TUI chat")
    args = parser.parse_args()

    if args.temperature < 0:
        raise ValueError("--temperature must be >= 0")
    if args.top_k < 0:
        raise ValueError("--top-k must be >= 0")
    if not (0.0 < args.top_p <= 1.0):
        raise ValueError("--top-p must be in (0.0, 1.0]")
    if args.repetition_penalty < 0.0:
        raise ValueError("--repetition-penalty must be >= 0.0")

    ckpt_path = args.checkpoint or find_latest_checkpoint(args.checkpoint_dir, args.model_size)
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"No valid checkpoint found for '{args.model_size}' in '{args.checkpoint_dir}'.")

    t_load_start = time.perf_counter()
    model, resolved_ds, orig_to_new, new_to_orig = load_model_from_checkpoint(
        ckpt_path,
        dataset=args.dataset,
        model_size=args.model_size,
        max_context=1024,
    )
    t_load_ms = (time.perf_counter() - t_load_start) * 1000.0

    print("\n=======================================================", flush=True)
    print(f"🚀 TINYGRAD INFERENCE ENGINE ({model.config.model_size} | Dataset: {resolved_ds})", flush=True)
    print(f"Checkpoint: {ckpt_path} | Loaded in {t_load_ms:.1f} ms", flush=True)
    print(f"d_model={model.d_model}, d_ff={model.d_ff}, SwiGLU={model.use_swiglu}, JIT={not args.no_jit}", flush=True)
    print("=======================================================\n", flush=True)

    engine = GPTEngine(model, max_context=1024, use_jit=not args.no_jit)
    tokenizer = tiktoken.get_encoding("gpt2")

    if args.interactive:
        from chat import TinyChatApp

        app = TinyChatApp(
            dataset=resolved_ds,
            model_size=model.config.model_size,
            checkpoint_path=ckpt_path,
            checkpoint_dir=args.checkpoint_dir,
            use_jit=not args.no_jit,
            engine=engine,
        )
        app.run()
    else:
        generate_text(
            engine=engine,
            tokenizer=tokenizer,
            orig_to_new=orig_to_new,
            new_to_orig=new_to_orig,
            prompt=args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            profile=args.profile,
            timing=args.timing,
        )


if __name__ == "__main__":
    main()

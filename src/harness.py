#!/usr/bin/env python3
"""
harness.py - Non-destructive Subprocess Benchmark Harness & 3-Phase Optimization Suite.
Phases:
  1. OOM-Safe Micro-Batch Saturation Sweep
  2. BEAM Compiler Search Sweep (0 -> 2 -> 4)
  3. Parameter-Matched SwiGLU vs GELU & FUSE_OPTIM Evaluation (with rollback on regression)
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import selectors
import subprocess
import sys
import tempfile
import time
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.config import default_d_ff, get_project_root, load_json_config


def load_base_config(config_path: str | None = None, model_size: str | None = None) -> dict[str, Any]:
    cfg = load_json_config(config_path)
    if not cfg:
        cfg = {
            "MODEL_SIZE": model_size or "125M",
            "MICRO_BATCH_SIZE": 16,
            "GRAD_ACCUMULATION_STEPS": 4,
            "DEFAULT_FLOAT": "BFLOAT16",
            "ALLOW_TF32": 1,
            "BEAM": 2,
            "FUSE_OPTIM": 0,
            "MASTER_WEIGHTS": 1,
            "JIT": 1,
            "USE_SWIGLU": 1,
            "USE_ROPE": 1,
            "PAD_VOCAB_MULTIPLE": 128,
            "PAD_VOCAB_POWER_OF_2": 0,
            "SEQUENCE_LENGTH": 256,
            "LEARNING_RATE": 3e-4,
            "WEIGHT_DECAY": 0.1,
            "CLIP_NORM": 1.0,
            "NUM_STEPS": 10,
            "DATASET": "tinystories",
        }
    if model_size:
        cfg["MODEL_SIZE"] = model_size
    elif "MODEL_SIZE" not in cfg:
        cfg["MODEL_SIZE"] = "125M"
    return cfg


def parse_telemetry_from_output(output_text: str) -> dict[str, Any]:
    """Parse JSON telemetry block and optional tinygrad DEBUG=2 kernel lines."""
    base_metrics: dict[str, Any] = {}

    match = re.search(r"=== HARNESS TELEMETRY METRICS ===\s*(\{.*?\})\s*=================================", output_text, re.DOTALL)
    if match:
        try:
            base_metrics = json.loads(match.group(1))
        except Exception:
            pass

    kernel_regex = re.compile(r"(\d+\.\d+|\d+)\s*ms.*?\s*(\d+\.\d+|\d+)\s*GFLOPS.*?\s*(\d+\.\d+|\d+)\s*GB/s")
    mem_bound_kernels = 0
    total_kernels = 0
    gflops_list: list[float] = []
    gbps_list: list[float] = []

    for line in output_text.splitlines():
        k_match = kernel_regex.search(line)
        if k_match:
            _, gflops, gbps = map(float, k_match.groups())
            total_kernels += 1
            gflops_list.append(gflops)
            gbps_list.append(gbps)
            if gbps > 600.0 and gflops < 15000.0:
                mem_bound_kernels += 1

    nan_detected = bool(re.search(r"\b(?:NaN|Inf|nan|inf)\b|invalid loss|NaN/Inf", output_text))
    oom_detected = any(s in output_text for s in ("OutOfMemory", "CUDA error: out of memory", "NV_ERR_NO_MEMORY", "MemoryError"))
    wait_timeout_detected = any(s in output_text for s in ("Wait timeout", "signal is not set to", "timeline_signal.wait", "TRAINER ERROR"))
    recursion_detected = any(s in output_text.lower() for s in ("recursionerror", "recursion limit", "recursion depth"))

    if "step_time_ms" not in base_metrics:
        step_times = [float(m) for m in re.findall(r"Step:\s*([0-9.]+)ms", output_text)]
        base_metrics["step_time_ms"] = round(sum(step_times) / len(step_times), 3) if step_times else 99999.0

    if "final_loss" not in base_metrics:
        losses = [float(m) for m in re.findall(r"Loss:\s*([0-9.]+)", output_text)]
        base_metrics["final_loss"] = round(losses[-1], 4) if losses else 999.0

    if total_kernels > 0:
        avg_gflops = sum(gflops_list) / total_kernels
        avg_gbps = sum(gbps_list) / total_kernels
        arithmetic_intensity: float | None = round(avg_gflops / max(1.0, avg_gbps), 2)
        stall_ratio: float | None = round((mem_bound_kernels / total_kernels) * 100.0, 1)
        status = "MEMORY_BOUND" if stall_ratio > 40.0 else "COMPUTE_OPTIMIZED"
        base_metrics.setdefault("avg_bandwidth_gbps", round(avg_gbps, 1))
    else:
        arithmetic_intensity = None
        stall_ratio = None
        status = "UNKNOWN"

    base_metrics.update(
        {
            "total_kernels": total_kernels,
            "mem_bound_kernels": mem_bound_kernels,
            "memory_bound_kernel_pct": stall_ratio,
            "arithmetic_intensity": arithmetic_intensity,
            "status": status,
            "nan_detected": base_metrics.get("nan_detected", False) or nan_detected,
            "oom_detected": oom_detected,
            "wait_timeout_detected": wait_timeout_detected,
            "recursion_detected": recursion_detected,
            "jit_active": base_metrics.get("jit_active", "JIT Warmup complete" in output_text),
        }
    )
    return base_metrics


def run_harness_config(
    config: dict[str, Any],
    timeout_sec: int = 1800,
    beam_dev_timeout: int | None = None,
    debug_level: int | None = None,
    disable_debug: bool = False,
    save_score: bool = True,
) -> dict[str, Any]:
    """Run train_production.py in a temporary trial config without mutating conf/config.json."""
    cfg = copy.deepcopy(config)
    model_size = str(cfg.get("MODEL_SIZE", "125M"))
    num_steps = max(4, int(cfg.get("NUM_STEPS", 10)))
    cfg["NUM_STEPS"] = num_steps

    print("=== Tinygrad Training Optimization Harness ===")
    print(f"Trial Config: {json.dumps(cfg, indent=2)}")

    env = os.environ.copy()
    if disable_debug or debug_level == 0:
        env["DEBUG"] = "0"
    elif debug_level is not None:
        env["DEBUG"] = str(debug_level)
    else:
        env["DEBUG"] = os.environ.get("DEBUG", "0")

    # Trial config values must NEVER be shadowed by ambient shell BEAM/FUSE_OPTIM
    env["BEAM"] = str(cfg.get("BEAM", 0))
    env["FUSE_OPTIM"] = str(cfg.get("FUSE_OPTIM", 0))
    env["TC"] = "1"
    env["CACHELEVEL"] = "2"
    env["ALLOW_TF32"] = str(cfg.get("ALLOW_TF32", 1))
    env["DEFAULT_FLOAT"] = str(cfg.get("DEFAULT_FLOAT", "BFLOAT16"))
    env["JIT"] = str(cfg.get("JIT", 1))
    if beam_dev_timeout is not None:
        env["BEAM_DEV_TIMEOUT"] = str(beam_dev_timeout)
    elif "BEAM_DEV_TIMEOUT" not in env:
        env["BEAM_DEV_TIMEOUT"] = "30"

    project_root = get_project_root()
    env["PYTHONPATH"] = f"{project_root}:{os.path.dirname(__file__)}:{env.get('PYTHONPATH', '')}"

    os.makedirs(os.path.join(project_root, "conf"), exist_ok=True)
    fd, trial_path = tempfile.mkstemp(prefix=".harness_trial_", suffix=".json", dir=os.path.join(project_root, "conf"))
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(cfg, f, indent=2)

        script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_production.py")
        cmd = [
            sys.executable,
            script_path,
            "--model-size",
            model_size,
            "--total-steps",
            str(num_steps),
            "--eval-interval",
            str(num_steps + 1),
            "--log-interval",
            str(max(1, num_steps)),
            "--no-curriculum",
            "--no-save",
            "--config",
            trial_path,
        ]
        if "DATASET" in cfg:
            cmd.extend(["--dataset", str(cfg["DATASET"])])
        if env["DEBUG"] == "0":
            cmd.append("--disable-debug")

        print(f"\nExecuting: {' '.join(cmd)}")
        print(f"⏱️ Hard Timeout Limit: {timeout_sec}s (BEAM={env['BEAM']}, FUSE_OPTIM={env['FUSE_OPTIM']})\n")
        t0 = time.time()

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
        )
        assert proc.stdout is not None
        os.set_blocking(proc.stdout.fileno(), False)
        sel = selectors.DefaultSelector()
        sel.register(proc.stdout, selectors.EVENT_READ)

        chunks: list[str] = []
        partial = ""
        last_heartbeat = time.time()
        timed_out = False

        try:
            while True:
                now = time.time()
                elapsed = now - t0
                if elapsed > timeout_sec:
                    timed_out = True
                    print(f"\n🚨 [TIMEOUT WATCHDOG] Subprocess exceeded {timeout_sec}s! Killing...")
                    proc.kill()
                    proc.wait()
                    break

                events = sel.select(timeout=0.5)
                if events:
                    raw = proc.stdout.read(65536)
                    if raw:
                        text = raw.decode("utf-8", errors="replace")
                        chunks.append(text)
                        partial += text
                        while "\n" in partial:
                            line, partial = partial.split("\n", 1)
                            sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] {line}\n")
                        sys.stdout.flush()
                        last_heartbeat = time.time()
                    elif proc.poll() is not None:
                        break
                else:
                    if proc.poll() is not None:
                        # Drain any remaining buffered bytes
                        raw = proc.stdout.read()
                        if raw:
                            text = raw.decode("utf-8", errors="replace")
                            chunks.append(text)
                            partial += text
                        break
                    if now - last_heartbeat > 10.0:
                        sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] ⏳ Compiling / Executing... ({elapsed:.1f}s / {timeout_sec}s)\n")
                        sys.stdout.flush()
                        last_heartbeat = now

            if partial:
                sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] {partial}\n")
                sys.stdout.flush()
        finally:
            sel.close()
            proc.stdout.close()
    finally:
        if os.path.exists(trial_path):
            os.remove(trial_path)

    full_output = "".join(chunks)
    t1 = time.time()

    if timed_out:
        print(f"❌ Subprocess TIMED OUT after {t1 - t0:.2f}s")
        metrics: dict[str, Any] = {
            "step_time_ms": 99999.0,
            "tokens_per_sec": 0.0,
            "samples_per_sec": 0.0,
            "final_loss": 999.0,
            "peak_gflops": 0.0,
            "mfu_pct": 0.0,
            "nan_detected": False,
            "oom_detected": False,
            "wait_timeout_detected": True,
            "incompatible_config": True,
            "error_type": "HARDWARE_TIMEOUT",
            "status": "TIMED_OUT",
        }
    else:
        print(f"✅ Subprocess exited ({proc.returncode}) in {t1 - t0:.2f}s")
        metrics = parse_telemetry_from_output(full_output)
        if proc.returncode != 0:
            metrics["incompatible_config"] = True
            if metrics.get("oom_detected"):
                metrics["error_type"] = "OOM"
            elif metrics.get("wait_timeout_detected"):
                metrics["error_type"] = "HARDWARE_WAIT_TIMEOUT"
            elif metrics.get("recursion_detected"):
                metrics["error_type"] = "AST_RECURSION_LIMIT"
            elif metrics.get("nan_detected"):
                metrics["error_type"] = "NAN_INSTABILITY"
            else:
                metrics["error_type"] = "SUBPROCESS_FAILED"

    if save_score:
        score_file = os.path.join(project_root, "conf", "score.json")
        os.makedirs(os.path.dirname(score_file), exist_ok=True)
        with open(score_file, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved results to '{score_file}'")

    print("\n--- SCORE TELEMETRY RESULTS ---")
    print(json.dumps(metrics, indent=2))
    print("-------------------------------\n")
    return metrics


def _is_valid_run(m: dict[str, Any]) -> bool:
    return not (
        m.get("incompatible_config") or m.get("oom_detected") or m.get("nan_detected") or m.get("wait_timeout_detected") or m.get("tokens_per_sec", 0.0) <= 0.0
    )


def find_optimal_batch_size(
    base_config: dict[str, Any],
    target_effective_batch: int | None = None,
    grad_accum_candidates: list[int] | None = None,
    max_effective_batch: int = 256,
    full_sweep: bool = True,
    timeout_sec: int = 1800,
    beam_dev_timeout: int | None = None,
    debug_level: int | None = None,
    disable_debug: bool = False,
) -> tuple[int, int, float]:
    """Sweep micro-batch sizes safely under BEAM=0, optimizing tokens/sec."""
    print("\n🔍 === Phase 1: Micro-Batch Saturation Sweep (BEAM=0) ===")
    micro_batch_candidates = [4, 8, 16, 32, 64, 128]
    if grad_accum_candidates is None:
        grad_accum_candidates = [1, 4, 8, 16]

    best_tok_s = 0.0
    best_batch = int(base_config.get("MICRO_BATCH_SIZE", 16))
    best_accum = int(base_config.get("GRAD_ACCUMULATION_STEPS", 4))
    prev_mb_best_tok_s = 0.0

    for test_mb in micro_batch_candidates:
        if target_effective_batch is not None:
            if test_mb > target_effective_batch:
                continue
            ga_list = [max(1, target_effective_batch // test_mb)]
        else:
            ga_list = [ga for ga in grad_accum_candidates if test_mb * ga <= max_effective_batch] or [1]

        mb_had_success = False
        mb_best_tok_s = 0.0

        for test_ga in ga_list:
            trial = copy.deepcopy(base_config)
            trial["MICRO_BATCH_SIZE"] = test_mb
            trial["GRAD_ACCUMULATION_STEPS"] = test_ga
            trial["BEAM"] = 0
            trial["NUM_STEPS"] = max(8, int(base_config.get("NUM_STEPS", 10)))

            print(f"\n[SWEEP] Testing MB={test_mb}, GA={test_ga} (EffBatch={test_mb * test_ga})...")
            m = run_harness_config(
                trial,
                timeout_sec=timeout_sec,
                beam_dev_timeout=beam_dev_timeout,
                debug_level=debug_level,
                disable_debug=disable_debug,
            )

            if not _is_valid_run(m):
                print(f"⚠️ [REJECTED] MB={test_mb}, GA={test_ga} failed ({m.get('error_type', 'ERROR')}).")
                break

            mb_had_success = True
            tok_s = float(m.get("tokens_per_sec", 0.0))
            mb_best_tok_s = max(mb_best_tok_s, tok_s)
            print(f"[SWEEP RESULT] MB={test_mb}, GA={test_ga}: {tok_s:,.1f} tok/s | MFU: {m.get('mfu_pct', 0):.2f}% | Step: {m.get('step_time_ms', 0):.2f}ms")

            if tok_s > best_tok_s:
                best_tok_s = tok_s
                best_batch = test_mb
                best_accum = test_ga

        if not mb_had_success:
            print(f"[OOM/Limit] Stopping micro-batch sweep at MB={test_mb}")
            break

        if not full_sweep and prev_mb_best_tok_s > 0 and mb_best_tok_s < prev_mb_best_tok_s * 1.05:
            print(f"[Early Stop] Gain < 5% ({prev_mb_best_tok_s:,.0f} -> {mb_best_tok_s:,.0f} tok/s). Locking MB={best_batch}.")
            break
        prev_mb_best_tok_s = max(prev_mb_best_tok_s, mb_best_tok_s)

    print(f"\n✅ Phase 1 Winner: MB={best_batch}, GA={best_accum} ({best_tok_s:,.1f} tok/s)")
    return best_batch, best_accum, best_tok_s


def run_transient_suite(
    base_config: dict[str, Any],
    target_effective_batch: int | None = None,
    grad_accum_candidates: list[int] | None = None,
    full_sweep: bool = True,
    skip_batch_sweep: bool = False,
    timeout_sec: int = 1800,
    beam_dev_timeout: int | None = None,
    max_beam: int | None = None,
    debug_level: int | None = None,
    disable_debug: bool = False,
) -> dict[str, Any]:
    """Run 3-phase optimization suite: Batch Saturation -> BEAM Search -> SwiGLU/GELU & FUSE_OPTIM."""
    print("\n=======================================================")
    print("🚀 STARTING 3-PHASE HARNESS OPTIMIZATION SUITE")
    print(f"Model Size: {base_config.get('MODEL_SIZE', '125M')} | Timeout: {timeout_sec}s")
    print("=======================================================\n")

    current_config = copy.deepcopy(base_config)
    current_config["NUM_STEPS"] = max(8, int(current_config.get("NUM_STEPS", 10)))

    # Phase 1: Micro-batch saturation
    if skip_batch_sweep:
        print(f"⏩ [SKIP BATCH SWEEP] Keeping MB={current_config.get('MICRO_BATCH_SIZE')}, GA={current_config.get('GRAD_ACCUMULATION_STEPS')}")
    else:
        mb, ga, _ = find_optimal_batch_size(
            current_config,
            target_effective_batch=target_effective_batch,
            grad_accum_candidates=grad_accum_candidates,
            full_sweep=full_sweep,
            timeout_sec=timeout_sec,
            beam_dev_timeout=beam_dev_timeout,
            debug_level=debug_level,
            disable_debug=disable_debug,
        )
        current_config["MICRO_BATCH_SIZE"] = mb
        current_config["GRAD_ACCUMULATION_STEPS"] = ga

    # Phase 2: BEAM compiler search
    beam_candidates = [0, 2, 4]
    if max_beam is not None:
        beam_candidates = [b for b in beam_candidates if b <= max_beam] or [0]

    print(f"\n🔍 === Phase 2: BEAM Compiler Search ({' -> '.join(map(str, beam_candidates))}) ===")
    best_beam = beam_candidates[0]
    best_tok_s = 0.0
    best_metrics: dict[str, Any] = {}

    for beam_val in beam_candidates:
        trial = copy.deepcopy(current_config)
        trial["BEAM"] = beam_val
        m = run_harness_config(
            trial,
            timeout_sec=timeout_sec,
            beam_dev_timeout=beam_dev_timeout,
            debug_level=debug_level,
            disable_debug=disable_debug,
        )
        tok_s = float(m.get("tokens_per_sec", 0.0))
        print(f"[BEAM RESULT] BEAM={beam_val}: {tok_s:,.1f} tok/s | MFU={m.get('mfu_pct', 0):.2f}% | Loss={m.get('final_loss')}")
        if _is_valid_run(m) and tok_s > best_tok_s:
            best_tok_s = tok_s
            best_beam = beam_val
            best_metrics = m

    current_config["BEAM"] = best_beam
    print(f"\n✅ Phase 2 Winner: BEAM={best_beam} ({best_tok_s:,.1f} tok/s)")

    # Phase 3: Parameter-matched SwiGLU vs GELU & FUSE_OPTIM evaluation (with rollback)
    print("\n🔍 === Phase 3: Architecture (SwiGLU vs GELU) & FUSE_OPTIM Sweep ===")
    candidates = [
        ("SwiGLU=1, FUSE_OPTIM=0", 1, 0),
        ("SwiGLU=0, FUSE_OPTIM=0", 0, 0),
        ("SwiGLU=1, FUSE_OPTIM=1", 1, 1),
    ]
    best_swiglu = int(current_config.get("USE_SWIGLU", 1))
    best_fuse = int(current_config.get("FUSE_OPTIM", 0))
    best_mfu = float(best_metrics.get("mfu_pct", 0.0))

    for label, swiglu_val, fuse_val in candidates:
        trial = copy.deepcopy(current_config)
        trial["USE_SWIGLU"] = swiglu_val
        trial["FUSE_OPTIM"] = fuse_val
        trial.pop("D_FF", None)  # Let ModelConfig select parameter-matched d_ff
        print(f"\n[PHASE 3] Testing {label}...")
        m = run_harness_config(
            trial,
            timeout_sec=timeout_sec,
            beam_dev_timeout=beam_dev_timeout,
            debug_level=debug_level,
            disable_debug=disable_debug,
        )
        tok_s = float(m.get("tokens_per_sec", 0.0))
        mfu = float(m.get("mfu_pct", 0.0))
        print(f"[PHASE 3 RESULT] {label}: {tok_s:,.1f} tok/s | MFU={mfu:.2f}%")
        if _is_valid_run(m) and tok_s > best_tok_s * 1.005:
            best_tok_s = tok_s
            best_mfu = mfu
            best_swiglu = swiglu_val
            best_fuse = fuse_val
        else:
            print(f"↩️ Not faster than current winner ({best_tok_s:,.1f} tok/s), keeping previous setting.")

    current_config["USE_SWIGLU"] = best_swiglu
    current_config["FUSE_OPTIM"] = best_fuse
    from src.config import MODEL_PRESETS

    d_model = MODEL_PRESETS[current_config["MODEL_SIZE"]]["d_model"]
    current_config["D_FF"] = default_d_ff(d_model, bool(best_swiglu))

    best_path = os.path.join(get_project_root(), "conf", "best_config.json")
    os.makedirs(os.path.dirname(best_path), exist_ok=True)
    with open(best_path, "w") as f:
        json.dump(current_config, f, indent=2)

    print("\n=======================================================")
    print("🏆 3-PHASE HARNESS SUITE COMPLETE!")
    print(f"Winner: {best_tok_s:,.1f} tok/s | MFU={best_mfu:.2f}% -> Saved to '{best_path}':")
    print(json.dumps(current_config, indent=2))
    print("=======================================================\n")
    return current_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Tinygrad Non-Destructive Optimization Harness")
    parser.add_argument("--model-size", choices=["15M", "28M", "125M"], default=None, help="Target model scale")
    parser.add_argument("--config", type=str, default=None, help="Base config path (default: conf/best_config.json or conf/config.json)")
    parser.add_argument("--sweep-batch", action="store_true", default=False, help="Run OOM-safe micro-batch discovery sweep")
    parser.add_argument("--run-suite", action="store_true", default=False, help="Run full 3-phase optimization suite")
    parser.add_argument("--skip-batch-sweep", action="store_true", default=False, help="Skip Phase 1 micro-batch sweep")
    parser.add_argument("--grad-accum-list", type=str, default="1,4,8,16", help="Comma-separated grad accumulation candidates")
    parser.add_argument("--target-effective-batch", "--effective-batch", type=int, default=None, help="Target effective batch size")
    parser.add_argument("--no-full-sweep", dest="full_sweep", action="store_false", default=True, help="Stop batch sweep early when gain < 5%%")
    parser.add_argument("--timeout", type=int, default=1800, help="Subprocess timeout in seconds")
    parser.add_argument("--disable-beam-timeout", "--no-beam-timeout", action="store_true", default=False, help="Disable BEAM dev timeout")
    parser.add_argument("--beam-dev-timeout", type=int, default=None, help="BEAM compiler dev timeout in seconds")
    parser.add_argument("--max-beam", "--max-beam-level", type=int, default=None, help="Max BEAM level to evaluate")
    parser.add_argument("--disable-debug", "--no-debug", action="store_true", default=False, help="Disable tinygrad DEBUG output")
    parser.add_argument("--debug-level", "--debug", type=int, default=None, help="Set tinygrad DEBUG level")
    args = parser.parse_args()

    beam_timeout = 0 if args.disable_beam_timeout else args.beam_dev_timeout
    grad_accum_candidates = [int(x.strip()) for x in args.grad_accum_list.split(",") if x.strip().isdigit()]

    cfg = load_base_config(args.config, model_size=args.model_size)
    if args.run_suite:
        run_transient_suite(
            cfg,
            target_effective_batch=args.target_effective_batch,
            grad_accum_candidates=grad_accum_candidates,
            full_sweep=args.full_sweep,
            skip_batch_sweep=args.skip_batch_sweep,
            timeout_sec=args.timeout,
            beam_dev_timeout=beam_timeout,
            max_beam=args.max_beam,
            debug_level=args.debug_level,
            disable_debug=args.disable_debug,
        )
    elif args.sweep_batch:
        mb, ga, _ = find_optimal_batch_size(
            cfg,
            target_effective_batch=args.target_effective_batch,
            grad_accum_candidates=grad_accum_candidates,
            full_sweep=args.full_sweep,
            timeout_sec=args.timeout,
            beam_dev_timeout=beam_timeout,
            debug_level=args.debug_level,
            disable_debug=args.disable_debug,
        )
        cfg["MICRO_BATCH_SIZE"] = mb
        cfg["GRAD_ACCUMULATION_STEPS"] = ga
        best_path = os.path.join(get_project_root(), "conf", "best_config.json")
        with open(best_path, "w") as f:
            json.dump(cfg, f, indent=2)
    else:
        run_harness_config(
            cfg,
            timeout_sec=args.timeout,
            beam_dev_timeout=beam_timeout,
            debug_level=args.debug_level,
            disable_debug=args.disable_debug,
        )


if __name__ == "__main__":
    main()

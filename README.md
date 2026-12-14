# tiny-train

Mixed-precision Transformer pretraining, LoRA fine-tuning, optimization harness, and KV-cached inference/TUI chat engine built on `tinygrad` (`v0.14+`).

## Setup & Verification

```bash
uv sync
DEV=CPU uv run pytest tests/ -v
./lint.sh
```

## Model Presets (Parameter-Matched SwiGLU)

| Scale | `d_model` | `n_layers` | `n_heads` | `d_ff` (SwiGLU / GELU) |
| :--- | :---: | :---: | :---: | :---: |
| `15M` | 288 | 6 | 6 | 768 / 1152 |
| `28M` | 512 | 6 | 8 | 1408 / 2048 |
| `125M` | 768 | 12 | 12 | 2048 / 3072 |

## Usage

```bash
# Pretraining (BF16 compute + FP32 master weights & CE, split-@TinyJit grad accum)
BEAM=2 uv run python src/train_production.py --model-size 125M --dataset fineweb

# Non-destructive 3-phase optimization sweep -> writes conf/best_config.json
uv run python src/harness.py --run-suite --model-size 125M

# LoRA fine-tuning + fused safetensors export
uv run python src/finetune.py --base-checkpoint checkpoints/model_125m_step_5500.safetensors

# CLI inference & interactive Textual TUI chat
uv run python run.py --prompt "Once upon a time" --max-tokens 100
uv run python chat.py --model-size 125M
```

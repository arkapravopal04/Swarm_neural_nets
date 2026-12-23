# Hive decision adapter (`v2.1-s0`)

LoRA adapter for [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) trained for Project Hive's `decide()` action/payload turn (`ACTION:` of `THINK`, `SPAWN`, `TOOL`, `REPORT`, `DIE` and its `PAYLOAD:`), promoted from `v2.1-lora-full-lr0.0002-s0/best`.

| Field | Value |
|---|---|
| Source checkpoint | `adapters/v2.1/adapters.zip` -> `v2.1-lora-full-lr0.0002-s0/best` |
| Base model | `Qwen/Qwen3-4B` (loaded in fp16) |
| Method | LoRA (`PEFT 0.21.3`) |
| Rank / alpha / dropout | `16` / `32` / `0.05` |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Serving contract | `HIVE_SERVING=v2` (configured in `serving.json`) |

**The weights file (`adapter_model.safetensors`, 132 MB) is not in git** -- it exceeds GitHub's 100 MB file limit. There is no public download link yet. The project's own runs take it from a Kaggle dataset named `adapter-v2` (folder `v2.1-lora-full-lr0.0002-s0/best`) or from a local `adapters/v2.1/adapters.zip`. `main.load_model` stops with a clear error if it is missing.

`main.py` loads this adapter from `adapter/` by default and enables `HIVE_SERVING=v2` automatically from `serving.json` when `HIVE_SERVING` is unset. Set `HIVE_ADAPTER_PATH` to load a different adapter, or `"none"` for the unadapted base arm.

> Note: `adapter/` currently holds `v2.1-s0`; promotion of `v2.2` weights awaits the Kaggle GPU `v2.2` training and locked gate run (`fine_tune_v2/train_v2_dora_kaggle.ipynb`, `TAG = 'v2.2'`).

```python
import main

model, tokeniser = main.load_model()  # loads adapter/ and reads adapter/serving.json
```

# claims-finetune

Does fine-tuning a small open-source LLM make it better at a real back-office task?

This project measures it end to end on **medical insurance claim extraction**: turning messy claim
documents (OCR'd CMS-1500 forms, provider emails, superbills, pipe-delimited exports, voicemail
transcripts, faxes) into the structured JSON a billing system needs. It runs entirely on an Apple
Silicon Mac using [MLX](https://github.com/ml-explore/mlx).

1. **Baseline**: score the off-the-shelf model on a fixed test set.
2. **Fine-tune**: train a LoRA adapter on task-specific examples.
3. **Re-evaluate**: score the fine-tuned model on the *same* test set and compare F1 and speed.
4. **Error analysis**: find what still fails, fix the training data, retrain (v2).

Results, charts and findings are in **[REPORT.md](REPORT.md)**.

## Setup

| | |
|---|---|
| Model | `mlx-community/Qwen3-4B-Instruct-2507-4bit` (Qwen3 4B, 4-bit, ~2.3 GB) |
| Fine-tuning | LoRA, rank 16, top 16 of 36 layers, 500 iterations, batch 4, loss on the answer only (~25 min on an M5 Pro) |
| Training data | 2,000 train + 200 validation synthetic claims, 4 document formats |
| Test data | 300 claims: 150 in the 4 training formats (new values), 150 in 2 formats **never seen in training** |
| Hardware | Apple M5 Pro, 48 GB unified memory |

### Extracted fields

`patient_name`, `patient_dob`, `member_id` (or null), `payer`, `provider_npi` (billing/rendering,
not referring), `date_of_service`, `diagnosis_codes` (ICD-10, with dot), `service_lines`
(procedure code and charge), `total_charge` (this claim only).

### Why synthetic data

Real claims contain protected health information (HIPAA), so no public dataset of them exists.
[gen_data.py](gen_data.py) builds realistic claims from real public code sets (ICD-10-CM, HCPCS/CPT
codes) with the noise real documents have: OCR typos, mixed date and money formats, ICD codes with
the dot dropped, `LAST, FIRST` names, missing member IDs, and distractors that must **not** be
extracted (referring NPIs, group numbers, prior balances, copays). Every example has exact ground
truth. Expect smaller gains on real claims; validate on a de-identified real sample before relying
on these numbers.

## Metrics

- **Field-level precision / recall / F1**, micro-averaged and per field. Lists (diagnosis codes,
  service lines) are scored item by item. A wrong value counts as both a false positive and a false negative.
- **Document exact match**: every field of the claim correct.
- **Valid JSON rate**.
- **Efficiency**: seconds per claim, output tokens per claim, claims per minute.

Results are reported separately for seen and unseen document formats, to tell generalization apart
from memorization.

## Files

| Path | What it is |
|---|---|
| [gen_data.py](gen_data.py) | Synthetic claim generator. `--npi-aug` writes the v2 training set and leaves the test set untouched |
| [evaluate.py](evaluate.py) | Runs a model over `data/test.jsonl` and scores it |
| [compare.py](compare.py) | Builds `REPORT.md` and the charts from all runs found in `results/` |
| [lora_config.yaml](lora_config.yaml), [lora_config_v2.yaml](lora_config_v2.yaml) | LoRA training configs (v1, v2) |
| [run_v2.sh](run_v2.sh) | v2 pipeline: train, fuse, evaluate |
| [build_demo.py](build_demo.py) | Packages recorded outputs into `demo/demo.json`; checks the featured stories against the data |
| `demo/` | Interactive demo page: `standalone.html` (self-contained), or `index.html` + `demo.json`: source document beside each model's extracted fields |
| [FINDINGS.md](FINDINGS.md) | Written findings, appended to REPORT.md by compare.py |
| `data/sft/`, `data/sft_v2/` | Training and validation data in mlx-lm chat format (v1, v2). Not in git: `gen_data.py` regenerates them exactly |
| `data/test.jsonl` | Fixed test set (documents plus gold JSON) |
| `adapters/`, `adapters_v2/` | Trained LoRA adapters. Only the configs are in git; the weights (~56 MB each) come from the training step |
| `fused_model/`, `fused_model_v2/` | Base model with the adapter merged in, ready to deploy. Not in git (~2 GB each): created by `mlx_lm fuse` |
| `results/` | Per-claim predictions (`*.jsonl`), summaries (`*_summary.json`), logs, charts |

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and an Apple Silicon Mac.

```bash
uv sync
uv run python gen_data.py                       # v1 train/valid + test set
uv run python evaluate.py --name baseline       # base model
uv run python -m mlx_lm lora -c lora_config.yaml
uv run python -m mlx_lm fuse --model mlx-community/Qwen3-4B-Instruct-2507-4bit \
    --adapter-path adapters --save-path fused_model
uv run python evaluate.py --name finetuned_fused --model fused_model
uv run python gen_data.py --npi-aug && ./run_v2.sh   # v2
uv run python evaluate.py --name finetuned_v2_fused_retry --model fused_model_v2 --retry-penalty 1.1
uv run python compare.py                        # REPORT.md + charts
uv run python build_demo.py                     # demo/demo.json
```

Always evaluate the **fused** model. With the adapter loaded separately, the model was ~8% slower
than the base model. Fused, it is faster, because it writes ~13% fewer output tokens.

## History

- **v1**: micro-F1 0.916 → 0.992, fully correct claims 37% → 92%, 10% faster. Error analysis
  found a regression on billing NPI (0.988 → 0.943). The model had learned "take the last NPI", because
  most training formats listed the referring NPI first.
- **v2**: same settings, retrained on data with NPI labels and order varied (50/50 billing-first /
  referring-first). The held-out fax format's "Attending"/"Referral" wording is kept out of training, so the
  fix is tested on a format the model hasn't seen. Fax-format NPI errors fell from 15 to 1 and fully correct
  claims rose to 93.3%. But 11/300 outputs became repetition loops (invalid JSON), so micro-F1 is 0.978. See
  [REPORT.md](REPORT.md).
- **Retry on invalid JSON** (regenerate once with repetition penalty 1.1): v2 + retry reaches 96.0% fully correct
  claims (94.0% on unseen formats) and billing-NPI F1 0.997, at 2.04s per claim. This is the recommended configuration,
  together with code-set and sum validation, since a retry can make JSON valid by inventing values.

## Demo

**`demo/standalone.html`**: double-click to open; data is embedded, works offline. `demo/index.html` loads
`demo/demo.json` and needs a local server (`cd demo && uv run python -m http.server 8765`). The page walks through five
hand-picked claims and lets you browse all 300, showing each model's recorded answer field by field. A published copy
is on claude.ai as "Claim Extraction Demo".

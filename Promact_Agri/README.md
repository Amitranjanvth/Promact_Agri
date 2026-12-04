# Offline Multilingual Agriculture Small Language Model (Agri-SLM)

An offline, 4-bit quantized Small Language Model (`Qwen/Qwen2.5-1.5B-Instruct` + QLoRA) built for last-mile Indian agricultural advisory in **Hindi, Gujarati, and Marathi** (supporting both native scripts and noisy Roman/mixed-script farmer queries).

## Key Capabilities
1. **Task 1 — Structured Query Parsing:** Converts unpunctuated, noisy, mixed-script farmer queries into strict JSON (`crop`, `query_category`, `specific_entity`).
2. **Task 2 — Source-Grounded Advisory & Strict Abstention:** Generates answers <= 80 words strictly grounded in retrieved ICAR / State Agricultural University Package of Practices snippets, includes KVK / Kisan Call Centre (`1800-180-1551`) contact info inside every response, and abstains on unsupported, veterinary, medical, financial, or banned-chemical queries.

## Repository Structure
- `data/`: Cleaned `train.jsonl`, `val.jsonl`, and curated `test_100.jsonl` (100 items with annotation notes and verified zero contamination).
- `scripts/prepare_data.py`: CIBRC banned-chemical filter, character 3-gram deduplication, and contamination verification.
- `scripts/train_qlora.py`: 4-bit NF4 QLoRA fine-tuning pipeline.
- `scripts/evaluate.py`: Benchmarks Rule/Keyword baseline, Base `Qwen2.5-1.5B` (0-shot), `Qwen2.5-7B-Instruct` (0-shot), and Fine-Tuned `Agri-SLM-1.5B`.
- `scripts/demo.py`: Offline CLI inference demo with latency (`tokens/sec`) measurement.
- `docs/`: Technical Report (<= 4 pages) and 1-page Model Card.

## Reproduction Steps
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare clean splits & run contamination check
python scripts/prepare_data.py

# 3. Fine-tune 4-bit QLoRA adapter (requires <= 8 GB GPU)
python scripts/train_qlora.py

# 4. Run evaluation across all 3 baselines
python scripts/evaluate.py

# 5. Run offline demo
python scripts/demo.py --query "gehu me pila pan aa rha h kya dalu"


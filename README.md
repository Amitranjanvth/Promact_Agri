## Quickstart & Offline Inference Demo

### 1. Environment Setup & Execution Steps
Run the following commands to install dependencies, prepare the multilingual dataset, train the 4-bit QLoRA adapter, evaluate benchmarks, and launch the offline CLI assistant:

```bash
# 1. Install required ML & quantization dependencies
pip install -r requirements.txt

# 2. Prepare multilingual dataset (Hindi, Gujarati, Marathi) & 100-item test set
python scripts/prepare_data.py

# 3. Fine-tune Qwen2.5-1.5B-Instruct using 4-bit NF4 QLoRA
python scripts/train_qlora.py

# 4. Run Zero-Shot vs. Fine-Tuned evaluation benchmarks
python scripts/evaluate.py

# 5. Launch offline interactive CLI demo
python scripts/demo.py


# Offline Multilingual Indian Agriculture Assistant (SLM)

An edge-ready, offline Small Language Model (SLM) fine-tuned on **`Qwen/Qwen2.5-1.5B-Instruct`** using **4-bit NF4 QLoRA** to assist Indian farmers in **Hindi, Gujarati, and Marathi** without requiring active internet connectivity.

## Overview & Problem Statement
Farmers in rural regions often lack reliable internet access and struggle with complex agricultural advisories. This system runs completely offline on consumer-grade hardware ($\le 8\text{ GB}$ VRAM) and performs two core tasks:
1. **Task 1 — Structured Query Extraction:** Parses noisy, code-mixed farmer queries into strict JSON (`crop`, `query_category`, `specific_entity`).
2. **Task 2 — Grounded Farmer Advisory:** Generates concise ($\le 80\text{ words}$), safe, and actionable recommendations strictly grounded in verified Indian agricultural guidelines (ICAR, State Agricultural Universities, PM-KISAN) in the farmer's native language and script.

## Key Engineering & Safety Features
- **Ultra-Low Memory Footprint:** Uses 4-bit NormalFloat (`nf4`) quantization with double quantization, requiring only **`2.531 GB`** peak VRAM during training and **`1.208 GB`** peak VRAM during offline inference.
- **Benchmark Gains:** Improved structured entity extraction accuracy from **`39.0%`** (Zero-Shot 1.5B baseline) to **`66.0%`** and offline snippet groundedness to **`78.0%`** on a 100-item multilingual evaluation set.
- **Agricultural Safety Guardrails:** Enforces CIBRC banned-pesticide filtering, mandatory **KVK / Kisan Call Centre (`1800-180-1551`)** escalation, and safe abstention for out-of-scope queries (such as veterinary or medical emergencies).

## Repository Structure
- `scripts/prepare_data.py` — Builds the multilingual instruction dataset and 100-item benchmark test split.
- `scripts/train_qlora.py` — Fine-tunes `Qwen2.5-1.5B-Instruct` with 4-bit NF4 QLoRA adapters.
- `scripts/evaluate.py` — Benchmarks Zero-Shot vs. Fine-Tuned performance, latency, and safety compliance.
- `scripts/demo.py` — Interactive offline CLI inference demo across Hindi, Gujarati, and Marathi.
- `docs/` — Detailed technical documentation (`TECHNICAL_REPORT.md` & `MODEL_CARD.md`).




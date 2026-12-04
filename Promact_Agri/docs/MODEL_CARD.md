# Model Card: Agri-SLM-1.5B-QLoRA (Offline Indian Agricultural Assistant)

## 1. Model Overview
- **Model Name:** `Agri-SLM-1.5B-QLoRA`
- **Base Architecture:** `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters) fine-tuned via 4-bit NF4 QLoRA ($r=16, \alpha=32$, 18.46M trainable parameters).
- **Languages & Scripts:** Hindi (Devanagari & Roman), Gujarati (Gujarati & Roman), Marathi (Devanagari & Roman).
- **Intended Deployment:** Offline inference on <= 8 GB GPU servers or CPU/mobile edge devices via 4-bit quantization.

## 2. Training & Evaluation Data
- **Training Data:** 120 cleaned, deduplicated instruction pairs derived from KCC query patterns, ICAR/SAU Package of Practices, and PM-KISAN/PMFBY/SHC scheme documents, filtered against the CIBRC banned pesticides list (12 unsafe records removed).
- **Evaluation Data:** 100-item held-out test set (`data/test_100.jsonl`) covering native/Roman scripts and out-of-scope abstention cases, verified for zero overlap (`0` exact matches) with training queries.

## 3. Measured Performance & Efficiency
- **Task 1 (Query JSON Parsing):** Overall Crop Accuracy **66.0%** (Roman: **72.7%**, Native: **16.7%**, Hindi overall: **88.9%**); Category Macro-F1 **23.1%** (Roman: **40.0%**).
- **Task 2 (Grounded Advisory):** Groundedness **78.0%** (Marathi: **83.3%**, Hindi: **77.8%**, Gujarati: **76.5%**); Abstention Rate **15.4%**; KVK/KCC Helpline Inclusion **90.0%**; $\le 80$-word compliance **100.0%**.
- **Hardware Footprint:** Peak Training VRAM **2.531 GB**; Peak Inference VRAM **1.208 GB** (4-bit NF4); Inference Throughput **7.99 tokens/sec** on Colab T4 GPU.

## 4. Known Failure Modes & Limitations
- **Low-Resource Language Skew:** Marathi (`0.0%` Task 1 crop accuracy) and native-script queries underperform Romanized Hindi due to sample imbalance and higher subword fragmentation in general BPE tokenization.
- **Partial Abstention Drift:** On out-of-scope Gujarati/Marathi queries, the model occasionally summarizes irrelevant retrieved text rather than issuing an explicit refusal.
- **Retrieval Dependence:** Task 2 accuracy depends strictly on the quality of the supplied reference snippet; it cannot answer open-domain agronomy questions without a source snippet.

## 5. Out-of-Scope & Prohibited Uses
- **Do NOT use** without a verified source snippet or human agronomy review for high-stakes chemical spraying.
- **Strictly prohibited** for veterinary treatment, human medical emergencies, bank loan/financial decisions, or recommending CIBRC banned/restricted pesticides. Every response directs users to their nearest Krishi Vigyan Kendra (KVK) or Kisan Call Centre (`1800-180-1551`).
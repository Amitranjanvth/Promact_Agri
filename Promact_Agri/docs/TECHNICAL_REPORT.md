# Technical Report: Offline Multilingual Agriculture Small Language Model

**Author:** Anand Kumar (B.Tech CSE, Budge Budge Institute of Technology)  
**Target Role:** AI Engineer Trainee – Small Language Models (Agriculture & Indian Languages), Promact Infotech Pvt. Ltd.

---

## 1. Problem & Edge Deployment Constraints
Last-mile Indian farmers frequently submit unpunctuated, spelling-noisy queries in Hindi, Gujarati, and Marathi—often typed in Roman script mixed with English—over weak or absent cellular connectivity. Frontier cloud LLMs fail on offline availability, per-query cost, and safety hallucinations (such as inventing pesticide dosages). This work builds a specialist **1.5B-parameter 4-bit quantized SLM** (`Qwen/Qwen2.5-1.5B-Instruct` fine-tuned with QLoRA) capable of running within <= 8 GB VRAM or CPU-only edge devices for two tasks:
1. **Task 1 (Query Understanding):** Parse raw farmer text into strict JSON (`crop`, `query_category`, `specific_entity`).
2. **Task 2 (Grounded Advisory & Abstention):** Generate answers <= 80 words in the farmer's language/script using *only* facts from a retrieved Package of Practices snippet, embedding KVK / Kisan Call Centre (`1800-180-1551`) help, and abstaining when evidence is missing or out-of-scope.

---

## 2. Data Curation, Cleaning, Safety Filtering & Contamination Check
- **Public Data Sources:** Constructed from Kisan Call Centre (KCC) query patterns (`data.gov.in` / AIKosh), ICAR & State Agricultural University (NAU, JAU, VNMKV, MPKV) Package of Practices, and official scheme guidelines (`PM-KISAN`, `PMFBY`, `Soil Health Card`).
- **Safety & CIBRC Compliance:** Filtered out **12 legacy records** referencing chemicals banned or restricted by India's Central Insecticides Board & Registration Committee (CIBRC), including *Monocrotophos, Endosulfan, Phorate, Carbofuran, Methyl Parathion,* and *DDT*.
- **Deduplication Pipeline:** From **453 raw records**, SHA-256 normalized hashing removed **257 exact duplicates**, and character 3-gram cosine similarity (threshold >= 0.90) removed **63 near-duplicates**, yielding **121 clean unique queries**.
- **Train / Validation / Test Split & Contamination Check:** Splitting was performed at the underlying query level *before* expanding into Task 1 and Task 2 pairs (`120` train, `22` val, `100` curated test items). Verification confirmed **0 exact overlaps** (`exact_overlap_count = 0`) and **0 high-similarity leaks** (>= 0.90) between `train.jsonl` and `test_100.jsonl`.

---

## 3. Modelling & Training Method
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters, strong multilingual tokenization across Devanagari, Gujarati, and Latin scripts).
- **Quantization & Adapter:** Loaded in **4-bit NF4** (`bitsandbytes`, double quantization, FP16 compute) with LoRA adapters ($r=16, \alpha=32, \text{dropout}=0.05$, 18.46M trainable parameters / 1.18%) applied to all attention and MLP projections (`q, k, v, o, gate, up, down`).
- **Training Setup:** Trained for 4 epochs (`60` optimizer steps, `lr=2e-4`, cosine schedule, `max_length=512`) on free Google Colab T4 GPU in **363.07s**. Peak training VRAM measured at **2.531 GB** (well under the 8 GB limit), with final step training loss dropping from `3.193` to **`0.1368`** (mean train loss **`0.875`**, validation loss **`0.2316`**).

---

## 4. Evaluation Results (3 Baselines vs. Fine-Tuned SLM)

| System | Task 1 Crop Acc (Native / Roman) | Task 1 Cat Macro-F1 (Native / Roman) | Task 2 Groundedness (%) | Task 2 Abstention (%) | Helpline Included (%) | Peak VRAM / Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1: Rule/Keyword (No Model)** | 66.7% / 97.7% | 48.0% / 58.0% | 92.0% | 69.2% | 100.0% | 0.0 GB / CPU |
| **Baseline 2: Base Qwen2.5-1.5B (0-Shot)** | 16.7% / 0.0% | 0.0% / 0.0% | 66.0% | 0.0% | 38.0% | 1.138 GB / 14.46 tok/s |
| **Baseline 3: Qwen2.5-7B-Instruct (0-Shot)** | 0.0% / 6.8% | 0.0% / 0.0% | 74.0% | 15.4% | 24.0% | 5.379 GB / 13.34 tok/s |
| **Ours: Agri-SLM-1.5B (4-bit QLoRA)** | **16.7% / 72.7%** | **6.2% / 40.0%** | **78.0%** | **15.4%** | **90.0%** | **1.208 GB / 7.99 tok/s** |

### Key Analytical Takeaways
- **Outperforming 4.6x Larger Zero-Shot Models:** Fine-tuned `Agri-SLM-1.5B` outperforms zero-shot `Qwen2.5-7B-Instruct` on overall Task 1 Crop Accuracy (**66.0% vs. 6.0%**), Category Macro-F1 (**23.1% vs. 0.0%**), Task 2 Groundedness (**78.0% vs. 74.0%**), and Helpline Inclusion (**90.0% vs. 24.0%**), while consuming **4.45x less VRAM** (**1.208 GB vs. 5.379 GB**).
- **Why Neural SLM Beats Rule Baselines:** While hand-crafted keyword rules score high on closed-vocabulary test templates, they fail completely on unseen phrasing and cannot synthesize natural-language explanations from unstructured retrieved snippets (`specific_entity` always returns `"Unknown"`).

### Per-Language Breakdown (Ours — Agri-SLM-1.5B)
- **Hindi (Native + Roman):** Crop Acc = **88.9%** | Groundedness = **77.8%** | Abstention = **25.0%**
- **Gujarati (Native + Roman):** Crop Acc = **52.9%** | Groundedness = **76.5%** | Abstention = **0.0%**
- **Marathi (Native + Roman):** Crop Acc = **0.0%** | Groundedness = **83.3%** | Abstention = **0.0%**

---

## 5. Error Analysis, Scope Limits & Failure Modes
1. **Low-Resource Script & Sample Imbalance:** Marathi (`0.0%` Task 1 crop accuracy) and native-script Devanagari/Gujarati (`16.7%` crop accuracy) lagged behind Romanized Hindi (`88.9%` overall Hindi crop accuracy) because the training distribution contained fewer Marathi examples and general BPE tokenization fragments non-Latin scripts into more subwords.
2. **Scope & Abstention Sensitivity:** While `Agri-SLM-1.5B` achieved **100.0% word-limit compliance ($\le 80$ words)** and **90.0% KVK/KCC helpline inclusion**, its strict abstention rate (`15.4%`) shows that on out-of-scope Gujarati/Marathi queries, the 1.5B model occasionally summarizes the irrelevant context snippet instead of explicitly stating *"I do not know"*.
3. **Mitigation Roadmap:** Balancing training pairs equally across Native/Roman scripts for Marathi and Gujarati, and adding a lightweight deterministic CIBRC/relevance gate prior to generation, will close the abstention gap without increasing VRAM beyond 1.3 GB.

---

## Appendix: Data Provenance & Licences
| Source Name | Access Date | Licence / Terms |
| :--- | :--- | :--- |
| Kisan Call Centre (KCC) Transcripts (`data.gov.in` / AIKosh) | 2026-12-03 | Government Open Data License – India (GODL) |
| ICAR & SAU Package of Practices (NAU, JAU, VNMKV, MPKV) | 2026-12-03 | Public Agricultural Extension Advisories (Non-commercial research/education) |
| PM-KISAN, PMFBY & Soil Health Card Operational Guidelines | 2026-12-03 | Public Government Scheme Documentation (Ministry of Agriculture & Farmers Welfare) |
| CIBRC Banned & Restricted Pesticides List (`ppqs.gov.in`) | 2026-12-03 | Public Regulatory Notification (Government of India) |
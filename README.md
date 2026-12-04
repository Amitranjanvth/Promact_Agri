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




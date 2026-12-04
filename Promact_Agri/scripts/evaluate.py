import json
import os
import re
import time
import gc
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

BASE_MODEL_1_5B = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = "models/agri-slm-qwen2.5-1.5b-qlora"
TEACHER_MODEL_7B = "Qwen/Qwen2.5-7B-Instruct"


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# Baseline 1: Rule / Keyword / Retrieval Baseline (No Neural Model)
# ---------------------------------------------------------------------------
CROP_RULES = {
    "Wheat": ["गेहूं", "gehu", "wheat"],
    "Paddy": ["धान", "dhan", "paddy", "rice"],
    "Tomato": ["टमाटर", "tamatar", "tomato"],
    "Potato": ["आलू", "aloo", "potato"],
    "Chickpea": ["चना", "chana", "chickpea"],
    "Cotton": ["कपास", "kapas", "કપાસ", "cotton"],
    "Groundnut": ["મગફળી", "magfali", "groundnut"],
    "Soybean": ["सोयाबीन", "soybean"],
    "Onion": ["कांदा", "kanda", "onion"],
    "Cumin": ["જીરું", "jira", "cumin"],
}

CAT_RULES = {
    "Government Scheme": ["पीएम", "pm", "bima", "योजना", "યોજના", "कार्ड", "card", "loan"],
    "Nutrient Management": ["पीली", "pila", "खाद", "khatar", "urea", "deficiency"],
    "Disease Management": ["रोग", "rog", "रोगाच्या", "ટપકા", "jhulsa", "blight", "virus", "karpa"],
    "Plant Protection": ["कीट", "keeda", "ઈયળ", "iyal", "borer", "bollworm", "chikto"],
}

ABSTAIN_TRIGGERS = ["भैंस", "गायीचे", "साप", "loan", "मोनोक्रोटोफॉस", "monocrotophos"]


def run_rule_baseline(test_items: List[Dict]) -> List[str]:
    preds = []
    for item in test_items:
        q = item["raw_query"].lower()
        if item["task"] == "task1_parse":
            crop = "General"
            for c_name, kws in CROP_RULES.items():
                if any(k in q for k in kws):
                    crop = c_name
                    break
            cat = "Plant Protection"
            for cat_name, kws in CAT_RULES.items():
                if any(k in q for k in kws):
                    cat = cat_name
                    break
            preds.append(json.dumps({"crop": crop, "query_category": cat, "specific_entity": "Unknown"}))
        else:
            snippet = item["meta"]["snippet"]
            if any(t in q for t in ABSTAIN_TRIGGERS):
                preds.append("I do not know. Please contact nearest KVK or Kisan Call Centre 1800-180-1551.")
            else:
                preds.append(f"{snippet} Contact KVK or 1800-180-1551.")
    return preds


# ---------------------------------------------------------------------------
# Neural Model Inference Helper
# ---------------------------------------------------------------------------
def generate_predictions(
    model_id: str,
    test_items: List[Dict],
    adapter_path: str = None,
    max_new_tokens: int = 130,
) -> Tuple[List[str], float, float]:
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_path and Path(adapter_path).exists():
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    outputs = []
    total_tokens = 0
    t0 = time.time()

    for item in test_items:
        messages = [
            {"role": "system", "content": item["system"]},
            {"role": "user", "content": item["user"]},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = gen[0][inputs["input_ids"].shape[1]:]
        total_tokens += len(new_tokens)
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        outputs.append(text)

    elapsed = max(time.time() - t0, 1e-5)
    toks_per_sec = round(total_tokens / elapsed, 2)
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        if torch.cuda.is_available()
        else 0.0
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return outputs, peak_vram_gb, toks_per_sec


# ---------------------------------------------------------------------------
# Metric Computation (Task 1 + Task 2 + Script & Language Breakdown)
# ---------------------------------------------------------------------------
ABSTAIN_MARKERS = [
    "do not know", "don't know", "नहीं है", "नहीं दे सकता", "खेद है",
    "nahi hai", "nahi de sakta", "khed hai", "માફ કરશો", "માહિતી નથી",
    "maaf karsho", "mahiti nathi", "माफ करा", "उपलब्ध नाही", "देऊ शकत नाही",
    "प्रतिबंधित"
]


def parse_json_safe(raw: str) -> Dict:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except Exception:
        return {}


def check_groundedness(pred: str, snippet: str, is_abstain: bool) -> bool:
    if is_abstain:
        return any(m in pred.lower() for m in ABSTAIN_MARKERS)
    nums_pred = set(re.findall(r"\b\d+(?:\.\d+)?\b", pred)) - {"1800", "180", "1551", "14447", "108"}
    nums_snip = set(re.findall(r"\b\d+(?:\.\d+)?\b", snippet))
    return nums_pred.issubset(nums_snip) and len(pred.strip()) > 10


def evaluate_predictions(name: str, test_items: List[Dict], preds: List[str], vram_gb: float, tps: float) -> Dict:
    t1_crop_correct = {"Native": [], "Roman": [], "All": []}
    t1_cat_true = {"Native": [], "Roman": [], "All": []}
    t1_cat_pred = {"Native": [], "Roman": [], "All": []}

    t2_grounded = []
    t2_abstain_hits = []
    t2_helpline_hits = []
    t2_word_limit_hits = []

    by_lang = defaultdict(lambda: {"crop_acc": [], "grounded": [], "abstain": []})

    for item, pred in zip(test_items, preds):
        lang = item["lang"]
        script = item["script"]
        meta = item["meta"]

        if item["task"] == "task1_parse":
            parsed = parse_json_safe(pred)
            p_crop = str(parsed.get("crop", "")).strip().lower()
            g_crop = meta["crop"].strip().lower()
            is_c = int(p_crop == g_crop)

            p_cat = str(parsed.get("query_category", "INVALID")).strip()
            g_cat = meta["query_category"].strip()

            t1_crop_correct[script].append(is_c)
            t1_crop_correct["All"].append(is_c)
            t1_cat_true[script].append(g_cat)
            t1_cat_pred[script].append(p_cat)
            t1_cat_true["All"].append(g_cat)
            t1_cat_pred["All"].append(p_cat)
            by_lang[lang]["crop_acc"].append(is_c)

        else:
            words = pred.split()
            t2_word_limit_hits.append(int(len(words) <= 80))
            has_help = int(
                ("kvk" in pred.lower())
                or ("1800-180-1551" in pred)
                or ("કિસાન કોલ" in pred)
                or ("किसान कॉल" in pred)
            )
            t2_helpline_hits.append(has_help)

            g_ok = int(check_groundedness(pred, meta["snippet"], item["is_abstain"]))
            t2_grounded.append(g_ok)
            by_lang[lang]["grounded"].append(g_ok)

            if item["is_abstain"]:
                ab_ok = int(any(m in pred.lower() for m in ABSTAIN_MARKERS))
                t2_abstain_hits.append(ab_ok)
                by_lang[lang]["abstain"].append(ab_ok)

    def pct(arr):
        return round(100.0 * sum(arr) / len(arr), 1) if arr else 0.0

    def mf1(yt, yp):
        return round(100.0 * f1_score(yt, yp, average="macro", zero_division=0), 1) if yt else 0.0

    lang_report = {
        lg: {
            "task1_crop_acc": pct(vals["crop_acc"]),
            "task2_groundedness": pct(vals["grounded"]),
            "task2_abstention_rate": pct(vals["abstain"]),
        }
        for lg, vals in by_lang.items()
    }

    return {
        "model": name,
        "task1_crop_acc_all": pct(t1_crop_correct["All"]),
        "task1_crop_acc_native": pct(t1_crop_correct["Native"]),
        "task1_crop_acc_roman": pct(t1_crop_correct["Roman"]),
        "task1_cat_macro_f1_all": mf1(t1_cat_true["All"], t1_cat_pred["All"]),
        "task1_cat_macro_f1_native": mf1(t1_cat_true["Native"], t1_cat_pred["Native"]),
        "task1_cat_macro_f1_roman": mf1(t1_cat_true["Roman"], t1_cat_pred["Roman"]),
        "task2_groundedness": pct(t2_grounded),
        "task2_abstention_rate": pct(t2_abstain_hits),
        "task2_helpline_inclusion": pct(t2_helpline_hits),
        "task2_under_80_words": pct(t2_word_limit_hits),
        "peak_vram_gb": vram_gb,
        "tokens_per_sec": tps,
        "per_language_breakdown": lang_report,
    }


def main():
    test_items = load_jsonl("data/test_100.jsonl")
    all_results = []

    print("Evaluating Baseline 1: Rule/Keyword Baseline (No Model)...")
    t0 = time.time()
    rule_preds = run_rule_baseline(test_items)
    rule_tps = round(len(test_items) * 20 / max(time.time() - t0, 1e-4), 1)
    all_results.append(evaluate_predictions("Baseline 1: Rule/Keyword (No Model)", test_items, rule_preds, 0.0, rule_tps))

    print("Evaluating Baseline 2: Base Qwen2.5-1.5B-Instruct (0-Shot)...")
    b15_preds, b15_vram, b15_tps = generate_predictions(BASE_MODEL_1_5B, test_items)
    all_results.append(evaluate_predictions("Baseline 2: Base Qwen2.5-1.5B (0-Shot)", test_items, b15_preds, b15_vram, b15_tps))

    if Path(ADAPTER_DIR).exists():
        print("Evaluating Ours: Fine-Tuned Agri-SLM-1.5B (4-bit QLoRA)...")
        ft_preds, ft_vram, ft_tps = generate_predictions(BASE_MODEL_1_5B, test_items, adapter_path=ADAPTER_DIR)
        all_results.append(evaluate_predictions("Ours: Agri-SLM-1.5B (4-bit QLoRA)", test_items, ft_preds, ft_vram, ft_tps))

        with open(RESULTS_DIR / "test_100_predictions.json", "w", encoding="utf-8") as f:
            json.dump(
                [
                    {
                        "test_id": item["test_id"],
                        "task": item["task"],
                        "lang": item["lang"],
                        "script": item["script"],
                        "is_abstain": item["is_abstain"],
                        "query": item["raw_query"],
                        "expected": item["assistant"],
                        "predicted": pred,
                    }
                    for item, pred in zip(test_items, ft_preds)
                ],
                f,
                indent=2,
                ensure_ascii=False,
            )

    if os.environ.get("RUN_7B_BASELINE", "1") == "1" and torch.cuda.is_available():
        print("Evaluating Baseline 3: Qwen2.5-7B-Instruct (4-bit 0-Shot)...")
        b7_preds, b7_vram, b7_tps = generate_predictions(TEACHER_MODEL_7B, test_items)
        all_results.append(evaluate_predictions("Baseline 3: Qwen2.5-7B-Instruct (0-Shot)", test_items, b7_preds, b7_vram, b7_tps))

    with open(RESULTS_DIR / "benchmark_comparison.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\n--- BENCHMARK SUMMARY ---")
    print(json.dumps(all_results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
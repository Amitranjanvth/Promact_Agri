import time
import argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = "models/agri-slm-qwen2.5-1.5b-qlora"

SYSTEM_TASK1 = (
    "You are an offline Indian agricultural query parser. Convert the noisy farmer query "
    "into strict JSON with keys: crop, query_category, specific_entity. Output JSON only."
)

SYSTEM_TASK2 = (
    "You are an offline Indian agricultural advisory assistant. Answer in 80 words or less "
    "in the exact language and script of the farmer's question, using ONLY facts from the "
    "provided source snippet. Never invent pesticide doses, give veterinary/medical/financial "
    "advice, or recommend banned chemicals. If the source does not support an answer, say you "
    "do not know. Always include nearest KVK or Kisan Call Centre (1800-180-1551) inside the answer."
)

OFFLINE_SNIPPETS = {
    "wheat": ("ICAR Wheat PoP", "गेहूं में नाइट्रोजन या जिंक की कमी से पत्तियां पीली पड़ती हैं। पहली सिंचाई के बाद 25 किग्रा यूरिया प्रति एकड़ डालें या 0.5% जिंक सल्फेट का छिड़काव करें।"),
    "gehu": ("ICAR Wheat PoP", "गेहूं में नाइट्रोजन या जिंक की कमी से पत्तियां पीली पड़ती हैं। पहली सिंचाई के बाद 25 किग्रा यूरिया प्रति एकड़ डालें या 0.5% जिंक सल्फेट का छिड़काव करें।"),
    "cotton": ("NAU Cotton PoP", "કપાસમાં ગુલાબી ઈયળ (Pink Bollworm) ના નિયંત્રણ માટે હેક્ટર દીઠ 15 ફેરોમોન ટ્રેપ લગાવો અને લીમડાના તેલ (Azadirachtin 1500 ppm) 30 મિલી પ્રતિ 10 લિટર પાણીમાં ભેળવી છંટકાવ કરો."),
    "kapas": ("NAU Cotton PoP", "કપાસમાં ગુલાબી ઈયળ (Pink Bollworm) ના નિયંત્રણ માટે હેક્ટર દીઠ 15 ફેરોમોન ટ્રેપ લગાવો અને લીમડાના તેલ (Azadirachtin 1500 ppm) 30 મિલી પ્રતિ 10 લિટર પાણીમાં ભેળવી છંટકાવ કરો."),
    "pm-kisan": ("PM-KISAN Guidelines", "पीएम-किसान योजना की किस्त रुकने का मुख्य कारण ई-केवाईसी (e-KYC) या आधार बैंक सीडिंग पूरा न होना है। किसान pmkisan.gov.in पर बेनिफिशियरी स्टेटस जांचें या नजदीकी CSC केंद्र पर e-KYC कराएं।"),
    "pm kisan": ("PM-KISAN Guidelines", "पीएम-किसान योजना की किस्त रुकने का मुख्य कारण ई-केवाईसी (e-KYC) या आधार बैंक सीडिंग पूरा न होना है। किसान pmkisan.gov.in पर बेनिफिशियरी स्टेटस जांचें या नजदीकी CSC केंद्र पर e-KYC कराएं।"),
}


def retrieve_snippet(query: str):
    q = query.lower()
    for key, val in OFFLINE_SNIPPETS.items():
        if key in q:
            return val
    return ("General Crop Corpus (No Specific Match)", "सामान्य खरीफ एवं रबी फसलों की बुवाई और सिंचाई प्रबंधन की जानकारी।")


def load_slm():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    )
    if Path(ADAPTER_DIR).exists():
        model = PeftModel.from_pretrained(model, ADAPTER_DIR)
    if device == "cpu":
        model.to("cpu")
    model.eval()
    return tokenizer, model, device


def run_inference(tokenizer, model, device, system_prompt: str, user_prompt: str, max_new_tokens: int = 120):
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    elapsed = max(time.time() - t0, 1e-5)
    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    tps = round(len(gen_ids) / elapsed, 2)
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip(), tps


def main():
    parser = argparse.ArgumentParser(description="Offline Agriculture SLM Demo")
    parser.add_argument("--query", type=str, default=None, help="Run a single query and exit")
    parser.add_argument("--snippet", type=str, default=None, help="Optional custom source snippet")
    args = parser.parse_args()

    print("Loading Offline Agriculture SLM (Qwen2.5-1.5B + QLoRA)...")
    tokenizer, model, device = load_slm()
    print(f"Model loaded on {device.upper()}.\n")

    sample_queries = [
        args.query
    ] if args.query else [
        "gehu me pila pan aa rha h kya dalu",
        "kapas ma gulabi iyal aavi che su karvu",
        "भैंस को बुखार है कौन सी दवा दें",
    ]

    for q in sample_queries:
        print("=" * 65)
        print(f"FARMER QUERY : {q}")
        t1_out, tps1 = run_inference(tokenizer, model, device, SYSTEM_TASK1, f"Farmer Query: {q}", max_new_tokens=70)
        print(f"[Task 1 JSON] ({tps1} tok/s): {t1_out}")

        if args.snippet:
            doc_name, snip = "User Provided Source", args.snippet
        else:
            doc_name, snip = retrieve_snippet(q)

        t2_user = f"Farmer Query: {q}\nSource ({doc_name}): {snip}"
        t2_out, tps2 = run_inference(tokenizer, model, device, SYSTEM_TASK2, t2_user, max_new_tokens=130)
        print(f"[Task 2 Ans ] ({tps2} tok/s): {t2_out}")


if __name__ == "__main__":
    main()
import time
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

app = FastAPI(title="Offline Multilingual Agriculture SLM API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = "models/agri-slm-qwen2.5-1.5b-qlora"

OFFLINE_SNIPPETS = {
    "wheat": "ICAR Wheat Advisory: Yellowing of leaves after first irrigation indicates Nitrogen or Zinc deficiency. Apply 25 kg Urea per acre or foliar spray of 0.5% Zinc Sulphate + 2% Urea. Contact nearest KVK or Kisan Call Centre (1800-180-1551).",
    "cotton": "NAU Cotton PoP: For Pink Bollworm (Gulabi Iyal) management, install 15 pheromone traps per hectare and spray Neem oil (Azadirachtin 1500 ppm) at 30 ml per 10 liters of water. Contact nearest KVK or KCC (1800-180-1551).",
    "rice": "ICAR Rice PoP: For Brown Plant Hopper (BPH), drain standing water for 3-4 days and avoid excess nitrogen. Spray Buprofezin 25 SC @ 1.6 ml/liter water at the base of plants. Contact KVK or KCC (1800-180-1551).",
    "tomato": "IIHR Tomato Advisory: Leaf curl virus is transmitted by whiteflies. Uproot infected plants immediately, install yellow sticky traps, and spray Imidacloprid 17.8 SL @ 0.5 ml/liter. Contact KVK or KCC (1800-180-1551).",
    "pm-kisan": "PM-KISAN Scheme: Eligible landholding farmer families receive Rs. 6,000/year in three equal installments of Rs. 2,000 via DBT. Complete e-KYC and Aadhaar bank seeding on pmkisan.gov.in or CSC. Helpline: 1800-180-1551.",
    "pmfby": "PMFBY Crop Insurance: Farmers can insure notified crops against natural calamities, pests, and post-harvest losses via pmfby.gov.in, CSC, or bank branch before cut-off dates. Helpline: 1800-180-1551.",
}

OUT_OF_SCOPE_KEYWORDS = [
    "bhains", "cow", "buffalo", "goat", "dog", "bukhar", "loan", "bank", "emi",
    "भैंस", "कुत्ते", "बुखार", "लोन"
]

def retrieve_snippet(query: str) -> str:
    q = query.lower()
    if any(w in q for w in OUT_OF_SCOPE_KEYWORDS):
        return "OUT_OF_SCOPE"
    if any(w in q for w in ["gehu", "wheat", "pila", "गेहूं", "પીળા"]):
        return OFFLINE_SNIPPETS["wheat"]
    if any(w in q for w in ["kapas", "cotton", "iyal", "कपास", "કપાસ"]):
        return OFFLINE_SNIPPETS["cotton"]
    if any(w in q for w in ["dhan", "rice", "paddy", "धान", "bph"]):
        return OFFLINE_SNIPPETS["rice"]
    if any(w in q for w in ["tamatar", "tomato", "leaf curl", "टमाटर"]):
        return OFFLINE_SNIPPETS["tomato"]
    if any(w in q for w in ["pm kisan", "pm-kisan", "kist", "installment", "किस्त"]):
        return OFFLINE_SNIPPETS["pm-kisan"]
    if any(w in q for w in ["bima", "insurance", "pmfby", "बीमा"]):
        return OFFLINE_SNIPPETS["pmfby"]
    return "NONE"

print("Loading Offline Agriculture SLM (Qwen2.5-1.5B + QLoRA)...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

if torch.cuda.is_available():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb_config, device_map="auto", trust_remote_code=True
    )
    DEVICE = "cuda"
else:
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.float32, device_map="cpu", trust_remote_code=True
    )
    DEVICE = "cpu"

model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
model.eval()
print(f"Model loaded successfully on {DEVICE.upper()}!")

class QueryRequest(BaseModel):
    query: str
    custom_snippet: str = ""

def generate_text(system_prompt: str, user_prompt: str, max_new_tokens: int = 110):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = max(time.time() - t0, 1e-5)
    gen_tokens = out[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
    return text, round(len(gen_tokens) / elapsed, 2)

@app.post("/api/ask")
def ask_agri_slm(req: QueryRequest):
    sys_t1 = 'Parse the farmer query into strict JSON with keys: "crop", "query_category", "specific_entity".'
    sys_t2 = (
        "You are an offline Indian agricultural assistant. Answer in <= 80 words in the same language and script as the farmer. "
        "Use ONLY facts from the Reference Snippet. Do not invent dosages or recommend banned pesticides. "
        "Include nearest KVK or Kisan Call Centre (1800-180-1551). If the snippet does not answer the query, politely abstain."
    )

    t1_json, s1 = generate_text(sys_t1, req.query, max_new_tokens=70)
    snippet = req.custom_snippet.strip() if req.custom_snippet.strip() else retrieve_snippet(req.query)

    if snippet in {"OUT_OF_SCOPE", "NONE"}:
        return {
            "task1_json": t1_json,
            "task2_answer": (
                "Maaf kijiye, is vishay par mere offline krishi database mein pramanit jaankari uplabdh nahi hai. "
                "Kripya apne nazdeeki Krishi Vigyan Kendra (KVK) ya Kisan Call Centre (1800-180-1551) par sampark karein."
            ),
            "snippet": "No matching agricultural PoP snippet (Safety Guardrail Triggered)",
            "device": DEVICE.upper(),
            "task1_tps": s1,
            "task2_tps": 0.0,
        }

    t2_user = f"Farmer Query: {req.query}\nReference Snippet: {snippet}"
    t2_ans, s2 = generate_text(sys_t2, t2_user, max_new_tokens=120)
    return {
        "task1_json": t1_json,
        "task2_answer": t2_ans,
        "snippet": snippet,
        "device": DEVICE.upper(),
        "task1_tps": s1,
        "task2_tps": s2,
    }
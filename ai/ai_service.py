
# ai_service.py
import json, re
from collections import Counter
from typing import Dict, List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL_NAME = "Qwen/Qwen2-7B-Instruct"
SIX = ["기쁨","슬픔","분노","불안","당황","상처"]

STOPWORDS = set("""
오늘 어제 내일 지금 그냥 정말 너무 매우 조금 약간 진짜 같은 것 같다 같아
그리고 그래서 그런데 하지만 또한
""".split())

def extract_keywords_simple(text: str, top_k: int = 3) -> List[str]:
    tokens = re.findall(r"[가-힣]{2,}", text)
    tokens = [t for t in tokens if t not in STOPWORDS]
    if not tokens:
        return []
    cnt = Counter(tokens)
    return [w for w, _ in cnt.most_common(top_k)]

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    quantization_config=bnb_config,
    trust_remote_code=True,
)
model.eval()

def qwen_chat(messages, max_new_tokens=260, temperature=0.6, top_p=0.9) -> str:
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            repetition_penalty=1.08,
        )

    gen_ids = outputs[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

def extract_json_obj(s: str) -> Dict:
    m = re.search(r"\{[\s\S]*\}", s)
    if not m:
        raise ValueError("JSON을 찾지 못했습니다.")
    return json.loads(m.group(0))

def normalize_emotion(dist: Dict) -> Dict[str, float]:
    d = {k: float(dist.get(k, 0.0)) for k in SIX}
    s = sum(d.values())
    if s <= 0:
        d["불안"] = 1.0
        s = 1.0
    return {k: v/s for k, v in d.items()}

def estimate_emotion_dist(user_text: str) -> Dict[str, float]:
    prompt = f"""
너는 한국어 일기의 감정을 분석한다.
감정은 반드시 다음 6개만 사용: {SIX}
각 값은 0~1 실수이고 합은 1이어야 한다.
반드시 JSON만 출력해.

형식:
{{"기쁨":0,"슬픔":0,"분노":0,"불안":0,"당황":0,"상처":0}}

[일기]
{user_text}
""".strip()

    raw = qwen_chat([
        {"role":"system","content":"You are a Korean emotion analysis AI."},
        {"role":"user","content":prompt},
    ], max_new_tokens=180)

    obj = extract_json_obj(raw)
    return normalize_emotion(obj)

def generate_empathy(user_text: str, emotion_dist: Dict[str,float], keywords: List[str]) -> str:
    top = sorted(emotion_dist.items(), key=lambda x: x[1], reverse=True)[:2]
    top_emotions = [top[0][0], top[1][0]]

    prompt = f"""
너는 공감형 상담 AI다. 판단/훈계 없이 따뜻하게 공감한다.
길이: 3~5문장, 한국어 존댓말.
가능하면 키워드 1~2개를 자연스럽게 포함한다.

[일기]
{user_text}

[감정분포]
{emotion_dist}

[상위감정]
{top_emotions}

[키워드]
{", ".join(keywords)}
""".strip()

    return qwen_chat([
        {"role":"system","content":"You are a warm Korean counselor."},
        {"role":"user","content":prompt},
    ], max_new_tokens=240)

def analyze_diary(user_text: str) -> Dict:
    keywords = extract_keywords_simple(user_text, top_k=3)
    emotion_dist = estimate_emotion_dist(user_text)
    message = generate_empathy(user_text, emotion_dist, keywords)
    return {
        "keywords": keywords,
        "emotion_dist": emotion_dist,
        "message": message,
        "model_info": {"llm": MODEL_NAME, "quant": "4bit", "emotion_scheme": "6 emotions"},
    }

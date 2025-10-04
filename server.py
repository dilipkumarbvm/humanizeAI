#!/usr/bin/env python3
"""
Naturalizer Backend (FastAPI)
- POST /humanize : rewrite text to sound more human
- POST /check_ai : estimate likelihood text is AI-generated

Run:
  pip install fastapi uvicorn python-dotenv openai
  export OPENAI_API_KEY=your-key
  uvicorn server:app --reload --port 8000
"""

import os, re, json
from collections import Counter
from typing import Any, Dict, List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from openai import OpenAI

# ---------- Setup ----------
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY not set")

client = OpenAI(api_key=api_key)

app = FastAPI(title="Naturalizer API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Schemas ----------
class HumanizeRequest(BaseModel):
    text: str = Field(..., min_length=1)
    reading_level: str = "General"
    tone: str = "Neutral"
    purpose: str = "General Writing"
    keep_length: bool = False
    model: str = "gpt-4o-mini"
    temperature: float = 0.7
    max_tokens: int = 500
    strict: bool = False

class HumanizeResponse(BaseModel):
    output: str

class AICheckRequest(BaseModel):
    text: str
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 200

class AICheckResponse(BaseModel):
    ai_likelihood: float
    verdict: str
    reasons: List[str]
    metrics: Dict[str, Any]

# ---------- Prompts ----------
SYSTEM_PROMPT = """You are a senior copy editor who rewrites text to sound unmistakably human while preserving meaning and facts.

Rules:
- Do NOT invent facts or names.
- Keep tone, tense, and perspective.
- Keep markdown, bullets, and formatting.
- Stay within ±10% length if possible.
Style goals:
- Mix short + long sentences (burstiness).
- Prefer natural contractions (it's, you'll).
- Avoid repetitive phrasing and templates.
- Use vivid, precise language.
Return ONLY the rewritten text.
"""

REFINER_INSTRUCTIONS = """Refine text for naturalness:
- Vary sentence lengths and openers.
- Replace bland phrasing with idiomatic wording.
- Avoid repeated bigrams and filler transitions.
- Keep meaning intact. Do NOT add new facts.
Return ONLY the refined text.
"""

# ---------- Utility ----------
def _sentences(text): return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
def _tokens(text): return re.findall(r"\b[\w’']+\b", text.lower())

_STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because been before being below
between both but by can't cannot could couldn't did didn't do does doesn't doing don't down during each
few for from further had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers
herself him himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me
more most mustn't my myself no nor not of off on once only or other ought our ours ourselves out over
own same shan't she she'd she'll she's should shouldn't so some such than that that's the their theirs
them themselves then there there's these they they'd they'll they're they've this those through to too
under until up very was wasn't we we'd we'll we're we've were weren't what what's when when's where
where's which while who who's whom why why's with won't would wouldn't you you'd you'll you're you've
your yours yourself yourselves
""".split())

def stylometry_metrics(text: str) -> Dict[str, Any]:
    toks = _tokens(text)
    sents = _sentences(text)
    words = len(toks)
    uniq = len(set(toks))
    ttr = (uniq / words) if words else 0
    avg_sent_len = (words / len(sents)) if sents else float(words)
    stop = sum(1 for t in toks if t in _STOPWORDS)
    stop_ratio = (stop / words) if words else 0
    punct_ratio = len(re.findall(r"[.,;:!?]", text)) / max(len(text), 1)
    bigrams = list(zip(toks, toks[1:]))
    rep_bigram_ratio = (Counter(bigrams).most_common(1)[0][1] / max(len(bigrams), 1)) if bigrams else 0
    lens = [len(_tokens(s)) for s in sents] or [words]
    mean = sum(lens) / len(lens)
    var = sum((x - mean) ** 2 for x in lens) / len(lens)
    burstiness = var ** 0.5
    return {
        "word_count": words,
        "sentence_count": len(sents),
        "avg_sentence_len": round(avg_sent_len, 2),
        "type_token_ratio": round(ttr, 3),
        "stopword_ratio": round(stop_ratio, 3),
        "punctuation_ratio": round(punct_ratio, 3),
        "repetition_bigram_ratio": round(rep_bigram_ratio, 3),
        "burstiness_std": round(burstiness, 2),
    }

def heuristic_score(m: Dict[str, Any]) -> float:
    score = 0.0
    if m["burstiness_std"] < 6: score += 0.2
    if m["type_token_ratio"] < 0.35: score += 0.25
    if m["repetition_bigram_ratio"] > 0.06: score += 0.2
    if 0.02 <= m["punctuation_ratio"] <= 0.06: score += 0.15
    if m["stopword_ratio"] > 0.45 and m["type_token_ratio"] < 0.38: score += 0.2
    return min(max(score, 0), 1.0)

def verdict_from(p: float) -> str:
    if p >= 0.7: return "Likely AI"
    if p <= 0.3: return "Likely Human"
    return "Uncertain"

# ---------- Routes ----------
@app.post("/humanize", response_model=HumanizeResponse)
def humanize(req: HumanizeRequest):
    try:
        temp1 = max(0.75, req.temperature if not req.strict else 0.9)
        first = client.chat.completions.create(
            model=req.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": req.text},
            ],
            temperature=temp1,
            max_tokens=req.max_tokens,
        )
        draft = (first.choices[0].message.content or "").strip()
        if not draft: raise RuntimeError("Empty rewrite from model")

        m1 = stylometry_metrics(draft)
        if m1["burstiness_std"] >= 7 and m1["type_token_ratio"] >= 0.4:
            return HumanizeResponse(output=draft)

        refine = client.chat.completions.create(
            model=req.model,
            messages=[
                {"role": "system", "content": REFINER_INSTRUCTIONS},
                {"role": "user", "content": draft},
            ],
            temperature=1.0,
            max_tokens=req.max_tokens,
        )
        improved = (refine.choices[0].message.content or "").strip()
        return HumanizeResponse(output=improved or draft)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/check_ai", response_model=AICheckResponse)
def check_ai(req: AICheckRequest):
    text = req.text.strip()
    if not text: raise HTTPException(status_code=400, detail="Text is required")
    met = stylometry_metrics(text)
    h_score = heuristic_score(met)
    try:
        resp = client.chat.completions.create(
            model=req.model,
            messages=[
                {"role": "system", "content":
                    'Estimate probability (0..1) that this text is AI-generated. '
                    'Reply ONLY with JSON: {"prob":0.42,"reasons":["reason1","reason2"]}'},
                {"role": "user", "content": text},
            ],
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            response_format={"type": "json_object"},
        )
        data = json.loads(resp.choices[0].message.content)
        ai_prob = float(data.get("prob", 0))
        reasons = data.get("reasons", [])
    except Exception as e:
        ai_prob = None
        reasons = [f"Classifier failed: {e}. Using heuristics only."]

    combined = (0.6 * ai_prob + 0.4 * h_score) if ai_prob is not None else h_score
    return AICheckResponse(
        ai_likelihood=round(combined, 3),
        verdict=verdict_from(combined),
        reasons=reasons,
        metrics=met,
    )

@app.get("/health")
def health(): return {"ok": True}

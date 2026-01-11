from __future__ import annotations
import os, sys
from typing import List, Optional, Any, Dict

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForCausalLM
import transformers as _hf  # monkey-patch için

MODEL_DIR = os.getenv("SINEGRAF_MODEL_DIR", "SINEGRAF_CAUSAL_LM")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---- Özel sınıfları görünür yap ----
sys.path.insert(0, os.path.join(os.getcwd(), MODEL_DIR))
try:
    from configuration_sinegraf import SinegrafConfig  # noqa: F401
    from modeling_sinegraf import SinegrafForCausalLM  # noqa: F401
    from tokenization_sinegraf import SinegrafTokenizerHF  # noqa: F401
    setattr(_hf, "SinegrafConfig", SinegrafConfig)
    setattr(_hf, "SinegrafForCausalLM", SinegrafForCausalLM)
    setattr(_hf, "SinegrafTokenizerHF", SinegrafTokenizerHF)
except Exception as e:
    raise RuntimeError(f"Özel sınıflar import edilemedi: {e}")

# ---- Model/Tokenizer yükle + checkpoint anahtar düzeltme ----
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True)

    # Checkpoint’teki 'embedding.embedding.weight' -> modelde 'embedding.token_embed.weight'
    sd_path = os.path.join(MODEL_DIR, "pytorch_model.bin")
    if os.path.isfile(sd_path):
        try:
            ckpt = torch.load(sd_path, map_location="cpu")
            if (
                "embedding.embedding.weight" in ckpt
                and "embedding.token_embed.weight" not in ckpt
            ):
                ckpt["embedding.token_embed.weight"] = ckpt.pop("embedding.embedding.weight")
                missing, unexpected = model.load_state_dict(ckpt, strict=False)
                print(f"[remap] missing={missing}, unexpected={unexpected}")
        except Exception as e:
            print(f"[remap warning] Ağırlık anahtarı dönüştürülürken hata: {e}")

    model.to(DEVICE)
    model.eval()
except Exception as e:
    raise RuntimeError(f"Model yüklenemedi: {e}")

app = FastAPI(title="Sinegraf Mini API", version="1.1")

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage] = Field(default_factory=list)
    max_tokens: int = 64
    temperature: float = 1.0
    top_k: int = 32
    top_p: float = 0.9
    stream: Optional[bool] = False
    n: Optional[int] = 1

@app.get("/healthz")
def healthz():
    return {"status": "ok", "device": DEVICE, "model_dir": MODEL_DIR}

@app.get("/v1/models")
def list_models():
    return {"data": [{"id": "sinegraf", "object": "model"}]}

@app.post("/v1/chat/completions")
def chat(req: ChatRequest) -> Dict[str, Any]:
    try:
        prompt = ""
        for m in req.messages:
            if m.role.lower() == "user":
                prompt = m.content
        if not prompt and req.messages:
            prompt = req.messages[-1].content
        if not prompt:
            raise HTTPException(status_code=400, detail="Boş prompt")

        inputs = tokenizer(prompt, return_tensors="pt")
        input_len = int(inputs["input_ids"].shape[-1])
        if DEVICE == "cuda":
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=int(req.max_tokens),
                temperature=float(req.temperature),
                top_k=int(req.top_k),
                top_p=float(req.top_p),
                do_sample=True,
            )

        text = tokenizer.decode(out_ids[0], skip_special_tokens=True)
        completion_tokens = max(0, len(out_ids[0]) - input_len)
        return {
            "id": "chatcmpl-sinegraf",
            "object": "chat.completion",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
            ],
            "model": req.model or "sinegraf",
            "usage": {
                "prompt_tokens": input_len,
                "completion_tokens": completion_tokens,
                "total_tokens": input_len + completion_tokens,
            },
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference hatası: {e}")

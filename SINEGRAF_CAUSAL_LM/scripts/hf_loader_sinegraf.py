# scripts/hf_loader_sinegraf.py
import sys, json, torch
from pathlib import Path

def _read_cfg():
    # UTF-8 BOM güvenli okuma
    with open("config.json", "r", encoding="utf-8-sig") as f:
        return json.load(f)

def _load_state():
    return torch.load("pytorch_model.bin", map_location="cpu")

def _import_model():
    # Esnek import (dosya adın Sinegraf_model.py veya Sinegraf_model.py içindeki sınıf SinegrafModel ise yakalar)
    try:
        from Sinegraf_model import SinegrafModel as CoreModel
        return CoreModel
    except Exception:
        # Yedek: modeling_sinegraf içinden çekmeyi dene
        try:
            from modeling_sinegraf import SinegrafCore as CoreModel
            return CoreModel
        except Exception as e:
            raise RuntimeError(f"Model sinifi bulunamadi: {e}")

def _import_tokenizer():
    # Sırasıyla birkaç olası ad:
    for mod, cls in [
        ("tokenization_sinegraf", "SinegrafTokenizerHF"),
        ("Sinegraf_tokenizer", "SinegrafTokenizer"),
        ("sinegraf_tokenizer", "SinegrafTokenizer"),
    ]:
        try:
            m = __import__(mod, fromlist=[cls])
            return getattr(m, cls)
        except Exception:
            pass
    # Çok basit yedek: JSON vocab ile düz encoder/decoder
    class FallbackTok:
        def __init__(self):
            import json
            with open("sinegraf_vocab.json", "r", encoding="utf-8") as f:
                self.stoi = json.load(f)
            # ters sözlük
            self.itos = {int(v): k for k, v in self.stoi.items()} if isinstance(next(iter(self.stoi.values())), int) \
                        else {v: k for k, v in self.stoi.items()}
            self.vocab_size = len(self.itos)
            # özeller (varsa tokenizer_config.json içinden da çekilebilir)
            self.eos_id = 59 if 59 in self.itos else None

        def encode(self, text):
            # çok naive (kelime-bazlı) – gerçek tokenizer'ın varsa zaten o import edilecek
            ids = []
            for ch in text:
                ids.append(self.stoi.get(ch, self.stoi.get("<unk>", 0)))
            return torch.tensor(ids, dtype=torch.long)

        def decode(self, ids):
            if isinstance(ids, torch.Tensor):
                ids = ids.tolist()
            toks = [self.itos.get(i, "") for i in ids]
            return "".join(toks)
    return FallbackTok

def main():
    cfg = _read_cfg()
    state = _load_state()
    CoreModel = _import_model()
    TokCls = _import_tokenizer()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Konfig değerleri
    vocab_size     = int(cfg.get("vocab_size", 0))
    embedding_dim  = int(cfg.get("embedding_dim", cfg.get("n_embd", 0)))
    num_heads      = int(cfg.get("num_heads", cfg.get("n_head", 0)))
    num_layers     = int(cfg.get("num_layers", cfg.get("n_layer", 0)))
    context_length = int(cfg.get("context_length", cfg.get("n_positions", 128)))

    # Model
    model = CoreModel(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        num_heads=num_heads,
        context_length=context_length,
        num_layers=num_layers,
        device=device,
    ).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()

    # Tokenizer
    tok = TokCls()

    # Prompt
    prompt = sys.stdin.read().strip()
    if not prompt:
        prompt = "Merhaba!"

    # Encode (kırp: sadece son context_length)
    x = tok.encode(prompt)
    if isinstance(x, torch.Tensor):
        x = x.to(dtype=torch.long)
    if x.numel() > context_length:
        x = x[-context_length:]

    with torch.no_grad():
        out_ids = model.generate(
            x=x.to(device),
            max_new_tokens=int(cfg.get("gen_max_new_tokens", 64)),
            temperature=float(cfg.get("gen_temperature", 1.0)),
            top_k=int(cfg.get("gen_top_k", 32)),
            top_p=float(cfg.get("gen_top_p", 0.9)),
        )

    text = tok.decode(out_ids)
    # <unk> temizliği (varsa)
    print(text.replace("<unk>", ""))

if __name__ == "__main__":
    main()

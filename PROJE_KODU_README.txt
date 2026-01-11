MODEL: SINEGRAF_CAUSAL_LM

1) GENEL BİLGİ
- Bu klasör (SINEGRAF_CAUSAL_LM) Türkçe nedensel dil modeli (decoder-only, causal LM) içerir.
- Model tam parametre (full fine-tuning) yöntemiyle güncellenmiştir; LoRA/adapter yoktur veya merge edilmiştir.
- Eğitim verisi Türkçe ağırlıklıdır ve Türk kültür bağlamını temsil eden metinleri içerir.
- HuggingFace Transformers formatındadır (config.json + tokenizer + wrapper dosyaları).
- Tüm metin dosyaları UTF-8 (BOM’suz) kaydedilmiştir.

2) KLASÖR İÇERİĞİ (SINEGRAF_CAUSAL_LM/)
- pytorch_model.bin                       → Eğitilmiş ağırlıklar (tek dosya)
- config.json                             → model_type, auto_map, hiperparametreler
- configuration_sinegraf.py               → SinegrafConfig
- modeling_sinegraf.py                    → SinegrafForCausalLM
- tokenization_sinegraf.py                → SinegrafTokenizerHF (“slow”)
- sinegraf_vocab.json, tokenizer_config.json, special_tokens_map.json
- Sinegraf_* modülleri (embedding, attention, block, norm, mlp…)
- scripts/
    - hf_loader_sinegraf.py               → DESTEKLEYİCİ: Custom HF loader (stdin→stdout)
    - requirements.txt                    → HF/servis bağımlılıkları (Torch ayrı kurulur)

3) KURULUM (LOKAL)
Windows (PowerShell):
    cd SINEGRAF_CAUSAL_LM
    python -m venv .venv; . .\.venv\Scripts\Activate.ps1
    pip install -r scripts\requirements.txt
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.2   # CPU Torch

Linux/Mac:
    cd SINEGRAF_CAUSAL_LM
    python -m venv .venv && . .venv/bin/activate
    pip install -r scripts/requirements.txt
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.2   # CPU Torch

Not: GPU kullanılacaksa uygun CUDA sürümüne karşılık gelen Torch kurulmalıdır.

4) ÇALIŞTIRMA SEÇENEKLERİ

4.A) Transformers ile (trust_remote_code=True)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    mdir = "SINEGRAF_CAUSAL_LM"
    tok = AutoTokenizer.from_pretrained(mdir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(mdir, trust_remote_code=True)
    out = model.generate(**tok("Merhaba", return_tensors="pt"),
                         max_new_tokens=64, temperature=1.0, top_k=32, top_p=0.9)
    print(tok.decode(out[0], skip_special_tokens=True))

4.B) DESTEKLEYİCİ — Custom HF Loader (önerilen hızlı test)
Windows:
    "Merhaba" | python scripts\hf_loader_sinegraf.py
Linux/Mac:
    echo "Merhaba" | python scripts/hf_loader_sinegraf.py

5) ÖNERİLEN INFERENCE PARAMETRELERİ
- max_new_tokens: 64
- temperature: 1.0
- top_k: 32
- top_p: 0.9
- context_length: 128

6) vLLM UYARISI / DESTEKLEME
- Mimari adı `SinegrafForCausalLM`’dir. vLLM’in yerleşik listesinde olmayabilir ve
  “Model architectures ['SinegrafForCausalLM'] are not supported for now.” uyarısı görülebilir.
- Bu yüzden 4.B’deki Custom HF loader **destekleyici** olarak sağlanmıştır.

7) ÇAĞRI BEYANLARI (Madde 5.2.2 / 5.2.4)
- 5.2.2: Model tam parametre eğitimiyle güncellenmiştir (adapter/LoRA yoktur / merge edilmiştir).
  Eğitim kümesi Türkçe ağırlıklı ve Türk kültür bağlamını temsil eden metinlerden derlenmiştir.
  [Özet metrik: ~N doküman, ~M token; ağırlıkla kamu/telifsiz içerikler; Türkçe oranı ~%Z.]
- 5.2.4: Performans, TÜBİTAK’ın karşılaştırmalı analiz aracıyla ölçülecektir.
  Önerilen inference parametreleri Bölüm 5’tedir.


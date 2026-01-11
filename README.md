# LLMProject2 — SINEGRAF_CAUSAL_LM (Decoder-Only Transformer / Causal Language Model)

Bu repo, **decoder-only Transformer** mimarisiyle (Causal Language Modeling / autoregressive next-token prediction) geliştirilmiş **SINEGRAF** adlı deneysel dil modeli çalışmasının **tam paket** kaynaklarını içerir. Amaç; bir LLM’in temel bileşenlerini (tokenizasyon, causal self-attention, decoder blokları, inference akışı ve basit servisleme) akademik bir çerçevede **uçtan uca** ve **yeniden çalıştırılabilir** şekilde sunmaktır.

> Not: Bu proje akademik/öğrenme amaçlıdır; üretim ortamı için garanti vermez.



## İçerik (Kısa)

- Causal Language Model yaklaşımıyla metin üretimi
- Model/Tokenizer kodları ve proje klasör yapısı
- Basit yerel servis (server)
- Örnek istek gövdesi (req.json)
- Bağımlılıklar (requirements.txt)
- (Varsa) Docker ile çalıştırma desteği



## Repo Yapısı

Aşağıdaki isimler projede bulunabilir (pakete göre değişebilir):

- `SINEGRAF_CAUSAL_LM/`  
  Çekirdek model kodları (tokenizer, causal attention, decoder blokları, inference yardımcıları)

- `model/`  
  Model ağırlıkları / checkpoint / çıktı dosyaları (varsa)

- `data/`  
  Veri veya örnek dosyalar (varsa)

- `server.py`  
  Yerel ortamda modeli servis eden basit sunucu

- `req.json`  
  Sunucuya örnek JSON istek gövdesi

- `requirements.txt`  
  Python bağımlılıkları

- `Dockerfile` ve/veya `tools/`  
  Container tabanlı çalıştırma (varsa)



## Kurulum ve Çalıştırma (Windows / PowerShell)

Repo kök dizininde:

1) Sanal ortam:

python -m venv .venv
.\.venv\Scripts\Activate.ps1


Bağımlılık yükle:

pip install -r .\requirements.txt


Sunucuyu çalıştır:

python .\server.py

Örnek İstek (req.json)

Sunucu çalışırken aynı klasörde:

curl -X POST "http://127.0.0.1:8000/" `
  -H "Content-Type: application/json" `
  --data-binary "@req.json"


Eğer endpoint/port farklıysa, server.py içinde tanımlı adres/route’a göre URL’yi güncelle.

Akademik Not

Causal LM yaklaşımı, her adımda bir sonraki token’ı üretmek için P(x_t | x_<t) koşullu olasılığını öğrenir. Decoder-only Transformer’da, geleceği görmemesi için causal mask uygulanır. Tipik yapı taşları:

Token/Position Embedding

Multi-Head Self-Attention (causal mask)

Feed-Forward (MLP)

LayerNorm + Residual bağlantılar

Büyük Dosyalar Hakkında

GitHub pratik limitleri nedeniyle çok büyük checkpoint/zip dosyaları sorun çıkarabilir (özellikle 100MB+). Büyük dosyalar gerekiyorsa:

Git LFS kullanımı veya

GitHub Releases’e “asset” olarak yükleme
önerilir.

Lisans

Akademik gösterim/öğrenme amaçlı paylaşım.

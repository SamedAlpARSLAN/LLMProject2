#!/usr/bin/env python
# scripts/data_preparation.py


import argparse
import json
import glob
import re
import sys
from pathlib import Path
from typing import List, Tuple

import torch
from PyPDF2 import PdfReader

# -------------------------------------------------
# Proje içi modülleri import edebilmek için path ayarı
# -------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
SEARCH_LOCATIONS = [
    ROOT_DIR / "src" / "Sinegraf",
    ROOT_DIR / "src",
    ROOT_DIR,
]
for loc in SEARCH_LOCATIONS:
    if loc.exists():
        sys.path.insert(0, str(loc))

from Sinegraf_tokenizer import SinegrafTokenizer  # noqa: E402


# -------------------------------------------------
# Yardımcı I/O fonksiyonları
# -------------------------------------------------
def _read_pdf(pdf_path: Path) -> str:
    """
    Tek bir PDF dosyasının bütün sayfalarını oku.
    Sayfalar arası \n\n ile birleştirilir.
    Şifreli / kilitli PDF'ler burada patlayabilir, bu yüzden çağıran fonksiyon
    try/except ile sarmalayacak.
    """
    reader = PdfReader(str(pdf_path))
    collected_pages = []
    for pg in reader.pages:
        txt = pg.extract_text() or ""
        collected_pages.append(txt.strip())
    return "\n\n".join(collected_pages).strip()


def _read_txt(txt_path: Path) -> str:
    """
    Normal .txt dosyasını oku.
    UTF-8 decode edilmeye çalışılır, hata veren karakterler atlanır.
    """
    return txt_path.read_text(encoding="utf-8", errors="ignore")


def _collect_input_paths(inputs: List[str]) -> List[Path]:
    """
    Kullanıcının verdiği girdileri genişletir.
    Girdi olarak şu tipler olabilir:
      - Tek dosya yolu
      - Klasör (içindeki *.pdf / *.txt dosyalarını RECURSIVE toplar)
      - Wildcard (örn. data\\**\\*.pdf)
    Çıktı:
      - Gerçekten var olan dosyaların Path listesi
      - Benzersiz
      - Deterministik sıralı (yol adına göre sort)
    """
    gathered: List[Path] = []

    for raw in inputs:
        raw_str = str(raw)
        p = Path(raw)

        # 1) wildcard / glob paterni mi?
        if any(ch in raw_str for ch in ["*", "?"]):
            for match in glob.glob(raw_str):
                gathered.append(Path(match))
            continue

        # 2) klasör mü?
        if p.is_dir():
            # rglob ile hem .pdf hem .txt
            for cand in list(p.rglob("*.pdf")) + list(p.rglob("*.txt")):
                gathered.append(cand)
            continue

        # 3) doğrudan dosya olarak ekle
        gathered.append(p)

    # benzersiz + var olan
    uniq: List[Path] = []
    seen = set()
    for path_obj in gathered:
        if path_obj.exists() and path_obj not in seen:
            uniq.append(path_obj)
            seen.add(path_obj)

    # deterministik sırala
    uniq = sorted(uniq, key=lambda pp: str(pp).lower())
    return uniq


# -------------------------------------------------
# Metin temizleme / normalize etme
# -------------------------------------------------
def _normalize_text_layout(text: str) -> str:
    """
    PDF/TXT kaynaklı bozuklukları toparlar:
    - CRLF -> LF
    - tab -> tek boşluk
    - aşırı boşlukları sadeleştir
    - aşırı boş satırları 2 satıra indir
    Türkçe karakterlere özellikle dokunmuyoruz.
    """
    # CRLF/CR -> LF
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Tab karakterlerini boşluğa çevir
    text = text.replace("\t", " ")

    # Aynı satırda 2+ boşluğu tek boşluğa indir
    text = re.sub(r"[ ]{2,}", " ", text)

    # 4 veya daha fazla ardışık boş satır -> 2 boş satıra indir
    text = re.sub(r"\n{4,}", "\n\n", text)

    # baş / son kırp
    return text.strip()


def _load_and_clean_documents(paths: List[Path]) -> Tuple[List[str], List[str]]:
    """
    Her dosyayı oku + normalize et.
    Desteklenen uzantılar: .pdf, .txt
    Desteklenmeyen / okunamayan dosyalarda hata almak yerine SKIP yapıyoruz.
    Dönüş:
      docs_clean : başarılı şekilde okunup temizlenen metinler
      skipped    : okunamayan dosyalar hakkında bilgi mesajları
    """
    docs_clean: List[str] = []
    skipped_info: List[str] = []

    for p in paths:
        ext = p.suffix.lower()
        try:
            if ext == ".pdf":
                raw_text = _read_pdf(p)
            elif ext == ".txt":
                raw_text = _read_txt(p)
            else:
                # desteklenmeyen tip => geç
                continue
        except Exception as err:
            # Şifreli PDF / DRM / bozuk dosya vs.
            skipped_info.append(f"{p.name} -> {err}")
            continue

        normed = _normalize_text_layout(raw_text)
        if normed.strip():
            docs_clean.append(normed)

    return docs_clean, skipped_info


# -------------------------------------------------
# Korpus birleştirme / tokenizasyon
# -------------------------------------------------
def _pick_eos_token(tokenizer: SinegrafTokenizer) -> str | None:
    """
    Tokenizer sözlüğünde hangi <eos>-benzeri işaret varsa onu seç.
    Bulamazsak None döner.
    """
    for candidate in ["<eos>", "</s>", "<EOS>"]:
        if candidate in tokenizer.vocab:
            return candidate
    return None


def _merge_docs_with_eos(documents: List[str], tokenizer: SinegrafTokenizer) -> str:
    """
    Doküman listesini tek büyük metin halinde birleştir.
    Eğer tokenizer içinde bir <eos>/<EOS></s> vb. token varsa
    aralara onu yerleştir.
    Yoksa sadece çift newline ile ayır.
    """
    if not documents:
        return ""

    eos_token = _pick_eos_token(tokenizer)
    if eos_token is None:
        # fallback: dokümanlar arası sadece boş satır
        return "\n\n".join(documents)

    # Örnek birleşim:
    # "doc1 ... \n <eos> \n doc2 ... \n <eos> \n doc3 ..."
    separator = f"\n {eos_token} \n"
    return separator.join(documents)


def _encode_corpus(tokenizer: SinegrafTokenizer, corpus_text: str) -> torch.Tensor:
    """
    Tek büyük corpus string'ini alıp (greedy subword ile) ID dizisine çevir.
    Dönen değer 1D LongTensor olacak.
    Boş metin durumunda boş tensor döner.
    """
    if not corpus_text.strip():
        return torch.tensor([], dtype=torch.long)

    tok_ids = tokenizer.encode(corpus_text)  # encode() zaten LongTensor döndürüyor bizde
    if not isinstance(tok_ids, torch.Tensor):
        tok_ids = torch.tensor(tok_ids, dtype=torch.long)

    return tok_ids.to(dtype=torch.long)


# -------------------------------------------------
# main() akışı
# -------------------------------------------------
def _parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--tokenizer",
        type=str,
        required=True,
        help="tokenizer.json yolu (ör: model/tokenizer.json)",
    )
    ap.add_argument(
        "--inputs",
        type=str,
        nargs="+",
        required=True,
        help="Ham veri kaynakları: .pdf / .txt / klasör / wildcard (*.pdf)",
    )
    ap.add_argument(
        "--out_pt",
        type=str,
        required=True,
        help="Çıkacak token id tensörü (.pt) ör: data/processed/tokens.pt",
    )
    ap.add_argument(
        "--out_meta",
        type=str,
        required=True,
        help="Çıkacak meta json dosyası ör: data/processed/meta.json",
    )

    return ap.parse_args()


def main():
    args = _parse_args()

    tok_path = Path(args.tokenizer)
    pt_out_path = Path(args.out_pt)
    meta_out_path = Path(args.out_meta)

    # Çıktı klasörlerini oluştur
    pt_out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_out_path.parent.mkdir(parents=True, exist_ok=True)

    # Tokenizer'ı yükle
    tokenizer = SinegrafTokenizer(str(tok_path))

    # Girdi path'lerini topla
    src_paths = _collect_input_paths(args.inputs)
    if not src_paths:
        raise SystemExit("Hiç dosya bulunamadı. --inputs parametresini kontrol et.")

    # Dosyaları oku & temizle
    docs_clean, skipped_list = _load_and_clean_documents(src_paths)

    if skipped_list:
        print("[uyarı] Aşağıdaki dosyalar okunamadı / şifreli, SKIP edildi:")
        for msg in skipped_list:
            print(f"   - {msg}")

    if not docs_clean:
        raise SystemExit(
            "Hiç okunabilir doküman yok. Hepsi boş ya da şifreli olabilir."
        )

    print(f"[OK] {len(docs_clean)} doküman işlendi.")

    # Dokümanları tek korpusla birleştir (<eos> gibi ayırıcıyla)
    corpus_full_text = _merge_docs_with_eos(docs_clean, tokenizer)

    # Token ID'lerine çevir
    token_tensor = _encode_corpus(tokenizer, corpus_full_text)
    total_token_count = int(token_tensor.numel())
    print(f"[OK] Toplam {total_token_count} token ID üretildi.")

    # .pt olarak kaydet
    torch.save(token_tensor, pt_out_path)
    print(f"[OK] Kaydedildi -> {pt_out_path}")

    # meta.json oluştur
    pad_id_val = tokenizer.vocab.get("<pad>")
    eos_choice = _pick_eos_token(tokenizer)
    eos_id_val = tokenizer.vocab.get(eos_choice) if eos_choice else None

    meta_blob = {
        "num_documents": len(docs_clean),
        "total_tokens": total_token_count,
        "vocab_size": tokenizer.vocab_size,
        "pad_id": pad_id_val,
        "eos_id": eos_id_val,
        "source_files": [str(p) for p in src_paths],
    }

    meta_out_path.write_text(
        json.dumps(meta_blob, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[OK] Meta -> {meta_out_path}")


if __name__ == "__main__":
    main()

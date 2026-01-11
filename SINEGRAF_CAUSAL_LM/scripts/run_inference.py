# run_inference.py


import argparse
import sys
import glob
from pathlib import Path
from datetime import datetime
from typing import List

import torch
from PyPDF2 import PdfReader

# ---------------------------------------------------------
# Proje içi modülleri bulabilmek için sys.path hazırlığı
# ---------------------------------------------------------
ROOT_PATH = Path(__file__).resolve().parents[1]
SEARCH_LOCATIONS = [ROOT_PATH / "src" / "Sinegraf", ROOT_PATH / "src", ROOT_PATH]
for loc in SEARCH_LOCATIONS:
    if loc.exists():
        sys.path.insert(0, str(loc))

try:
    from Sinegraf_model import SinegrafModel
    from Sinegraf_tokenizer import SinegrafTokenizer
except Exception as import_exc:
    raise SystemExit(
        f"Modül import hatası: {import_exc}\n"
        "Lütfen src\\Sinegraf\\ içindeki Sinegraf_*.py dosyalarının konumunu kontrol et."
    )


# ---------------------------------------------------------
# Yardımcı fonksiyonlar
# ---------------------------------------------------------
def read_text_from_pdf(pdf_path: Path) -> str:
    """
    Tek bir PDF dosyasını oku ve tüm sayfaların metnini birleştir.
    """
    reader = PdfReader(str(pdf_path))
    pages_text = []
    for pg in reader.pages:
        txt = pg.extract_text() or ""
        pages_text.append(txt.strip())
    return "\n\n".join(pages_text).strip()


def gather_pdfs(items: List[str]) -> list[Path]:
    """
    Kullanıcının verdiği pdf yollarını genişlet:
    - Tek dosya
    - Klasör (içindeki *.pdf)
    - Wildcard (glob, örn. data\\raporlar\\*.pdf)
    Çıktıda benzersiz ve gerçekten var olan yollar döndürülür.
    """
    collected = []
    for entry in (items or []):
        pattern = str(entry)

        # wildcard varsa direkt glob uygula
        if any(ch in pattern for ch in ("*", "?")):
            collected.extend(Path(p) for p in glob.glob(pattern))
            continue

        path_obj = Path(pattern)
        if path_obj.is_dir():
            # klasördeki bütün .pdf dosyalarını al
            collected.extend(sorted(path_obj.glob("*.pdf")))
        else:
            collected.append(path_obj)

    unique_paths = []
    seen = set()
    for p in collected:
        if p.exists() and p not in seen:
            seen.add(p)
            unique_paths.append(p)

    return unique_paths


def to_pdf(
    text_path: Path,
    pdf_path: Path,
    font_ttf: Path | None = None,
    title: str | None = None,
):
    """
    Üretilen model çıktısını PDF'e yazar.
    Türkçe karakter sorunlarına karşı font_ttf (ör: NotoSans) verilmesi tavsiye edilir.
    """
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    can = canvas.Canvas(str(pdf_path), pagesize=A4)
    page_w, page_h = A4

    # Yazı tipi belirle
    if font_ttf and Path(font_ttf).exists():
        pdfmetrics.registerFont(TTFont("DocFont", str(font_ttf)))
        font_name = "DocFont"
    else:
        font_name = "Helvetica"  # fallback

    # Başlangıç konumu
    can.setFont(font_name, 12)
    cursor_y = page_h - 20 * mm

    # Opsiyonel başlık
    if title:
        can.setFont(font_name, 14)
        can.drawString(20 * mm, cursor_y, title)
        can.setFont(font_name, 12)
        cursor_y -= 10 * mm

    left_margin = 20 * mm
    right_margin = page_w - 20 * mm
    usable_width = right_margin - left_margin

    # Metni oku
    text_content = Path(text_path).read_text(encoding="utf-8")

    # Satır sarma (word wrap)
    for raw_line in text_content.splitlines():
        line = raw_line.rstrip("\n")

        # Boş satırlar için sadece satır atla
        if not line:
            cursor_y -= 6 * mm
            if cursor_y < 20 * mm:
                can.showPage()
                can.setFont(font_name, 12)
                cursor_y = page_h - 20 * mm
            continue

        buffer_line = ""
        for word in line.split(" "):
            candidate = (buffer_line + " " + word).strip()
            if can.stringWidth(candidate, font_name, 12) <= usable_width:
                buffer_line = candidate
            else:
                can.drawString(left_margin, cursor_y, buffer_line)
                cursor_y -= 6 * mm
                buffer_line = word
                if cursor_y < 20 * mm:
                    can.showPage()
                    can.setFont(font_name, 12)
                    cursor_y = page_h - 20 * mm

        if buffer_line:
            can.drawString(left_margin, cursor_y, buffer_line)
            cursor_y -= 6 * mm
            if cursor_y < 20 * mm:
                can.showPage()
                can.setFont(font_name, 12)
                cursor_y = page_h - 20 * mm

    can.save()


def load_checkpoint(checkpoint_path: Path) -> tuple[dict, dict]:
    """
    train_Sinegraf.py'nin save_checkpoint() çıktısını yükler.
    Döndürdüğü:
      model_state : state_dict (ağırlıklar)
      cfg         : config dict (mimarinin boyut bilgileri)
    """
    payload = torch.load(str(checkpoint_path), map_location="cpu")
    if "model_state" not in payload or "config" not in payload:
        raise SystemExit(
            "Checkpoint formatı beklenen yapıda değil. "
            "train_Sinegraf.py ile üretilmiş bir .pth dosyası kullanmalısın."
        )
    return payload["model_state"], payload["config"]


def _assemble_prompt_text(
    direct_prompt: str | None,
    prompt_file: str | None,
    single_pdf: str | None,
    pdf_list: list[str] | None,
) -> str:
    """
    Kullanıcının verdiği argümanlardan birleşik prompt metni oluştur.
    Öncelik sırası:
    - direct_prompt (--prompt)
    - prompt_file (--prompt_file)
    Ardından PDF içerikleri eklenir.
    """
    # 1. Temel metin
    if direct_prompt:
        base_prompt = direct_prompt
    elif prompt_file:
        base_prompt = Path(prompt_file).read_text(
            encoding="utf-8", errors="ignore"
        )
    else:
        base_prompt = ""

    # 2. PDF kaynaklarını birleştir
    all_pdf_paths = []
    if single_pdf:
        all_pdf_paths += [single_pdf]
    if pdf_list:
        all_pdf_paths += pdf_list

    pdf_paths_resolved = gather_pdfs(all_pdf_paths)

    if pdf_paths_resolved:
        pdf_chunks = []
        for p in pdf_paths_resolved:
            pdf_txt = read_text_from_pdf(p)
            pdf_chunks.append(f"\n\n===== {p.name} =====\n\n{pdf_txt}")
        combined_pdf_text = "".join(pdf_chunks).strip()

        if base_prompt.strip():
            final_prompt = (base_prompt + "\n\n" + combined_pdf_text).strip()
        else:
            final_prompt = combined_pdf_text
    else:
        final_prompt = base_prompt

    if not final_prompt.strip():
        raise SystemExit(
            "Prompt boş. --prompt, --prompt_file ya da --pdf_in/--pdfs vermen gerekiyor."
        )

    return final_prompt


def _instantiate_model_from_cfg(
    cfg: dict,
    override_num_heads: int | None,
    device: str,
) -> SinegrafModel:
    """
    Checkpoint içindeki config sözlüğünden aynı mimariyi tekrar kur.
    override_num_heads verilmişse num_heads bununla değiştirilir.
    """
    vocab_size = int(cfg["vocab_size"])
    embedding_dim = int(cfg["embedding_dim"])
    context_length = int(cfg["context_length"])
    num_layers = int(cfg["num_layers"])

    if override_num_heads is not None:
        num_heads_use = int(override_num_heads)
    else:
        num_heads_use = int(cfg["num_heads"])

    model = SinegrafModel(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        num_heads=num_heads_use,
        context_length=context_length,
        num_layers=num_layers,
        device=device,
    ).to(device)

    return model


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="train_Sinegraf.py çıktısı .pth dosyası",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        required=True,
        help="tokenizer.json yolu",
    )

    # İsteğe bağlı: num_heads'ı override etmek için
    parser.add_argument(
        "--override_num_heads",
        type=int,
        default=None,
        help="(opsiyonel) checkpoint içindeki num_heads yerine bunu kullan",
    )

    # Prompt kaynakları
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Doğrudan string prompt",
    )
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=None,
        help="TXT dosyasından prompt",
    )
    parser.add_argument(
        "--pdf_in",
        type=str,
        default=None,
        help="Tek PDF yolu veya klasör",
    )
    parser.add_argument(
        "--pdfs",
        nargs="+",
        default=None,
        help="Birden fazla PDF: dosya/klasör/wildcard",
    )

    # Sampling ayarları
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=32)
    parser.add_argument("--top_p", type=float, default=0.9)

    # Çıktı yolları
    parser.add_argument(
        "--out_txt",
        type=str,
        default=None,
        help="model cevabı .txt olarak kaydedilecek yol",
    )
    parser.add_argument(
        "--out_pdf",
        type=str,
        default=None,
        help="model cevabı PDF olarak kaydedilecek yol",
    )
    parser.add_argument(
        "--font_ttf",
        type=str,
        default=None,
        help="PDF için TrueType font (Türkçe karakter desteği)",
    )

    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    tok_path = Path(args.tokenizer)

    # ----------------------------------------------------------------
    # 1) Checkpoint'i yükle, model_state ve cfg al
    # ----------------------------------------------------------------
    model_state, cfg = load_checkpoint(ckpt_path)

    # ----------------------------------------------------------------
    # 2) Prompt metnini hazırla
    # ----------------------------------------------------------------
    prompt_text = _assemble_prompt_text(
        direct_prompt=args.prompt,
        prompt_file=args.prompt_file,
        single_pdf=args.pdf_in,
        pdf_list=args.pdfs,
    )

    # ----------------------------------------------------------------
    # 3) Tokenizer ve encode
    # ----------------------------------------------------------------
    tokenizer = SinegrafTokenizer(str(tok_path))

    # Güvenlik: tokenizer vocab_size == checkpoint vocab_size?
    if hasattr(tokenizer, "vocab_size"):
        if tokenizer.vocab_size != int(cfg["vocab_size"]):
            raise SystemExit(
                f"Tokenizer vocab_size ({tokenizer.vocab_size}) != "
                f"checkpoint vocab_size ({cfg['vocab_size']}). "
                "Yanlış tokenizer.json kullanıyor olabilirsin."
            )

    prompt_ids_tensor = tokenizer.encode(prompt_text)  # [T] long

    # ----------------------------------------------------------------
    # 4) Modeli instantiate et, ağırlıkları yükle, eval'e al
    # ----------------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _instantiate_model_from_cfg(
        cfg=cfg,
        override_num_heads=args.override_num_heads,
        device=device,
    )
    model.load_state_dict(model_state, strict=True)
    model.eval()

    # ----------------------------------------------------------------
    # 5) Generate
    # ----------------------------------------------------------------
    with torch.no_grad():
        generated_token_ids = model.generate(
            x=prompt_ids_tensor.to(device),
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )

    # generated_token_ids tipik olarak Python list[int] biçiminde
    raw_out_text = tokenizer.decode(generated_token_ids)

    # Küçük temizlik: "<unk>" sembollerini kaldır
    cleaned_out_text = raw_out_text.replace("<unk>", "")

    # ----------------------------------------------------------------
    # 6) Çıktıyı dosyalara yaz
    # ----------------------------------------------------------------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = ROOT_PATH / "outputs" / "runs" / timestamp
    default_txt_path = run_dir / "out.txt"

    txt_out_path = Path(args.out_txt) if args.out_txt else default_txt_path
    txt_out_path.parent.mkdir(parents=True, exist_ok=True)
    txt_out_path.write_text(cleaned_out_text, encoding="utf-8")

    # PDF üretilecekse PDF'e de bas
    if args.out_pdf:
        pdf_out_path = Path(args.out_pdf)
        pdf_out_path.parent.mkdir(parents=True, exist_ok=True)
        to_pdf(
            text_path=txt_out_path,
            pdf_path=pdf_out_path,
            font_ttf=Path(args.font_ttf) if args.font_ttf else None,
            title="TR-LLM Çıktı (Sinegraf)",
        )

    # Konsola da bas
    print(cleaned_out_text)


if __name__ == "__main__":
    main()

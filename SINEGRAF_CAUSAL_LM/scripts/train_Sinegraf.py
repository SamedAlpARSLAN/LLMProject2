# train_Sinegraf.py
#


import argparse
from pathlib import Path
import sys
import time
import json  # (json aslında burada çok az kullanılıyor ama orijinal importlarda vardı)
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm

# -------------------------------------------------
# Proje içi modülleri import edebilmek için path ayarı
# -------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
SEARCH_PATHS = [
    ROOT_DIR / "src" / "Sinegraf",
    ROOT_DIR / "src",
    ROOT_DIR,
]
for p in SEARCH_PATHS:
    if p.exists():
        sys.path.insert(0, str(p))

from Sinegraf_tokenizer import SinegrafTokenizer
from Sinegraf_model import SinegrafModel
from text_dataset import create_data_loader


def build_dataloader(
    token_ids,
    tokenizer,
    context_length: int,
    batch_size: int,
    stride: int,
    device: str,
):
    """
    token_ids  : uzun ID listesi (corpus)
    tokenizer  : SinegrafTokenizer objesi; buradan pad_id alınır
    """
    pad_id = tokenizer.vocab["<pad>"]
    loader = create_data_loader(
        token_ids=token_ids,
        context_length=context_length,
        stride=stride,
        batch_size=batch_size,
        pad_id=pad_id,
        shuffle=True,
        device=device,
        num_workers=0,
    )
    return loader


def save_checkpoint(
    out_dir: Path,
    model: SinegrafModel,
    config: dict,
    train_state: dict,
    step: int,
):
    """
    Model ağırlıklarını ve bazı meta bilgileri tek bir .pth dosyasına yazar.
    Dosya adı step numarasına göre belirlenir.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"Sinegraf_step{step:06d}.pth"

    bundle = {
        "model_state": model.state_dict(),
        "config": config,
        "train_state": train_state,
    }

    torch.save(bundle, ckpt_path)
    print(f"[save] checkpoint yazıldı -> {ckpt_path}")


def train_one_epoch(
    model: SinegrafModel,
    dataloader,
    optimizer: AdamW,
    device: str,
    pad_id: int,
    global_step_start: int,
    print_every: int,
    save_every: int,
    out_dir: Path,
    base_config: dict,
    epoch_index: int,
):
    """
    Tek bir epoch'u yürütür:
    - DataLoader içindeki tüm batch'ler üzerinde dolaşır
    - Loss hesaplar, geriye yayılım yapar
    - Belirli aralıklarda loss loglar ve checkpoint yazar
    """

    model.train()
    rolling_loss_sum = 0.0
    global_step = global_step_start
    last_loss_val = 0.0

    progress = tqdm(dataloader, desc=f"[epoch {epoch_index}]")
    for batch_in, batch_tgt in progress:
        # batch_in/batch_tgt : [B, T]
        batch_in = batch_in.to(device)
        batch_tgt = batch_tgt.to(device)

        optimizer.zero_grad()

        # model çıktısı: [B, T, V]
        logits = model(batch_in)

        # CrossEntropyLoss için flatten
        # logits -> [B*T, V], targets -> [B*T]
        B, T, V = logits.shape
        ce_loss = F.cross_entropy(
            logits.view(B * T, V),
            batch_tgt.view(B * T),
            ignore_index=pad_id,
        )

        ce_loss.backward()
        optimizer.step()

        loss_float = float(ce_loss.item())
        rolling_loss_sum += loss_float
        last_loss_val = loss_float
        global_step += 1

        # tqdm bar üst bilgisi
        progress.set_postfix(loss=loss_float)

        # periyodik log
        if global_step % print_every == 0:
            avg_loss = rolling_loss_sum / print_every
            print(f"[log] step={global_step} avg_loss={avg_loss:.4f}")
            rolling_loss_sum = 0.0

        # periyodik checkpoint
        if global_step % save_every == 0:
            snapshot_state = {
                "epoch": epoch_index,
                "global_step": global_step,
                "loss": last_loss_val,
            }
            save_checkpoint(
                out_dir=out_dir,
                model=model,
                config=base_config,
                train_state=snapshot_state,
                step=global_step,
            )

    return global_step, last_loss_val


def _parse_args():
    parser = argparse.ArgumentParser()

    # veri / tokenizer
    parser.add_argument(
        "--tokenizer",
        type=str,
        required=True,
        help="model/tokenizer.json yolu",
    )
    parser.add_argument(
        "--tokens_pt",
        type=str,
        required=True,
        help="data/processed/tokens.pt (ID listesi)",
    )

    # model mimarisi
    parser.add_argument("--embedding_dim", type=int, required=True)
    parser.add_argument("--num_heads", type=int, required=True)
    parser.add_argument("--num_layers", type=int, required=True)
    parser.add_argument("--context_length", type=int, required=True)

    # eğitim hiperparametreleri
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument(
        "--stride",
        type=int,
        default=128,
        help="pencere kaydırma adımı (varsayılan 128)",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--print_every", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=500)

    # çıktı klasörü
    parser.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="checkpoint klasörü (ör: model/checkpoints)",
    )

    return parser.parse_args()


def main():
    args = _parse_args()

    # cihaz belirle
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[info] device = {device}")

    # tokenizer yükle
    tokenizer = SinegrafTokenizer(args.tokenizer)
    vocab_size = tokenizer.vocab_size
    pad_id = tokenizer.vocab["<pad>"]

    print(f"[info] vocab_size = {vocab_size}")
    print(f"[info] pad_id     = {pad_id}")

    # token_ids yükle
    token_blob = torch.load(args.tokens_pt)
    # tokens.pt bazen tensor bazen list olabilir; burada hepsini list[int]'e indirgeriz
    if isinstance(token_blob, torch.Tensor):
        token_ids = token_blob.tolist()
    else:
        token_ids = list(token_blob)

    print(f"[info] Toplam token sayısı: {len(token_ids)}")

    # DataLoader oluştur
    loader = build_dataloader(
        token_ids=token_ids,
        tokenizer=tokenizer,
        context_length=args.context_length,
        batch_size=args.batch_size,
        stride=args.stride,
        device=device,
    )

    # Modeli kur
    model = SinegrafModel(
        vocab_size=vocab_size,
        embedding_dim=args.embedding_dim,
        num_heads=args.num_heads,
        context_length=args.context_length,
        num_layers=args.num_layers,
        device=device,
    ).to(device)

    # Optimizasyon
    optim = AdamW(model.parameters(), lr=args.lr)

    # Checkpoint'e yazılacak konfig bilgisi
    base_config = {
        "vocab_size": vocab_size,
        "embedding_dim": args.embedding_dim,
        "num_heads": args.num_heads,
        "context_length": args.context_length,
        "num_layers": args.num_layers,
    }

    current_step = 0
    final_loss_val = None
    out_dir = Path(args.out_dir)

    # Eğitim döngüsü (epoch bazlı)
    for ep_idx in range(args.epochs):
        print(f"[epoch] {ep_idx} başlıyor...")

        current_step, final_loss_val = train_one_epoch(
            model=model,
            dataloader=loader,
            optimizer=optim,
            device=device,
            pad_id=pad_id,
            global_step_start=current_step,
            print_every=args.print_every,
            save_every=args.save_every,
            out_dir=out_dir,
            base_config=base_config,
            epoch_index=ep_idx,
        )

    # Son durumda final snapshot al
    last_state = {
        "epoch": args.epochs - 1,
        "global_step": current_step,
        "loss": float(final_loss_val) if final_loss_val is not None else None,
    }

    save_checkpoint(
        out_dir=out_dir,
        model=model,
        config=base_config,
        train_state=last_state,
        step=current_step,
    )

    print("[done] Eğitim tamamlandı.")


if __name__ == "__main__":
    main()

import torch
import torch.nn as nn

from Sinegraf_decoder_block import SinegrafDecoderBlock
from Sinegraf_embedding import SinegrafEmbedding


class SinegrafModel(nn.Module):
    """
    Dil modeli çekirdeği.

    Bileşenler:
    - Gömme katmanı (token + konum bilgisini birleştiren kısım)
    - Birden fazla tekrar eden decoder bloğu (self-attention + MLP)
    - Çıktıyı kelime olasılıklarına çeviren lm_head (linear)

    Girdi (forward):  [B, T]  -> token id dizisi (long)
    Çıkış (forward):  [B, T, V] -> her konum için vocab logits
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        num_heads: int,
        context_length: int,
        num_layers: int,
        device: str,
    ):
        super().__init__()

        # 1) Token + positional embedding tarafı
        self.embedding = SinegrafEmbedding(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            context_length=context_length,
            device=device,
        )

        # 2) Transformer benzeri blok yığını
        self.layers = nn.Sequential(
            *[
                SinegrafDecoderBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    context_length=context_length,
                    device=device,
                )
                for _ in range(num_layers)
            ]
        )

        # 3) Son projeksiyon: her token konumu için vocab logits
        self.lm_head = nn.Linear(
            in_features=embedding_dim,
            out_features=vocab_size,
            device=device,
        )

        # generate() içinde lazım olacak bilgileri tut
        self.device = device
        self.context_length = context_length  # önemli: context penceresi sınırı

    def _forward_stack(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Gömme -> bloklar -> lm_head öncesi temsil.
        """
        hidden = self.embedding(token_ids)  # [B, T, E]
        hidden = self.layers(hidden)        # [B, T, E]
        return hidden                       # [B, T, E]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T] (token id'leri)
        dönüş: logits [B, T, V]
        """
        representation = self._forward_stack(x)       # [B, T, E]
        logits = self.lm_head(representation)         # [B, T, V]
        return logits

    # --- sampling yardımcıları ---

    @staticmethod
    def _top_p_filtering(logits: torch.Tensor, top_p: float) -> torch.Tensor:
        """
        nucleus sampling (top-p) için logits budama.

        logits: [V] tek adımlık dağılım
        top_p  : (0,1] aralığında kümülatif olasılık eşiği

        Çıktı:
        - sadece en yüksek olasılıkları kapsayan minimum kesitteki tokenlar
          -inf olmayan olarak kalır
        - geri kalan her şey -inf olur
        """

        # Skorları büyükten küçüğe sırala
        sorted_vals, sorted_idx = torch.sort(logits, descending=True)

        # Bu skorları softmax'la olasılığa çevir -> kümülatif topla
        probs_sorted = torch.softmax(sorted_vals, dim=-1)
        cum_probs = probs_sorted.cumsum(dim=-1)

        # Eşik üstündeki kısımları işaretle
        drop_mask = cum_probs > top_p

        # ilk token her zaman kalsın
        shifted = drop_mask[..., :-1].clone()
        shifted = torch.cat(
            [torch.zeros_like(shifted[..., :1], dtype=shifted.dtype), shifted],
            dim=-1,
        )
        drop_mask = shifted

        # -inf uygula
        trimmed_sorted = sorted_vals.masked_fill(drop_mask, float("-inf"))

        # Eski sıraya döndür
        new_logits = torch.full_like(logits, float("-inf"))
        new_logits.scatter_(0, sorted_idx, trimmed_sorted)

        return new_logits

    def generate(
        self,
        x: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: int = 64,
        top_p: float = 1.0,
    ):
        """
        Tek bir başlangıç sekansı ver (tek örnek), ardına token üret.

        Parametreler:
        - x: [T] boyutunda 1 adet örnek (tek satır) başlangıç token id dizisi
        - max_new_tokens: en fazla kaç ek token üretilecek
        - temperature: >1 daha rastgele, <1 daha deterministik
        - top_k: sadece en iyi k token arasından seç (0 veya None -> kapalı)
        - top_p: nucleus sampling (1.0 -> kapalı)

        Dönüş:
        - üretilmiş token id'lerinin listesi (başlangıç dahil)
        """

        # giriş tensör olabilir -> python listesine çevir
        if isinstance(x, torch.Tensor):
            start_ids = x.detach().cpu().tolist()
        else:
            start_ids = list(x)

        generated_ids = list(start_ids)

        ctx_len = int(self.context_length)

        for _ in range(max_new_tokens):
            # --- context penceresi kesme ---
            # model sadece son context_length tokenı görebilsin
            window_ids = generated_ids[-ctx_len:]

            cur_tokens = torch.tensor(
                window_ids,
                dtype=torch.long,
                device=self.device,
            ).unsqueeze(0)  # [1, T_ctx]

            # forward -> [1, T_ctx, V]
            step_logits = self.forward(cur_tokens)[0, -1, :]  # [V]

            # Top-K filtreleme
            if top_k and 0 < top_k < step_logits.numel():
                best_vals, best_idx = torch.topk(step_logits, k=top_k)
                k_masked = torch.full_like(step_logits, float("-inf"))
                k_masked.scatter_(0, best_idx, best_vals)
                step_logits = k_masked

            # Top-P (nucleus) filtreleme
            if 0.0 < top_p < 1.0:
                step_logits = self._top_p_filtering(step_logits, top_p)

            # Temperature
            if temperature and temperature != 1.0:
                step_logits = step_logits / temperature

            step_probs = torch.softmax(step_logits, dim=-1)

            next_token_id = torch.multinomial(step_probs, num_samples=1).item()
            generated_ids.append(next_token_id)

            # erken durma: <eos> id'si 59 varsayımı
            if next_token_id == 59:
                break

        return generated_ids

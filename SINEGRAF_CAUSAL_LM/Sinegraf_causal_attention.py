import torch
import torch.nn as nn
from typing import Tuple


class SinegrafCausalAttention(nn.Module):
    """
    Tek başlıklı kausal (autoregressive) self-attention katmanı.

    Girdi  : [B, T, E]  (batch, zaman/sequence uzunluğu, embedding boyutu)
    Çıktı  : [B, T, D]  (batch, zaman, proje edilen boyut)

    Not:
    - Geleceği görmesini engellemek için causal (üst üçgen) maske uygular.
    - Bu blok Sinegraf AI'nin dil modeli omurgasında
      tokenlar arasında tek yönlü bilgi akışını kuran temel yapı taşıdır. :contentReference[oaicite:1]{index=1}
    """

    def __init__(
        self,
        embedding_dim: int,
        output_dim: int,
        context_length: int,
        dropout_rate: float = 0.0,
        device: str = "cpu",
    ):
        super().__init__()

        # Sorgu / Anahtar / Değer projeksiyonları (Q, K, V)
        # bias=False: klasik Transformer tarzı
        self.q_proj = nn.Linear(
            in_features=embedding_dim,
            out_features=output_dim,
            bias=False,
            device=device,
        )
        self.k_proj = nn.Linear(
            in_features=embedding_dim,
            out_features=output_dim,
            bias=False,
            device=device,
        )
        self.v_proj = nn.Linear(
            in_features=embedding_dim,
            out_features=output_dim,
            bias=False,
            device=device,
        )

        # dropout attention ağırlıklarına uygulanır
        self.attn_dropout = nn.Dropout(dropout_rate)

        # causal maske: üst üçgen True, alt üçgen False
        # (yani geleceği kapatıyoruz)
        mask_matrix = torch.ones(
            context_length,
            context_length,
            device=device,
            dtype=torch.bool,
        ).triu(diagonal=1)
        # register_buffer => bu tensör modelin state_dict'ine kaydolur ama gradient almaz
        self.register_buffer("causal_mask", mask_matrix, persistent=True)

        # ölçekleme faktörü (1/sqrt(d_k))
        # not: rsqrt kullanarak biraz farklı yazdık ama aynı matematik
        self.scale = torch.rsqrt(torch.tensor(float(output_dim), device=device))

    def _project_qkv(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Q, K, V projeksiyonlarını ayrı fonksiyona aldık.
        Bu sadece yapıyı biraz farklı göstermek için;
        davranış aynı kalıyor.
        """
        q = self.q_proj(x)  # [B, T, D]
        k = self.k_proj(x)  # [B, T, D]
        v = self.v_proj(x)  # [B, T, D]
        return q, k, v

    def _apply_causal_mask(self, scores: torch.Tensor, T: int) -> torch.Tensor:
        """
        scores: [B, T, T] benzeri attention skor matrisi.
        causal_mask[:T, :T] = üst üçgen True olan yerler future tokens.
        oralara -inf basıyoruz ki softmax sonrası ağırlık 0 olsun.
        """
        current_mask = self.causal_mask[:T, :T]  # [T, T] bool
        return scores.masked_fill(current_mask, float("-inf"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, E]
        return: [B, T, D]
        """
        batch_size, seq_len, _ = x.shape

        # 1) Q,K,V üret
        q, k, v = self._project_qkv(x)  # her biri [B, T, D]

        # 2) Skorları hesapla: q @ k^T
        #    -> [B, T, D] x [B, D, T] = [B, T, T]
        attn_scores = torch.matmul(q, k.transpose(-2, -1))

        # 3) ölçekle (1/sqrt(d_k))
        attn_scores = attn_scores * self.scale

        # 4) causal mask uygula (geleceğe bakma)
        attn_scores = self._apply_causal_mask(attn_scores, seq_len)

        # 5) softmax + dropout
        attn_weights = torch.softmax(attn_scores, dim=-1)  # [B, T, T]
        attn_weights = self.attn_dropout(attn_weights)

        # 6) ağırlıklı toplam: attention * V
        #    [B, T, T] x [B, T, D] -> [B, T, D]
        out = torch.matmul(attn_weights, v)

        return out

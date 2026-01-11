import torch
import torch.nn as nn
from typing import Tuple


class SinegrafSelfAttention(nn.Module):
    """
    Tek başlıklı (multi-head olmayan) self-attention bloğu.

    Bu modül maskesizdir, yani tüm zaman adımları birbirini görebilir.
    Kısaca:
      1) Q, K, V projeksiyonu
      2) skor = Q @ K^T
      3) softmax ile ağırlık
      4) ağırlıklar * V

    Girdi  : [B, T, E]
    Çıktı  : [B, T, output_dim]
    """

    def __init__(self, embedding_dim, output_dim):
        super().__init__()

        # Boyutları kayıt altında tutmak bazen işimize yarıyor
        self.embedding_dim = embedding_dim

        # Sorgu / Anahtar / Değer doğrusal dönüşümleri
        # (bias=False: Transformer literatüründe yaygın tercih)
        self._q_linear = nn.Linear(
            in_features=embedding_dim,
            out_features=output_dim,
            bias=False,
        )
        self._k_linear = nn.Linear(
            in_features=embedding_dim,
            out_features=output_dim,
            bias=False,
        )
        self._v_linear = nn.Linear(
            in_features=embedding_dim,
            out_features=output_dim,
            bias=False,
        )

        # Ölçekleme faktörü (1/sqrt(d_k))
        # Burada output_dim==d_k olarak kabul ediyoruz.
        self.register_buffer(
            "scale_factor",
            torch.tensor(float(output_dim)) ** -0.5,
            persistent=False,
        )

    def _project_qkv(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Q, K, V üretimini ayrı fonksiyona çıkardık.
        Sadece okunabilirliği artırıyoruz.
        """
        q = self._q_linear(x)  # [B, T, D]
        k = self._k_linear(x)  # [B, T, D]
        v = self._v_linear(x)  # [B, T, D]
        return q, k, v

    def _attention_weights(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """
        q: [B, T, D]
        k: [B, T, D]

        Çıktı: [B, T, T] -> her token diğer tüm tokenlara ne kadar dikkat edecek
        """
        # q @ k^T (batch'te matmul)
        # k.transpose(-2, -1): [B, D, T]
        raw_scores = torch.matmul(q, k.transpose(-2, -1))  # [B, T, T]

        # scale uygula (1/sqrt(d_k))
        scaled_scores = raw_scores * self.scale_factor

        # softmax son boyutta (her query token için dağılım)
        attn_w = torch.softmax(scaled_scores, dim=-1)  # [B, T, T]
        return attn_w

    def forward(self, x):
        """
        x: [B, T, E]
        return: [B, T, output_dim]
        """

        # 1) Q,K,V üret
        q, k, v = self._project_qkv(x)  # her biri [B, T, D]

        # 2) Ağırlık matrisini hesapla
        weights = self._attention_weights(q, k)  # [B, T, T]

        # 3) Ağırlıkları V ile uygula -> bağlamsallaştırılmış temsil
        # [B, T, T] @ [B, T, D] = [B, T, D]
        context = torch.matmul(weights, v)

        return context

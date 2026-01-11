import torch
import torch.nn as nn

from Sinegraf_layer_norm import SinegrafLayerNorm
from Sinegraf_mlp import SinegrafMLP
from Sinegraf_multi_head_attention import SinegrafMultiHeadAttention


class SinegrafDecoderBlock(nn.Module):
    """
    Transformer decoder bloğu tarzı bir katman.
    Pre-LN stilinde çalışır:
        1) Norm
        2) Self-Attention
        3) Residual ekle
        4) Norm
        5) MLP (feed-forward)
        6) Residual ekle

    Bu blok Sinegraf AI modelinde sırayla istiflenerek
    anlatının bağlamsal tutarlılığını güçlendiriyor
    (karakter ilişkileri, sahne akışı, tempo vs.). :contentReference[oaicite:2]{index=2}
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        context_length: int,
        device: str,
    ):
        super().__init__()

        # Çok başlıklı self-attention modülü
        # Çıkış boyutu embedding_dim'e geri projekte ediliyor
        self._self_attn = SinegrafMultiHeadAttention(
            embedding_dim=embedding_dim,
            output_dim=embedding_dim,
            context_length=context_length,
            num_heads=num_heads,
            dropout_rate=0.0,
            device=device,
        )

        # Pre-LN yaklaşımı: her alt bloğun başında normalize et
        self._norm_before_attn = SinegrafLayerNorm(
            normalized_shape=embedding_dim,
            device=device,
        )

        # Feed-forward (MLP) bloğu
        self._ffn = SinegrafMLP(
            in_dim=embedding_dim,
            out_dim=embedding_dim,
            device=device,
            dropout=0.0,
        )

        self._norm_before_ffn = SinegrafLayerNorm(
            normalized_shape=embedding_dim,
            device=device,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, E]
        dönüş: [B, T, E]  (aynı boyut, residual koruyor)
        """

        # ---- Self-Attention alt bloğu ----
        # Pre-norm
        normed_attn_inp = self._norm_before_attn(x)
        # Attention uygula
        attn_out = self._self_attn(normed_attn_inp)
        # Residual ekle
        x = x + attn_out

        # ---- Feed-Forward alt bloğu ----
        normed_ffn_inp = self._norm_before_ffn(x)
        ffn_out = self._ffn(normed_ffn_inp)
        x = x + ffn_out  # residual

        return x

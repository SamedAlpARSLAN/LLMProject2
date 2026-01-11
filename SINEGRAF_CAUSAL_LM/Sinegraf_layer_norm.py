import torch
import torch.nn as nn
from typing import Optional


class SinegrafLayerNorm(nn.Module):
    """
    Katman normalizasyonu (Layer Normalization) implementasyonu.

    Temel fikir:
    - Her token vektörünü (son boyut) kendi içinde normalize ediyoruz.
    - mean ve var son boyutta (feature boyutu) alınır.
    - Sonra learnable scale (weight, gamma) ve shift (bias, beta) eklenir.

    Bu sınıf, SinegrafDecoderBlock içinde "pre-LN" mimaride kullanılıyor.
    Yani attention'dan ve MLP'den önce girişleri stabilize eder.
    """

    def __init__(
        self,
        embedding_dim: Optional[int] = None,
        eps: float = 1e-5,
        device: str = "cpu",
        # aşağıdakiler bizim önceki DecoderBlock rewrite'ını kırmamak için:
        normalized_shape: Optional[int] = None,
    ):
        """
        Normal kullanım (orijinal kod):
            SinegrafLayerNorm(embedding_dim=..., eps=1e-5, device="cpu")

        Benim önceki DecoderBlock revizyonundaki kullanım:
            SinegrafLayerNorm(normalized_shape=embedding_dim, device=device)

        İkisini de destekliyoruz. Hangisi verilmişse onu al.
        """
        super().__init__()

        # hangi boyutu normalize edeceğiz?
        dim = None
        if embedding_dim is not None:
            dim = embedding_dim
        elif normalized_shape is not None:
            dim = normalized_shape
        else:
            raise ValueError(
                "SinegrafLayerNorm: 'embedding_dim' ya da 'normalized_shape' parametresinden "
                "en az birini vermen gerekiyor."
            )

        self.eps = eps

        # learnable scale (gamma) ve shift (beta)
        self.weight = nn.Parameter(
            torch.ones(dim, device=device)
        )
        self.bias = nn.Parameter(
            torch.zeros(dim, device=device)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, E] gibi bir tensör (son boyut özellik boyutu)
        dönüş: aynı boyut
        """
        # Ortalama ve varyans: son eksen (feature/channel ekseni)
        # keepdim=True => broadcasting için boyut korunur
        feat_mean = x.mean(dim=-1, keepdim=True)
        feat_var = x.var(dim=-1, keepdim=True, unbiased=False)

        # Normalize et
        # (x - mean) / sqrt(var + eps)
        normalized = (x - feat_mean) / torch.sqrt(feat_var + self.eps)

        # Öğrenilebilir ölçek ve kaydırma uygula
        # weight ve bias son boyutla broadcast edilir
        out = normalized * self.weight + self.bias
        return out

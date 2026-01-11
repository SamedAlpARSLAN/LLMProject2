import torch
import torch.nn as nn
from typing import Optional, Tuple


class GELU(nn.Module):
    """
    Yaklaşık GELU aktivasyonu.
    (OpenAI GPT serisi ve pek çok transformer bu yaklaşımı kullanıyor.)
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Orijinal formül korunuyor, sadece açıklama ekledik.
        # 0.5 * x * (1 + tanh( sqrt(2/pi) * (x + 0.044715 x^3 ) ))
        return 0.5 * x * (
            1.0 + torch.tanh(
                (2.0 / torch.pi) ** 0.5 * (x + 0.044715 * x.pow(3))
            )
        )


class SinegrafMLP(nn.Module):
    """
    Gated-GELU tarzı feed-forward blok.

    Akış:
        gate = GELU(W_gate * x)
        up   = W_up * x
        fuse = gate * up           # öğe bazlı çarpım (elementwise)
        out  = W_down( Dropout(fuse) )

    Bu yapı klasik "proj -> aktivasyon -> proj -> geri projeksiyon"
    (Transformer FFN) hattına çok benzer, ama 'gate * up' çarpımıyla
    gating davranışı eklenmiş durumda.

    Bu blok decoder katmanında attention sonrasında uygulanıyor.
    """

    def __init__(
        self,
        embedding_dim: Optional[int] = None,
        hidden_dim: Optional[int] = None,
        device: str = "cpu",
        dropout: float = 0.0,
        # aşağıdakiler benim önceki DecoderBlock rewrite'ını kırmamak için:
        in_dim: Optional[int] = None,
        out_dim: Optional[int] = None,
    ):
        """
        İki farklı çağrıyı destekliyoruz:

        Orijinal koddan gelen stil:
            SinegrafMLP(embedding_dim, hidden_dim, device=device, dropout=0.0)

        Benim DecoderBlock revizyonunda verdiğim stil:
            SinegrafMLP(in_dim=embedding_dim, out_dim=embedding_dim, device=device, dropout=0.0)

        Bu yüzden burada şu mantığı kuruyoruz:
            effective_in_dim  := embedding_dim veya in_dim
            effective_hidden  := hidden_dim veya out_dim

        Not:
        - Bazı durumlarda (ör. senin orijinal decoder block'unda) hidden_dim == embedding_dim
          yani genişletme yok. Bu hâlâ geçerli.
        """

        super().__init__()

        # Gelen parametreleri uyumlandır
        effective_in_dim = embedding_dim if embedding_dim is not None else in_dim
        effective_hidden = hidden_dim if hidden_dim is not None else out_dim

        if effective_in_dim is None or effective_hidden is None:
            raise ValueError(
                "SinegrafMLP: 'embedding_dim'+'hidden_dim' veya "
                "'in_dim'+'out_dim' ikililerinden birini vermen gerekiyor."
            )

        # Lineer katmanlarımız:
        # x -> (gate_proj, up_proj) -> fuse -> down_proj -> aynı boyuta dön
        self._gate_linear = nn.Linear(
            in_features=effective_in_dim,
            out_features=effective_hidden,
            device=device,
        )
        self._up_linear = nn.Linear(
            in_features=effective_in_dim,
            out_features=effective_hidden,
            device=device,
        )
        self._down_linear = nn.Linear(
            in_features=effective_hidden,
            out_features=effective_in_dim,
            device=device,
        )

        # Aktivasyonumuz (GELU) ve dropout
        self._activation = GELU().to(device)
        self._drop = nn.Dropout(dropout)

    def _branch_projections(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Girişten iki ayrı projeksiyon üretir:
        - gate_branch: aktivasyona girecek dal
        - main_branch: direkt lineer dal
        """
        gate_branch = self._gate_linear(x)
        main_branch = self._up_linear(x)
        return gate_branch, main_branch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, E]
        return: [B, T, E] (yine giriş boyutuna döner)
        """

        # 1) Ayrı dallara projeksiyon
        raw_gate, raw_up = self._branch_projections(x)

        # 2) Kapı (gate) tarafını aktivasyondan geçir
        gated = self._activation(raw_gate)

        # 3) Öğesel çarpım ile birleştir (gate mekanizması)
        fused = gated * raw_up

        # 4) Dropout + geri projeksiyon
        dropped = self._drop(fused)
        out = self._down_linear(dropped)

        return out

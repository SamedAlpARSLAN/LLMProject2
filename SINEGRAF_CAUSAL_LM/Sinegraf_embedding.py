import torch
import torch.nn as nn
from typing import Tuple


def _build_rotary_frequencies(
    dim_half: int,
    base: float,
    device: str,
) -> torch.Tensor:
    """
    dim_half: embedding_dim/2
    base: rotary base (genelde 10000)
    return: [dim_half] boyutlu frekans dizisi

    Bu frekanslar konum index'i ile çarpılıp sin/cos açılarını üretmek için kullanılır.
    """
    idx = torch.arange(
        0,
        dim_half,
        device=device,
        dtype=torch.float32,
    )  # [dim_half]

    # klasik RoPE formülü:
    # freq[i] = base^(-i/dim_half)
    freqs = base ** (-idx / dim_half)
    return freqs  # [dim_half]


def _positional_angles(
    seq_len: int,
    freqs: torch.Tensor,
) -> torch.Tensor:
    """
    seq_len: T
    freqs : [dim_half]
    return: [T, dim_half] açı matrisi

    pos[t, :] = t * freqs[:]
    """
    # [T, 1]
    pos_idx = torch.arange(
        0,
        seq_len,
        dtype=torch.float32,
        device=freqs.device,
    ).unsqueeze(1)

    # broadcast -> [T, dim_half]
    angles = pos_idx * freqs.unsqueeze(0)
    return angles


def _rotate_even_odd(
    x_even: torch.Tensor,
    x_odd: torch.Tensor,
    sin_tbl: torch.Tensor,
    cos_tbl: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    RoPE dönüşümü:
    [x_even_rot, x_odd_rot] = [x_even * cos - x_odd * sin,
                               x_even * sin + x_odd * cos]

    x_even, x_odd: [B, T, dim_half]
    sin_tbl,cos_tbl: [T, dim_half]
    broadcast ile T ve dim_half eşleşiyor, B kendisi broadcast edilir.
    """
    # sin_tbl,cos_tbl: [T, dim_half] -> [1,T,dim_half] ile broadcast etmek kolay
    sin_exp = sin_tbl.unsqueeze(0)  # [1, T, dim_half]
    cos_exp = cos_tbl.unsqueeze(0)  # [1, T, dim_half]

    even_rot = x_even * cos_exp - x_odd * sin_exp
    odd_rot = x_even * sin_exp + x_odd * cos_exp
    return even_rot, odd_rot


def get_rotary_position_encoding(
    x: torch.Tensor,
    base: float = 10000.0,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Rotary Position Embedding (RoPE) uygular.

    Beklenen:
    - x boyutu [B, T, E]
    - E çift olmalı (RoPE yarıyı sin/cos ile döndürür)

    Dönen:
    - Aynı shape [B, T, E], ama değerler konumsal olarak döndürülmüş.

    Adımlar:
    1. embedding'i ikiye böl (even/odd parçalar).
    2. T ve dim_half için sin/cos tabloları üret.
    3. rotate-even-odd uygula.
    """
    batch_size, seq_len, emb_dim = x.shape
    if emb_dim % 2 != 0:
        raise AssertionError("RoPE için embedding boyutu çift olmalı.")

    dim_half = emb_dim // 2

    # 1) frekansları kur
    freqs = _build_rotary_frequencies(
        dim_half=dim_half,
        base=base,
        device=device,
    )  # [dim_half]

    # 2) açılar = pos * freq
    angles = _positional_angles(
        seq_len=seq_len,
        freqs=freqs,
    )  # [T, dim_half]

    # 3) sin/cos tabloları
    # sin, cos: [T, dim_half]
    sin_tbl = torch.sin(angles)
    cos_tbl = torch.cos(angles)

    # 4) x'i iki yarıya böl
    # x_even: [B,T,dim_half], x_odd: [B,T,dim_half]
    x_even = x[:, :, :dim_half]
    x_odd = x[:, :, dim_half:]

    # 5) rotary dönüşümü uygula
    rot_even, rot_odd = _rotate_even_odd(
        x_even=x_even,
        x_odd=x_odd,
        sin_tbl=sin_tbl,
        cos_tbl=cos_tbl,
    )

    # 6) geri birleştir
    out = torch.empty_like(x)
    out[:, :, :dim_half] = rot_even
    out[:, :, dim_half:] = rot_odd
    return out


class SinegrafEmbedding(nn.Module):
    """
    Token embedding + rotary positional encoding bloğu.

    Bu katman iki işi yapar:
    1. Her token id'yi sabit boyutlu bir vektöre çevirir (nn.Embedding).
    2. Bu vektörlere konumsal farkındalık ekler (RoPE).

    Girdi:  [B, T] (long tensor, token id'ler)
    Çıktı:  [B, T, E] (float tensor)
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        context_length: int,
        device: str,
    ):
        super().__init__()

        # gömme tabakası
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            device=device,
        )

        # ileride işimize yarayabilir diye saklıyoruz
        self.context_length = context_length
        self.device = device

    def _embed_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Sadece gömme işlemini yapar.
        token_ids: [B, T] (long)
        return:   [B, T, E] (float)
        """
        return self.embedding(token_ids)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T] long
        dönüş: [B, T, E] float
        """
        # 1) Tokenleri göm
        raw_vecs = self._embed_tokens(x)  # [B, T, E]

        # 2) Rotary konumsal kodlama uygula
        positioned = get_rotary_position_encoding(
            raw_vecs,
            device=self.device,
        )  # [B, T, E]

        return positioned

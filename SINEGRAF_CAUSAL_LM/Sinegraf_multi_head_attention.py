import torch
import torch.nn as nn
from typing import Tuple


class SinegrafMultiHeadAttention(nn.Module):
    """
    Çok başlıklı (multi-head) kausal self-attention sarmalayıcı blok.

    Girdi  : [B, T, E]
    Çıktı  : [B, T, output_dim]

    Burada aslında PyTorch'un yerleşik nn.MultiheadAttention katmanını kullanıyoruz.
    - batch_first=True olduğu için giriş/çıkış [B, T, E] şeklinde.
    - causal mask uygulayarak gelecekteki konumlara bakmayı yasaklıyoruz
      (dil modeli tahmini sırasında ileriye bakmamalı).
    """

    def __init__(
        self,
        embedding_dim: int,
        output_dim: int,
        context_length: int,
        num_heads: int,
        dropout_rate: float = 0.0,
        device: str = "cpu",
    ):
        super().__init__()

        # Asıl çok başlıklı dikkat (multi-head attention) katmanı.
        # Buradaki çıkış boyutu embed_dim ile aynı olur.
        self._attn_core = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout_rate,
            batch_first=True,
            device=device,
        )

        # Projeksiyon katmanı:
        # MHA çıktısını (embedding_dim) -> (output_dim) boyutuna eşitliyoruz.
        self._post_proj = nn.Linear(
            in_features=embedding_dim,
            out_features=output_dim,
            device=device,
        )

        # Kausal (üst üçgen) maske:
        # True olan hücreler erişilmez olacak şekilde işaretlenir.
        # Örn. pozisyon i, pozisyon j'ye (j>i) bakamasın.
        raw_mask = torch.ones(
            context_length,
            context_length,
            device=device,
            dtype=torch.bool,
        ).triu(diagonal=1)

        # register_buffer: bu tensör modelin parçası olarak saklanır ama gradient almaz.
        # persistent=True => state_dict içine dahil edilsin.
        self.register_buffer(
            "causal_block_mask",
            raw_mask,
            persistent=True,
        )

    def _slice_mask_for_seq(self, seq_len: int) -> torch.Tensor:
        """
        İstenen sequence uzunluğu için [T,T] boyutunda kausal maskeyi döndür.
        nn.MultiheadAttention attn_mask parametresi bu maskeyi kullanacak.
        """
        return self.causal_block_mask[:seq_len, :seq_len]

    def _run_mha(
        self,
        x_in: torch.Tensor,
        mask_for_step: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        MHA çağrısını ayrı fonksiyonda topladık.
        Bu sadece yapıyı daha okunur yapmak için;
        davranışı değiştirmiyoruz.
        """
        # PyTorch MHA arayüzü: (query, key, value, attn_mask=...)
        # Burada self-attention yaptığımız için hepsi x_in.
        attn_out, attn_weights = self._attn_core(
            x_in,          # query  [B, T, E]
            x_in,          # key    [B, T, E]
            x_in,          # value  [B, T, E]
            attn_mask=mask_for_step,  # [T, T] bool (True = yasak)
        )
        return attn_out, attn_weights  # attn_out: [B,T,E]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, E]
        return: [B, T, output_dim]
        """
        batch_sz, seq_len, _ = x.shape

        # 1) Bu batch'teki sequence uzunluğuna uygun maske hazırla
        step_mask = self._slice_mask_for_seq(seq_len)  # [T, T] bool

        # 2) Çok başlıklı attention çalıştır
        mha_out, _weights_debug = self._run_mha(x, step_mask)
        # mha_out boyutu: [B, T, embedding_dim]

        # 3) Son projeksiyon (gerekirse model boyutunu eşitlemek için)
        projected = self._post_proj(mha_out)  # [B, T, output_dim]

        return projected

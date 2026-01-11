# Sinegraf_multi_head_attention_old.py


import torch
import torch.nn as nn

# Paket yapısı projede değişebildiği için iki stil import deniyoruz.
try:
    from .Sinegraf_causal_attention import SinegrafCausalAttention
except Exception:
    from Sinegraf_causal_attention import SinegrafCausalAttention


class SinegrafMultiHeadAttention(nn.Module):
    def __init__(
        self,
        embedding_dim,
        output_dim,
        context_length,
        num_heads,
        dropout_rate=0,
    ):
        """
        embedding_dim  : giriş temsil boyutu
        output_dim     : her head'in ürettiği boyut (projeksiyonlarda kullanılıyor)
        context_length : kausal mask uzunluğu
        num_heads      : kaç adet head (SinegrafCausalAttention) istiflenecek
        dropout_rate   : her head için attention içi dropout
        """
        super().__init__()

        # Head listesini modüler kuruyoruz
        self._head_modules = self._init_heads(
            n_heads=num_heads,
            emb_dim=embedding_dim,
            out_dim=output_dim,
            ctx_len=context_length,
            drop=dropout_rate,
        )

        # Tüm head'lerin birleştirilmiş çıktısını tekrar projeksiyondan geçirmek için
        # lineer katman. Orijinal kodda in_features=embedding_dim, out_features=output_dim
        # olarak bırakılmıştı; bunu değiştirmiyoruz.
        self._final_linear = nn.Linear(
            in_features=embedding_dim,
            out_features=output_dim,
        )

    @staticmethod
    def _init_heads(n_heads, emb_dim, out_dim, ctx_len, drop):
        """
        Çoklu head yapısını kurup ModuleList olarak döndürür.
        Sadece okunaklılık için ayrıldı.
        """
        heads = []
        for _ in range(n_heads):
            heads.append(
                SinegrafCausalAttention(
                    embedding_dim=emb_dim,
                    output_dim=out_dim,
                    context_length=ctx_len,
                    dropout_rate=drop,
                )
            )
        return nn.ModuleList(heads)

    def _run_each_head(self, x: torch.Tensor):
        """
        Tüm head'leri sırayla koşturup sonuçları bir liste olarak döndürür.
        Her head SinegrafCausalAttention.forward(x) çağırır.
        """
        outputs = []
        for attn_head in self._head_modules:
            single_out = attn_head(x)  # [B, T, D_head?]
            outputs.append(single_out)
        return outputs

    def _concat_heads(self, heads_out: list[torch.Tensor]) -> torch.Tensor:
        """
        Head çıktılarının birleştirilmesi.
        Orijinal implementasyonda dim=1 (sequence boyutu) üzerinden concat yapılıyordu.
        Bu davranışı aynen koruyoruz, değiştirmiyoruz.
        """
        if len(heads_out) == 1:
            return heads_out[0]
        merged = torch.cat(heads_out, dim=1)
        return merged

    def forward(self, x):
        """
        x: [B, T, E] benzeri bir tensör olarak beklenir (çağıran kod öyle sağlıyor).
        dönüş: Linear projeksiyondan geçmiş tensör.
        """
        # 1) Bütün head'leri çalıştır
        per_head_results = self._run_each_head(x)

        # 2) Head sonuçlarını birleştir
        merged_heads = self._concat_heads(per_head_results)

        # 3) Son lineer projeksiyon
        projected_out = self._final_linear(merged_heads)

        return projected_out

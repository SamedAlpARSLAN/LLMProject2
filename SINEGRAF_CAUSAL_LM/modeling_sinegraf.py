# modeling_sinegraf.py
# HuggingFace uyumlu Sinegraf causal LM sarmalayıcısı.
# - PreTrainedModel tabanlıdır (generate() ile çalışır).
# - Eğitimde kullanılan çekirdek isimlendirmeleri korunur: embedding, layers, lm_head.
# - KV-cache yok; generate() yavaş ama uyumlu çalışır.

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.modeling_utils import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions as CausalLMOutputWithCrossEntropy
from configuration_sinegraf import SinegrafConfig


# -----------------------------
# RoPE (Rotary Position Embedding)
# -----------------------------
def get_rotary_position_encoding(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """
    x: [B, T, E]  (float)
    return: [B, T, E] (aynı shape, konumsal olarak döndürülmüş)
    """
    bsz, seq_len, emb_dim = x.shape
    device = x.device

    if emb_dim % 2 != 0:
        raise AssertionError("RoPE için embedding boyutu çift olmalı.")

    dim_half = emb_dim // 2

    idx = torch.arange(0, dim_half, device=device, dtype=torch.float32)  # [dim_half]
    freqs = base ** (-idx / dim_half)  # [dim_half]

    pos_idx = torch.arange(0, seq_len, device=device, dtype=torch.float32).unsqueeze(1)  # [T,1]
    angles = pos_idx * freqs.unsqueeze(0)  # [T,dim_half]

    sin_tbl = torch.sin(angles)  # [T,dim_half]
    cos_tbl = torch.cos(angles)  # [T,dim_half]

    x_even = x[:, :, :dim_half]     # [B,T,dim_half]
    x_odd  = x[:, :, dim_half:]     # [B,T,dim_half]

    sin_exp = sin_tbl.unsqueeze(0)  # [1,T,dim_half]
    cos_exp = cos_tbl.unsqueeze(0)  # [1,T,dim_half]

    even_rot = x_even * cos_exp - x_odd * sin_exp
    odd_rot  = x_even * sin_exp + x_odd * cos_exp

    out = torch.empty_like(x)
    out[:, :, :dim_half]  = even_rot
    out[:, :, dim_half:]  = odd_rot
    return out


# -----------------------------
# Katman Normalizasyonu
# -----------------------------
class SinegrafLayerNorm(nn.Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias  = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, E]
        mean = x.mean(dim=-1, keepdim=True)
        var  = x.var(dim=-1, keepdim=True, unbiased=False)
        normed = (x - mean) / torch.sqrt(var + self.eps)
        return normed * self.weight + self.bias


# -----------------------------
# MLP Bloğu (Gated GELU)
# -----------------------------
class GELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (1.0 + torch.tanh((2.0 / torch.pi) ** 0.5 * (x + 0.044715 * x.pow(3))))


class SinegrafMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self._gate_linear = nn.Linear(in_dim, out_dim)
        self._up_linear   = nn.Linear(in_dim, out_dim)
        self._down_linear = nn.Linear(out_dim, in_dim)
        self._activation  = GELU()
        self._drop        = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,E]
        gate_raw = self._gate_linear(x)  # [B,T,H]
        up_raw   = self._up_linear(x)    # [B,T,H]
        gated    = self._activation(gate_raw) * up_raw
        fused    = self._drop(gated)
        out      = self._down_linear(fused)  # [B,T,E]
        return out


# -----------------------------
# Multi-Head Self-Attention (causal)
# -----------------------------
class SinegrafMultiHeadAttention(nn.Module):
    """
    Çok başlıklı kausal self-attention.
    nn.MultiheadAttention kullanıyoruz (batch_first=True).
    causal mask: geleceği görmeyi yasaklıyor.
    """

    def __init__(
        self,
        embedding_dim: int,
        output_dim: int,
        context_length: int,
        num_heads: int,
        dropout_rate: float = 0.0,
    ):
        super().__init__()

        self._attn_core = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout_rate,
            batch_first=True,
        )

        self._post_proj = nn.Linear(
            in_features=embedding_dim,
            out_features=output_dim,
        )

        raw_mask = torch.ones(context_length, context_length, dtype=torch.bool).triu(diagonal=1)
        self.register_buffer("causal_block_mask", raw_mask, persistent=True)

    def _slice_mask_for_seq(self, seq_len: int) -> torch.Tensor:
        return self.causal_block_mask[:seq_len, :seq_len]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,E]
        _, T, _ = x.shape
        attn_mask = self._slice_mask_for_seq(T)  # [T,T] bool
        attn_out, _ = self._attn_core(x, x, x, attn_mask=attn_mask)
        proj = self._post_proj(attn_out)  # [B,T,E]
        return proj


# -----------------------------
# Decoder Bloğu (Pre-LN Transformer Block)
# -----------------------------
class SinegrafDecoderBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        context_length: int,
    ):
        super().__init__()

        self._self_attn = SinegrafMultiHeadAttention(
            embedding_dim=embedding_dim,
            output_dim=embedding_dim,
            context_length=context_length,
            num_heads=num_heads,
            dropout_rate=0.0,
        )

        self._norm_before_attn = SinegrafLayerNorm(normalized_shape=embedding_dim)
        self._ffn = SinegrafMLP(in_dim=embedding_dim, out_dim=embedding_dim, dropout=0.0)
        self._norm_before_ffn = SinegrafLayerNorm(normalized_shape=embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-LN self-attention
        attn_in  = self._norm_before_attn(x)
        attn_out = self._self_attn(attn_in)
        x = x + attn_out

        # Pre-LN MLP
        ffn_in  = self._norm_before_ffn(x)
        ffn_out = self._ffn(ffn_in)
        x = x + ffn_out

        return x


# -----------------------------
# Embedding Bloğu (token + RoPE)
# -----------------------------
class SinegrafEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, context_length: int):
        super().__init__()
        self.token_embed    = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim)
        self.context_length = context_length

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: [B,T] long
        raw_vecs   = self.token_embed(token_ids)            # [B,T,E]
        positioned = get_rotary_position_encoding(raw_vecs) # [B,T,E]
        return positioned


# -----------------------------
# Ana Model: HF PreTrainedModel
# -----------------------------
class SinegrafForCausalLM(PreTrainedModel):
    """
    HuggingFace tarzı causal dil modeli wrapper'ı.
    Bu sınıfın state_dict'i train_Sinegraf.py çıktısıyla uyumlu olacak şekilde
    isimlendirilmiştir:
      - self.embedding...
      - self.layers...
      - self.lm_head...
    """
    config_class = SinegrafConfig

    def __init__(self, config: SinegrafConfig):
        super().__init__(config)

        self.embedding = SinegrafEmbedding(
            vocab_size=config.vocab_size,
            embedding_dim=config.embedding_dim,
            context_length=config.context_length,
        )

        self.layers = nn.Sequential(
            *[
                SinegrafDecoderBlock(
                    embedding_dim=config.embedding_dim,
                    num_heads=config.num_heads,
                    context_length=config.context_length,
                )
                for _ in range(config.num_layers)
            ]
        )

        self.lm_head = nn.Linear(in_features=config.embedding_dim, out_features=config.vocab_size)

        # loss'ta ignore edeceğimiz pad id
        self.pad_token_id = config.pad_token_id

        # HF tarafı bazı init/tie işlemlerini burada yapar
        self.post_init()

    # -----------------
    # HF generation API
    # -----------------
    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        # KV-cache kullanmıyoruz. Sadece input_ids geri döndür.
        return {"input_ids": input_ids}

    def get_input_embeddings(self):
        # HF AutoModel giriş embedding erişimi
        return self.embedding.token_embed

    def set_input_embeddings(self, value):
        self.embedding.token_embed = value

    def get_output_embeddings(self):
        # Bazı pipeline'lar lm_head'e doğrudan erişmek ister
        return self.lm_head

    def set_output_embeddings(self, new_head):
        self.lm_head = new_head

    def tie_weights(self):
        # Ağırlıkları zorla birleştirmiyoruz (bağımsız tutuluyor).
        return

    # -----------------
    # Forward
    # -----------------
    def forward(
        self,
        input_ids: torch.LongTensor,
        labels: torch.LongTensor | None = None,
        **unused_kwargs,
    ) -> CausalLMOutputWithCrossEntropy:
        """
        input_ids: [B,T] long
        labels   : [B,T] long veya None
        dönüş    : CausalLMOutputWithCrossEntropy(
                      loss=..., logits=[B,T,V], hidden_states=None, attentions=None
                   )
        """
        hidden = self.embedding(input_ids)  # [B,T,E]
        hidden = self.layers(hidden)        # [B,T,E]
        logits = self.lm_head(hidden)       # [B,T,V]

        loss = None
        if labels is not None:
            B, T, V = logits.shape
            ignore_index = -100
            if self.pad_token_id is not None:
                ignore_index = self.pad_token_id

            loss = F.cross_entropy(
                logits.view(B * T, V),
                labels.view(B * T),
                ignore_index=ignore_index,
            )

        return CausalLMOutputWithCrossEntropy(
            loss=loss,
            logits=logits,
            hidden_states=None,
            attentions=None,
        )

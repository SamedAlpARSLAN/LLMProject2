# configuration_sinegraf.py
from typing import Optional

from transformers import PretrainedConfig


class SinegrafConfig(PretrainedConfig):
    """
    Sinegraf konfigürasyonu.
    - HF Auto* sınıfları için gereken alan adları (hidden_size, num_attention_heads, vb.) sağlanır.
    - Çekirdek modelin beklediği özgün parametreler (vocab_size, embedding_dim, num_heads, num_layers, context_length) tutulur.
    - Eski adlar için (n_embd, n_head, n_layer, n_positions) geriye dönük uyumluluk sağlanır.
    """

    model_type = "sinegraf"

    def __init__(
        self,
        vocab_size: int = 32000,
        embedding_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 4,
        context_length: int = 128,
        pad_token_id: int = 0,
        bos_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        **kwargs,
    ):
        # --- Synonym/Fallback desteği (config.json farklı adlar kullanmış olabilir) ---
        # HF/GPT tarzı adlar:
        if "n_embd" in kwargs and (embedding_dim is None or embedding_dim == 0):
            embedding_dim = int(kwargs.pop("n_embd"))
        if "n_head" in kwargs and (num_heads is None or num_heads == 0):
            num_heads = int(kwargs.pop("n_head"))
        if "n_layer" in kwargs and (num_layers is None or num_layers == 0):
            num_layers = int(kwargs.pop("n_layer"))
        if "n_positions" in kwargs and (context_length is None or context_length == 0):
            context_length = int(kwargs.pop("n_positions"))

        # Bazı runner'lar bu alias alanları config içinde görmek isteyebilir;
        # gelen değerleri saklı tut (super().__init__ bunları objeye yazacaktır)
        if "hidden_size" in kwargs and (embedding_dim is None or embedding_dim == 0):
            embedding_dim = int(kwargs["hidden_size"])
        if "num_attention_heads" in kwargs and (num_heads is None or num_heads == 0):
            num_heads = int(kwargs["num_attention_heads"])
        if "num_hidden_layers" in kwargs and (num_layers is None or num_layers == 0):
            num_layers = int(kwargs["num_hidden_layers"])
        if "max_position_embeddings" in kwargs and (context_length is None or context_length == 0):
            context_length = int(kwargs["max_position_embeddings"])

        # parent init (HF generate() pad/bos/eos gibi id'leri buradan okur)
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )

        # ---- Çekirdek model parametreleri ----
        self.vocab_size = int(vocab_size)
        self.embedding_dim = int(embedding_dim)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.context_length = int(context_length)

        # ---- HF alias alanları (generation/cache vs. bu isimlere bakar) ----
        self.hidden_size = int(self.embedding_dim)
        self.num_attention_heads = int(self.num_heads)
        self.num_hidden_layers = int(self.num_layers)
        self.max_position_embeddings = int(self.context_length)

        # decoder-only causal LM
        self.is_encoder_decoder = False

        # weight tying kullanmıyoruz (çekirdekte farklıysa burada güncelleyebilirsin)
        self.tie_word_embeddings = False

        # Çoğu runner'ın hoşuna gidiyor: model mimarisi ismi (opsiyonel)
        # (config.json'da "architectures": ["SinegrafForCausalLM"] varsa zaten override edilir)
        if not hasattr(self, "architectures"):
            self.architectures = ["SinegrafForCausalLM"]

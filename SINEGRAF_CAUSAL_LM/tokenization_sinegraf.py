# tokenization_sinegraf.py
# HuggingFace uyumlu, "slow" Sinegraf tokenizer sarmalayıcısı.
# - Vocab: sinegraf_vocab.json (str -> id)
# - Greedy substring tokenizasyonu (kelime içi en uzun eşleşme)
# - Özel semboller (<unk>, <pad>, <eos>, <bos>) desteklenir
# - " " (tek boşluk) vocab'te varsa ayrı bir token gibi kullanılır

from __future__ import annotations
import json
import os
from typing import List, Dict, Optional

from transformers import PreTrainedTokenizer


class SinegrafTokenizerHF(PreTrainedTokenizer):
    # HF, from_pretrained sırasında hangi dosyayı arayacağını buradan bilir
    vocab_files_names = {"vocab_file": "sinegraf_vocab.json"}
    # generate() giriş adı
    model_input_names = ["input_ids"]

    def __init__(
        self,
        vocab_file: Optional[str] = None,
        unk_token: str = "<unk>",
        pad_token: str = "<pad>",
        eos_token: str = "<eos>",
        bos_token: str = "<bos>",
        **kwargs,
    ):
        # Varsayılan dosya adı (yerel klasördeyse)
        if vocab_file is None:
            vocab_file = "sinegraf_vocab.json"

        with open(vocab_file, "r", encoding="utf-8") as f:
            vocab: Dict[str, int] = json.load(f)

        self.vocab: Dict[str, int] = {str(k): int(v) for k, v in vocab.items()}  # str->id
        self.ids_to_tokens: Dict[int, str] = {int(v): str(k) for k, v in self.vocab.items()}  # id->str
        self.vocab_file = vocab_file

        super().__init__(
            unk_token=unk_token,
            pad_token=pad_token,
            eos_token=eos_token,
            bos_token=bos_token,
            **kwargs,
        )

    # ---------- Zorunlu arayüzler ----------

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def get_vocab(self) -> Dict[str, int]:
        return dict(self.vocab)

    def _tokenize(self, text: str) -> List[str]:
        """
        Greedy substring:
        - Metni kelimelere böl
        - Her kelime içinde soldan sağa en uzun vocab eşleşmesini al
        - Hiçbir şey eşleşmezse <unk>
        - Kelimeler arası " " token'ını (varsa) ekle
        """
        pieces: List[str] = []
        add_space_token = (" " in self.vocab)

        # Hızlı çıkış
        if not text:
            return pieces

        words = text.split(" ")
        for wi, word in enumerate(words):
            i = 0
            L = len(word)

            # Boş kelime (üst üste iki boşluk) olabilir
            if L == 0:
                if add_space_token and wi < len(words) - 1:
                    pieces.append(" ")
                continue

            while i < L:
                matched = False
                for j in range(L, i, -1):
                    sub = word[i:j]
                    if sub in self.vocab:
                        pieces.append(sub)
                        i = j
                        matched = True
                        break
                if not matched:
                    pieces.append(self.unk_token)
                    i += 1

            # Kelimeden sonra boşluk (son kelime hariç)
            if add_space_token and wi < len(words) - 1:
                pieces.append(" ")

        return pieces

    def _convert_token_to_id(self, token: str) -> int:
        return int(self.vocab.get(token, self.vocab.get(self.unk_token, 0)))

    def _convert_id_to_token(self, index: int) -> str:
        return self.ids_to_tokens.get(int(index), self.unk_token)

    def convert_tokens_to_string(self, tokens: List[str]) -> str:
        """
        Token dizisini metne çevir.
        - " " token'ı gerçek boşluk olarak birleştirilir.
        - Diğer tokenlar doğrudan yapıştırılır.
        """
        if not tokens:
            return ""
        out: List[str] = []
        for t in tokens:
            if t == self.unk_token:
                # İstenirse "" bırakılabilir; burada görünmez yapıyoruz
                continue
            if t == " ":
                out.append(" ")
            else:
                out.append(t)
        return "".join(out)

    def build_inputs_with_special_tokens(
        self,
        token_ids_0: List[int],
        token_ids_1: Optional[List[int]] = None,
    ) -> List[int]:
        """
        HF standart imza: tek dizi veya (opsiyonel) çift dizi.
        Causal LM için: [BOS] ids0 [EOS]  (+ varsa)  ids1 [EOS]
        """
        bos_id = self.bos_token_id
        eos_id = self.eos_token_id

        out = list(token_ids_0)
        if bos_id is not None:
            out = [bos_id] + out
        if eos_id is not None:
            out = out + [eos_id]

        if token_ids_1 is not None:
            second = list(token_ids_1)
            out = out + second
            if eos_id is not None:
                out = out + [eos_id]

        return out

    def save_vocabulary(self, save_directory: str, filename_prefix: Optional[str] = None):
        """
        save_pretrained() ile çağrıldığında vocab'i diske yazar.
        """
        os.makedirs(save_directory, exist_ok=True)
        out_name = (filename_prefix + "-" if filename_prefix else "") + "sinegraf_vocab.json"
        out_path = os.path.join(save_directory, out_name)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False)
        return (out_path,)

    # ---------- Kullanışlı ekler (opsiyonel) ----------

    def _encode_wordpiece_like(self, text: str) -> List[int]:
        """İç kullanım: tokenize -> id listesi."""
        toks = self._tokenize(text)
        return [self._convert_token_to_id(t) for t in toks]

    def _decode_ids(self, ids: List[int]) -> str:
        toks = [self._convert_id_to_token(i) for i in ids]
        return self.convert_tokens_to_string(toks)

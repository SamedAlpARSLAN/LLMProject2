import json
import torch
from typing import List, Dict, Tuple, Optional, Union


class SinegrafTokenizer:
    """
    Basit bir kelime/parça (subword benzeri) tabanlı tokenizer.

    Varsayım:
    - vocab_file bir JSON: {"merhaba": 123, " ": 7, "<pad>": 0, "<unk>": 1, "<eos>": 2, ...}
    - Yani anahtarlar string parçaları, değerler integer id.
    - Boşluk, <pad>, <unk>, <eos> gibi özel sembollerin sözlükte bulunması beklenir.

    Yaptığı şey:
    - encode():
        metni greedily (en uzun eşleşmeyi önce deneyerek) parçalara böler
        ve id dizisine çevirir.
    - encode_batch():
        birden çok metni sabit uzunlukta (context_length) tensöre yığar,
        gerekirse <pad> ile doldurur.
    - decode():
        id dizisinden tekrar string üretir.
    - tokenize():
        encode()'in döndürdüğü parça dizisinin string karşılığını verir.
    """

    def __init__(self, vocab_file: str):
        # Vokabı yükle
        with open(vocab_file, "r", encoding="utf-8") as f:
            vocab_map: Dict[str, int] = json.load(f)

        # token(str) -> id(int)
        self.vocab = vocab_map

        # id(int) -> token(str)
        self.id_to_token = {idx: tok for tok, idx in vocab_map.items()}

        # boyut
        self.vocab_size = len(vocab_map)

        # özel id'ler (yok olabilir, o yüzden .get ile alıyoruz)
        self._id_space = self.vocab.get(" ", None)
        self._id_pad = self.vocab.get("<pad>", None)
        self._id_unk = self.vocab.get("<unk>", None)
        self._id_eos = self.vocab.get("<eos>", None)

    # -----------------------
    # İç yardımcılar
    # -----------------------

    def _append_space_if_possible(self, arr: List[int]) -> None:
        """
        Kelimeler arasında ' ' id'sini eklemek istiyorsak buradan yapıyoruz.
        Vokapta boşluk yoksa hiçbir şey eklenmez.
        """
        if self._id_space is not None:
            arr.append(self._id_space)

    def _encode_single_word(self, word: str) -> List[int]:
        """
        Bir kelimeyi (örn 'merhabalar') greedy/en uzun eşleşme kuralıyla
        alt parçalara böler ve id listesini döndürür.

        Eğer hiçbir alt parça eşleşmezse <unk> id'sine düşer
        (ve <unk> tanımlı değilse hata verir).
        """
        encoded_ids: List[int] = []
        i = 0
        L = len(word)

        while i < L:
            matched = False

            # en uzun dilimden başlayıp küçülterek ara
            # örn. 'merhabalar' -> 'merhabalar', 'merhabala', ..., 'm'
            for j in range(L, i, -1):
                candidate = word[i:j]
                if candidate in self.vocab:
                    encoded_ids.append(self.vocab[candidate])
                    i = j
                    matched = True
                    break

            if not matched:
                # Hiçbir şey bulunamazsa bu karakter/alt parça <unk> olarak işaretlenir
                if self._id_unk is None:
                    raise KeyError("<unk> vokabda tanımlı değil.")
                encoded_ids.append(self._id_unk)
                i += 1

        return encoded_ids

    def _strip_trailing_space_token(self, tokens: List[int], original_text: str) -> None:
        """
        encode() işlemi sonunda, her kelimeden sonra otomatik boşluk token'ı ekliyoruz.
        Fakat metin boşlukla bitmiyorsa sondaki fazladan boşluğu düşürmek istiyoruz.
        Bu fonksiyon listeyi yerinde (in-place) düzenler.
        """
        if (
            len(tokens) > 0
            and (not original_text.endswith(" "))
            and self._id_space is not None
            and tokens[-1] == self._id_space
        ):
            tokens.pop()

    # -----------------------
    # Dış API
    # -----------------------

    def encode(self, text: str) -> torch.Tensor:
        """
        Metni token id dizisine çevir.

        Adımlar:
        - Boşluğa göre kelimelere ayır
        - Her kelimeyi greedy substring eşleşmesiyle parçalara böl
        - Kelimeler arasına (vokapta varsa) ' ' token'ını ekle
        - Sonda gereksiz boşluk token'ını temizle

        Dönüş: torch.LongTensor [L]
        """
        all_token_ids: List[int] = []

        # 'merhaba dünya' -> ["merhaba", "dünya"]
        for word in text.split():
            word_ids = self._encode_single_word(word)
            all_token_ids.extend(word_ids)

            # kelimeden sonra boşluk token'ı koymayı deneyelim
            self._append_space_if_possible(all_token_ids)

        # sonda fazladan boşluk kalmasın
        self._strip_trailing_space_token(all_token_ids, text)

        return torch.tensor(all_token_ids, dtype=torch.long)

    def encode_batch(self, texts, context_length: int) -> torch.Tensor:
        """
        Birden fazla metni sabit uzunluklu tensöre çevir.

        - Her metin encode edilir.
        - Eğer çok uzunsa kesilir.
        - Kısaysa <pad> ile doldurulur.
        - <pad> yoksa hata verir (çünkü sabit uzunluk yaratamayız).

        Dönüş: torch.LongTensor [B, context_length]
        """
        batch_encoded: List[List[int]] = []

        for t in texts:
            ids = self.encode(t).tolist()

            if len(ids) > context_length:
                # fazla kısmı kes (truncate)
                ids = ids[:context_length]
            else:
                # doldurma (<pad> zorunlu çünkü sabit uzunluk istiyoruz)
                if self._id_pad is None:
                    raise KeyError("<pad> vokabda tanımlı değil.")
                pad_needed = context_length - len(ids)
                ids = ids + [self._id_pad] * pad_needed

            batch_encoded.append(ids)

        return torch.tensor(batch_encoded, dtype=torch.long)

    def decode(self, ids) -> str:
        """
        Token id listesini tekrar stringe çevir.
        Bilinmeyen id'ler için "" (boş) basılır.
        """
        if isinstance(ids, torch.Tensor):
            ids = ids.detach().cpu().tolist()

        out_pieces: List[str] = []
        for idx in ids:
            piece = self.id_to_token.get(int(idx), "")
            out_pieces.append(piece)

        return "".join(out_pieces)

    def tokenize(self, text: str):
        """
        encode() ile elde edilen id dizisini al,
        bu id'lerin string parçalarını sırayla döndür.
        """
        token_ids = self.encode(text).tolist()
        return [self.id_to_token.get(i, "") for i in token_ids]

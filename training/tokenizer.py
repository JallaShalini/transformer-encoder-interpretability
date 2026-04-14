"""Simple whitespace tokenizer and vocabulary management.

This module deliberately avoids high-level tokenizers so you can see how
tokenization, vocabulary building, and numericalization work end-to-end.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


class SimpleTokenizer:
    """Whitespace + punctuation tokenizer with basic vocab handling.

    Vocabulary is stored as a token -> id mapping and persisted to
    artifacts/vocab.json so that the training pipeline and Streamlit app use a
    consistent tokenization scheme.
    """

    PAD_TOKEN = "[PAD]"
    UNK_TOKEN = "[UNK]"
    CLS_TOKEN = "[CLS]"
    SEP_TOKEN = "[SEP]"

    def __init__(self, vocab: Dict[str, int] | None = None) -> None:
        self.vocab: Dict[str, int] = vocab or {}
        self.id_to_token: Dict[int, str] = {}
        if self.vocab:
            self._build_inverse()

    # ----------------------
    # Core tokenization
    # ----------------------

    def tokenize(self, text: str) -> List[str]:
        """Tokenize a string using simple lowercase + punctuation splitting."""

        text = text.lower()
        # Split on non-word characters while keeping basic words and numbers
        tokens = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text)
        return tokens

    # ----------------------
    # Vocabulary management
    # ----------------------

    def build_vocab(
        self,
        texts: Iterable[str],
        min_freq: int = 1,
    ) -> None:
        """Build a vocabulary from an iterable of texts.

        Special tokens are always included with fixed indices:
        [PAD]=0, [UNK]=1, [CLS]=2, [SEP]=3.
        """

        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(self.tokenize(text))

        # Initialize vocab with special tokens
        vocab: Dict[str, int] = {}
        special_tokens = [
            self.PAD_TOKEN,
            self.UNK_TOKEN,
            self.CLS_TOKEN,
            self.SEP_TOKEN,
        ]
        for idx, tok in enumerate(special_tokens):
            vocab[tok] = idx

        # Add remaining tokens sorted by frequency (descending), then alphabetically
        sorted_tokens = sorted(
            (t for t, c in counter.items() if c >= min_freq),
            key=lambda t: (-counter[t], t),
        )
        for tok in sorted_tokens:
            if tok not in vocab:
                vocab[tok] = len(vocab)

        self.vocab = vocab
        self._build_inverse()

    def _build_inverse(self) -> None:
        self.id_to_token = {idx: tok for tok, idx in self.vocab.items()}

    def save_vocab(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Always write vocab using UTF-8 so it can be read reliably on
        # different platforms (e.g. Windows host, Linux Docker image).
        path.write_text(json.dumps(self.vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load_from_file(cls, path: str | Path) -> "SimpleTokenizer":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            vocab_text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            vocab_text = path.read_text(encoding="latin-1")
        vocab = json.loads(vocab_text)
        return cls(vocab=vocab)

    # ----------------------
    # Encoding / decoding
    # ----------------------

    def token_to_id(self, token: str) -> int:
        return self.vocab.get(token, self.vocab[self.UNK_TOKEN])

    def id_to_token_fn(self, idx: int) -> str:
        return self.id_to_token.get(idx, self.UNK_TOKEN)

    def encode(self, text: str, max_length: int) -> Tuple[List[int], List[int]]:
        """Encode text into input_ids and attention_mask.

        The sequence is framed as: [CLS] tokens [SEP], truncated and padded to
        `max_length`.
        """

        if not self.vocab:
            raise RuntimeError("Tokenizer vocabulary is empty. Build or load vocab first.")

        tokens = [self.CLS_TOKEN] + self.tokenize(text) + [self.SEP_TOKEN]
        # Truncate to leave room for special tokens
        tokens = tokens[: max_length]

        input_ids = [self.token_to_id(tok) for tok in tokens]
        attention_mask = [1] * len(input_ids)

        # Pad up to max_length
        pad_id = self.token_to_id(self.PAD_TOKEN)
        while len(input_ids) < max_length:
            input_ids.append(pad_id)
            attention_mask.append(0)

        return input_ids, attention_mask

    def decode(self, input_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decode a sequence of ids back into a string for debugging."""

        tokens: List[str] = []
        specials = {self.PAD_TOKEN, self.UNK_TOKEN, self.CLS_TOKEN, self.SEP_TOKEN}
        for idx in input_ids:
            tok = self.id_to_token_fn(idx)
            if skip_special_tokens and tok in specials:
                continue
            tokens.append(tok)
        return " ".join(tokens)


from __future__ import annotations


class CharTokenizer:
    """Character-level tokenizer with deterministic vocabulary ordering."""

    def __init__(self, chars: list[str]) -> None:
        self.chars: list[str] = sorted(set(chars))
        self.vocab_size: int = len(self.chars)
        self._stoi: dict[str, int] = {ch: i for i, ch in enumerate(self.chars)}
        self._itos: dict[int, str] = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        """Build a tokenizer directly from a raw text corpus."""
        return cls(list(text))

    def encode(self, text: str) -> list[int]:
        """Convert a string into a list of token IDs."""
        return [self._stoi[ch] for ch in text]

    def decode(self, token_ids: list[int]) -> str:
        """Convert a list of token IDs back into a string."""
        return "".join(self._itos[i] for i in token_ids)
"""Constrained decoding: decide which tokens may come next."""

from typing import Dict, List, Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from .vocabulary import Vocabulary

NORMAL, ESCAPE, DONE, INVALID = 0, 1, 2, -1
ESCAPABLE = '"\\/bfnrt'
DIGITS = "0123456789"


def string_end(text: str, state: int) -> int:
    """Run a token's characters through the JSON string machine."""
    for index, char in enumerate(text):
        if state == ESCAPE:
            if char not in ESCAPABLE:
                return INVALID
            state = NORMAL
        elif char == '"':
            return DONE  # anything after the quote is cut off
        elif char == "\\":
            state = ESCAPE
        elif ord(char) < 32:
            return INVALID
    return state


def cut_at_quote(text: str, state: int) -> str:
    """Keep a token's text up to the quote that closes the string."""
    for end in range(1, len(text) + 1):
        if string_end(text[:end], state) == DONE:
            return text[:end]
    return text


class TokenTable(BaseModel):
    """Lookups over the vocabulary, computed once per run."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    size: int
    by_text: Dict[str, List[int]]
    string_ok: Dict[int, np.ndarray[Any, Any]]
    string_next: Dict[int, np.ndarray[Any, Any]]

    @classmethod
    def build(cls, vocab: Vocabulary, size: int) -> "TokenTable":
        """Precompute everything the states need at every step."""
        by_text: Dict[str, List[int]] = {}
        for token_id, text in vocab.texts.items():
            if text and token_id < size:
                by_text.setdefault(text, []).append(token_id)
        nxt: Dict[int, np.ndarray[Any, Any]] = {}
        for state in (NORMAL, ESCAPE):
            ends = np.full(size, INVALID, dtype=np.int8)
            for text, ids in by_text.items():
                end = string_end(text, state)
                if end != INVALID:
                    ends[ids] = end
            nxt[state] = ends
        ok = {state: nxt[state] != INVALID for state in nxt}
        return cls(size=size, by_text=by_text, string_ok=ok,
                   string_next=nxt)

    def mask_for(self, texts: List[str]) -> np.ndarray[Any, Any]:
        """Boolean mask that allows exactly the tokens with these texts."""
        mask = np.zeros(self.size, dtype=bool)
        for text in texts:
            for token_id in self.by_text.get(text, []):
                mask[token_id] = True
        return mask


class ChoiceState(BaseModel):
    """Grow text so that it stays the beginning of one of the targets."""

    targets: List[str]
    text: str = ""

    def allowed(self, table: TokenTable) -> np.ndarray[Any, Any]:
        """Tokens that keep the text a prefix of some target."""
        pieces: List[str] = []
        for target in self.targets:
            if target.startswith(self.text):
                rest = target[len(self.text):]
                pieces += [rest[:end] for end in range(1, len(rest) + 1)]
        return table.mask_for(pieces)

    def advance(self, token: str, table: TokenTable) -> None:
        """Add the chosen token's text."""
        self.text += token

    @property
    def done(self) -> bool:
        """True once the text equals a complete target."""
        return self.text in self.targets

    def finish_text(self) -> str:
        """Text that completes the value if it must be cut short."""
        for target in self.targets:
            if target.startswith(self.text):
                return target[len(self.text):]
        return ""


class StringState(BaseModel):
    """Inside a JSON string, after the opening quote."""

    text: str = ""
    state: int = NORMAL

    def allowed(self, table: TokenTable) -> np.ndarray[Any, Any]:
        """Tokens that keep the string valid (may include the closing)."""
        return table.string_ok[self.state]

    def advance(self, token: str, table: TokenTable) -> None:
        """Add the chosen token and move the string machine."""
        self.state = string_end(token, self.state)
        self.text += token

    @property
    def done(self) -> bool:
        """True once the closing quote has been written."""
        return self.state == DONE

    def finish_text(self) -> str:
        """Text that closes the string if it must be cut short."""
        return ("\\" if self.state == ESCAPE else "") + '"'


class NumberState(BaseModel):
    """A JSON number followed by the character that ends it."""

    allow_fraction: bool
    stop: str
    text: str = ""
    done: bool = False

    def _can_stop(self) -> bool:
        """A number may end only after a digit."""
        return bool(self.text) and self.text[-1] in DIGITS

    def _next_chars(self) -> List[str]:
        """Characters that may follow the text written so far."""
        if self.text == "":
            return ["-"] + list(DIGITS)
        if self.text == "-":
            return list(DIGITS)
        if self.text in ("0", "-0"):  # JSON forbids leading zeros
            return ["."] if self.allow_fraction else []
        if self.text.endswith(".") or "." in self.text:
            return list(DIGITS)
        return list(DIGITS) + (["."] if self.allow_fraction else [])

    def allowed(self, table: TokenTable) -> np.ndarray[Any, Any]:
        """Single digits, sign, dot, and the stop token when possible."""
        chars = self._next_chars()
        if self._can_stop():
            chars.append(self.stop)
        return table.mask_for(chars)

    def advance(self, token: str, table: TokenTable) -> None:
        """Add a character, or finish when the stop token is chosen."""
        if token == self.stop:
            self.done = True
        else:
            self.text += token

    def finish_text(self) -> str:
        """Text that ends the number if it must be cut short."""
        return ("" if self._can_stop() else "0") + self.stop


def pick_token(logits: List[float], mask: np.ndarray[Any, Any]) -> int:
    """Set forbidden logits to -inf and return the best remaining id."""
    if len(logits) != len(mask):
        raise ValueError("logits and token table have different sizes")
    scores = np.array(logits, dtype=np.float64)
    scores[~mask] = -np.inf
    best = int(np.argmax(scores))
    if not mask[best]:
        raise ValueError("no token is allowed at this point")
    return best

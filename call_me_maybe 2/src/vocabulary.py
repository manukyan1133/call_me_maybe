"""Map every token id to the text it stands for."""

from typing import Dict

from pydantic import BaseModel

from .loader import read_json


def byte_decoder() -> Dict[str, int]:
    """Return the inverse of the GPT-2 byte-to-character table."""
    printable = (list(range(ord("!"), ord("~") + 1))
                 + list(range(ord("¡"), ord("¬") + 1))
                 + list(range(ord("®"), ord("ÿ") + 1)))
    table: Dict[str, int] = {}
    extra = 0
    for byte in range(256):
        if byte in printable:
            table[chr(byte)] = byte
        else:
            table[chr(256 + extra)] = byte  # e.g. space -> 'Ġ'
            extra += 1
    return table


class Vocabulary(BaseModel):
    """Token id to text. Ids without usable text are simply absent."""

    texts: Dict[int, str]

    @classmethod
    def from_file(cls, path: str) -> "Vocabulary":
        """Build the table from the model's vocab.json."""
        raw = read_json(path)
        if not isinstance(raw, dict):
            raise ValueError(f"'{path}' must contain a JSON object")
        to_byte = byte_decoder()
        texts: Dict[int, str] = {}
        for token, token_id in raw.items():
            if not isinstance(token_id, int):
                raise ValueError(f"'{path}': bad id for token '{token}'")
            try:
                data = bytes(to_byte[char] for char in token)
                texts[token_id] = data.decode("utf-8")
            except (KeyError, UnicodeDecodeError):
                continue  # half a character: never allowed
        return cls(texts=texts)

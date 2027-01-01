"""Self-contained byte-level UTF-8 multimodal tokenizer (vocab_size=264)."""
from __future__ import annotations

from typing import Dict, List

PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
UNK_ID = 259
IMG_ID = 260
VOCAB_SIZE = 264


class MultimodalByteTokenizer:
    vocab_size: int = VOCAB_SIZE
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID
    unk_id: int = UNK_ID
    img_id: int = IMG_ID

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(text.encode("utf-8", errors="replace"))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        raw = bytearray()
        for tid in ids:
            if 0 <= tid < 256:
                raw.append(tid)
            elif not skip_special:
                if tid == self.bos_id:
                    raw.extend(b"<|bos|>")
                elif tid == self.eos_id:
                    raw.extend(b"<|eos|>")
                elif tid == self.img_id:
                    raw.extend(b"<|img|>")
                elif tid == self.pad_id:
                    raw.extend(b"<|pad|>")
        return raw.decode("utf-8", errors="replace")

    def to_dict(self) -> Dict:
        return {
            "type": "multimodal-byte-utf8",
            "vocab_size": self.vocab_size,
            "pad_id": self.pad_id,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "unk_id": self.unk_id,
            "img_id": self.img_id,
        }

    @classmethod
    def from_dict(cls, _data: Dict) -> "MultimodalByteTokenizer":
        return cls()

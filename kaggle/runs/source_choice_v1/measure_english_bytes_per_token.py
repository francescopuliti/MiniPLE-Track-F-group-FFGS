"""Bytes per token of the frozen English validation (record source_choice_v1).

The PROPOSAL compares Italian (2.75 bytes/token, tokenizer_stats_v1) with
"about 4.66 bytes/token on the English validation". That figure came from a
quick check on 5 December 2026 that was never saved as a script. This script
recomputes it on the whole of `baselines/validation/val_l2.bin` in two ways:

1. "dec5": the 5 December method. Every token id is mapped to the length of
   its byte-level token string (one character per byte), special tokens count
   0 bytes, and the total is divided by *all* positions of the file, BOS
   included.
2. "documents": the same convention as the Italian numbers. The file is cut
   at every BOS, each complete document (between two BOS) is decoded to text,
   and its UTF-8 bytes, characters and whitespace words are divided by its
   tokens, BOS excluded. The tokens after the last BOS are a cut document and
   are left out, as are tokens before the first BOS (there are none).

Only statistics are written; no English text is stored (course notice on the
L3 corpus: do not rehost it).

Usage: python -I measure_english_bytes_per_token.py TOKENIZER_JSON VAL_L2_BIN OUT_JSON
"""
import hashlib
import json
import platform
import sys

import numpy as np
import tokenizers
from tokenizers import Tokenizer

EXPECTED_SHA256 = {
    "tokenizer.json": "78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272",
    "val_l2.bin": "cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8",
}
CONTEXT = 2048


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    tok_path, bin_path, out_path = sys.argv[1:4]
    hashes = {"tokenizer.json": sha256(tok_path), "val_l2.bin": sha256(bin_path)}
    for name, value in hashes.items():
        if value != EXPECTED_SHA256[name]:
            raise SystemExit(f"{name}: sha256 {value} is not the expected {EXPECTED_SHA256[name]}")

    tok = Tokenizer.from_file(tok_path)
    bos = tok.token_to_id("<|bos|>")
    special = set(tok.get_added_tokens_decoder())
    token_bytes = np.zeros(tok.get_vocab_size(), dtype=np.int64)
    for text, i in tok.get_vocab().items():
        if i not in special:
            token_bytes[i] = len(text)

    ids = np.fromfile(bin_path, dtype=np.uint16)
    cuts = np.flatnonzero(ids == bos)

    # 1. The 5 December method.
    dec5_bytes = int(token_bytes[ids].sum())
    dec5 = {
        "positions": int(ids.size),
        "bos_positions": int(cuts.size),
        "token_string_bytes": dec5_bytes,
        "bytes_per_position": dec5_bytes / ids.size,
        "bytes_per_non_bos_token": dec5_bytes / (ids.size - cuts.size),
    }

    # 2. Complete documents, decoded, BOS excluded.
    n_tok = n_bytes = n_chars = n_words = 0
    vocab_bytes = 0
    doc_tokens = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        doc = ids[a + 1:b]
        text = tok.decode(doc.tolist(), skip_special_tokens=False)
        n_tok += doc.size
        n_bytes += len(text.encode("utf-8"))
        n_chars += len(text)
        n_words += len(text.split())
        vocab_bytes += int(token_bytes[doc].sum())
        doc_tokens.append(doc.size)
    d = np.array(doc_tokens)
    documents = {
        "complete_documents": int(d.size),
        "tokens_before_first_bos": int(cuts[0]),
        "tokens_after_last_bos_left_out": int(ids.size - cuts[-1] - 1),
        "tokens": int(n_tok),
        "utf8_bytes": int(n_bytes),
        "token_string_bytes": int(vocab_bytes),
        "characters": int(n_chars),
        "whitespace_words": int(n_words),
        "bytes_per_token": n_bytes / n_tok,
        "characters_per_token": n_chars / n_tok,
        "tokens_per_character": n_tok / n_chars,
        "tokens_per_byte": n_tok / n_bytes,
        "tokens_per_word": n_tok / n_words,
        "doc_tokens_mean": float(d.mean()),
        "doc_tokens_median": float(np.median(d)),
        "doc_tokens_p10": float(np.percentile(d, 10)),
        "doc_tokens_p90": float(np.percentile(d, 90)),
        "doc_tokens_max": int(d.max()),
        "share_docs_over_context": float((d > CONTEXT).mean()),
        "share_tokens_in_docs_over_context": float(d[d > CONTEXT].sum() / d.sum()),
    }

    result = {
        "inputs": {"tokenizer.json": tok_path, "val_l2.bin": bin_path},
        "sha256": hashes,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "tokenizers": tokenizers.__version__,
            "machine": platform.machine(),
            "system": platform.platform(),
        },
        "context": CONTEXT,
        "dec5_method": dec5,
        "complete_documents": documents,
    }
    text = json.dumps(result, indent=2)
    with open(out_path, "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

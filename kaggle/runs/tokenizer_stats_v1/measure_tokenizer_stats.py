"""Tokenizer and corpus statistics for Track F (docs/TRACKS.md: Italian tokens per character/byte,
corpus coverage and document lengths), measured on the prepared corpus data_it_v3.

Usage:
    python -I measure_tokenizer_stats.py DATA_DIR DEV_BIN CARD_README TREE_TRAIN_JSON TREE_TEST_JSON OUT_JSON

DATA_DIR holds metadata.json, dev_it_docs.jsonl, test_it_docs.jsonl and tokenizer.json of data_it_v3.
DEV_BIN is dev_it.bin of data_it_v3. CARD_README is the FineWeb2 README.md and TREE_*_JSON are the
Hub file listings of data/ita_Latn/{train,test}, all at the revision pinned in metadata.json.
The script only reads its inputs; every number it prints is also written to OUT_JSON.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

TOKENIZER_SHA256 = "78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272"   # PROPOSAL, frozen tokenizer
DEV_BIN_SHA256 = "2e9ffc7448a46db80af6694224aa56f27141bfa92194f40e24daba57159ad589"     # data_it_v3 data.sha256
CONTEXT = 2048
EXAMPLES = ["è", "perché", "città", "più", "Però è già così.", "the city is"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def doc_lengths(path):
    """Per-document token counts of a dev/test index. The counts include the BOS that starts each document."""
    tokens = np.array([json.loads(line)["tokens"] for line in open(path)], dtype=np.int64)
    total = int(tokens.sum())
    return {
        "documents": int(tokens.size),
        "tokens_including_bos": total,
        "p99": float(np.percentile(tokens, 99)),
        "share_of_tokens_in_documents_over_2048": float(tokens[tokens > CONTEXT].sum() / total),
        "share_of_documents_under_128": float((tokens < 128).mean()),
    }


def card_row(readme, subset):
    lines = readme.read_text(encoding="utf-8").splitlines()
    header = next(line for line in lines if line.startswith("| ISO 639-3 code"))
    row = next(line for line in lines if f"`{subset}`" in line and line.startswith("|"))
    cells = lambda line: [c.strip() for c in line.strip("|").split("|")]
    return header, row, dict(zip(cells(header), cells(row)))


def main():
    data_dir, dev_bin, readme, tree_train, tree_test, out = map(Path, sys.argv[1:7])
    meta = json.loads((data_dir / "metadata.json").read_text())
    tok_path = data_dir / "tokenizer.json"
    assert sha256(tok_path) == TOKENIZER_SHA256, "not the frozen course tokenizer"
    assert sha256(dev_bin) == DEV_BIN_SHA256, "not the data_it_v3 dev split"
    tokenizer = Tokenizer.from_file(str(tok_path))
    vocab, bos = meta["vocab_size"], meta["bos_token_id"]

    result = {"inputs": {
        "metadata.json": sha256(data_dir / "metadata.json"),
        "dev_it_docs.jsonl": sha256(data_dir / "dev_it_docs.jsonl"),
        "test_it_docs.jsonl": sha256(data_dir / "test_it_docs.jsonl"),
        "tokenizer.json": TOKENIZER_SHA256,
        "dev_it.bin": DEV_BIN_SHA256,
        "fineweb2_README.md": sha256(readme),
        "fineweb2_tree_train.json": sha256(tree_train),
        "fineweb2_tree_test.json": sha256(tree_test),
        "source": meta["source"],
    }}

    # 1. Tokens per character/byte/word and document lengths, as prepare_italian_data.py computed them
    #    on the full splits (train included) when the corpus was prepared.
    stats = meta["tokenizer_stats"]
    result["tokenizer_stats_from_preparation"] = stats
    result["derived"] = {split: {
        "tokens_per_character": s["tokens_excluding_bos"] / s["characters"],
        "tokens_per_byte": s["tokens_excluding_bos"] / s["utf8_bytes"],
        "bytes_per_character": s["utf8_bytes"] / s["characters"],
    } for split, s in stats.items()}

    # 2. Document lengths beyond the preparation summary (dev/test indexes; train has no index on disk).
    result["document_lengths"] = {split: doc_lengths(data_dir / f"{split}_it_docs.jsonl") for split in ("dev", "test")}

    # 3. Coverage of FineWeb2 ita_Latn at the pinned revision.
    header, row, card = card_row(readme, meta["source"]["config"])
    files = {name: [x for x in json.loads(p.read_text()) if x.get("type") == "file"]
             for name, p in (("train", tree_train), ("test", tree_test))}
    used = meta["splits"]["train"]["sources"][0]
    used_file = next(x for x in files["train"] if x["path"] == used["file"])
    assert used_file["lfs"]["oid"] == used["sha256"], "train file at this revision differs from the one prepared"
    counts = meta["splits"]["train"]["counts"]
    card_docs = int(card["Documents"].replace(",", ""))
    card_words = int(card["Words"].replace(",", ""))
    train_disk = sum(x["size"] for x in files["train"])
    result["coverage"] = {
        "card_header": header, "card_row": row,
        "card_documents": card_docs, "card_words": card_words,
        "card_utf8_bytes": card["UTF-8 Bytes"], "card_disk_size": card["Disk size"],
        "train_files": len(files["train"]), "train_files_bytes_on_hub": train_disk,
        "train_files_bytes_on_hub_in_GiB": train_disk / 2**30,
        "test_files": len(files["test"]),
        "used_file": used["file"], "used_file_bytes": used_file["size"],
        "row_groups_read": used["row_groups_read"], "row_groups_in_file": used["row_groups"],
        "documents_read": counts["documents_read"], "documents_written": counts["documents_written"],
        "share_of_documents_read": counts["documents_read"] / card_docs,
        "share_of_documents_written": counts["documents_written"] / card_docs,
        "share_of_whitespace_words_written_vs_card_words": stats["train"]["whitespace_words"] / card_words,
        "note": "the card's Disk size equals the Hub train files in GiB, so its UTF-8 Bytes is likely GiB too; "
                "card Words may count words differently from whitespace splitting",
    }

    # 4. Vocabulary use on the dev split (BOS removed).
    ids = np.fromfile(dev_bin, dtype=meta["dtype"])
    ids = ids[ids != bos]
    assert ids.size == stats["dev"]["tokens_excluding_bos"]
    counts_per_id = np.bincount(ids, minlength=vocab)
    ordered = np.sort(counts_per_id)[::-1]
    cumulative = np.cumsum(ordered) / ordered.sum()
    single_bytes = np.argsort(counts_per_id[:256])[::-1][:12]   # ids 0-255 are the byte alphabet of the BPE
    result["vocabulary_use_dev"] = {
        "vocab_size": vocab,
        "types_used": int((counts_per_id > 0).sum()),
        "share_of_vocab_used": float((counts_per_id > 0).mean()),
        "types_covering_50_90_99_percent_of_tokens": [int(np.searchsorted(cumulative, q)) + 1 for q in (0.5, 0.9, 0.99)],
        "share_of_tokens_that_are_single_byte_tokens": float(counts_per_id[:256].sum() / counts_per_id.sum()),
        "most_frequent_single_byte_tokens": [[tokenizer.id_to_token(int(i)), float(counts_per_id[i] / counts_per_id.sum())]
                                             for i in single_bytes],
    }

    # 5. How some Italian words are split (byte-level BPE shows UTF-8 bytes as latin-1 symbols: 'Ã¨' is 'è').
    result["examples"] = {text: tokenizer.encode(text).tokens for text in EXAMPLES}

    out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

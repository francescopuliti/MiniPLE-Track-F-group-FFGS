"""Quick tokenizer statistics: Italian clean_mc4_it shard vs English frozen validation."""
import gzip, json, sys, hashlib, statistics as st
import numpy as np
from tokenizers import Tokenizer

tok_path, it_shard, en_bin = sys.argv[1:4]
tok = Tokenizer.from_file(tok_path)
bos = tok.token_to_id("<|bos|>")


def stats(texts, label):
    n_bytes = n_chars = n_words = n_tok = 0
    doc_toks = []
    roundtrip_fail = 0
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False).ids
        if tok.decode(ids, skip_special_tokens=False) != t:
            roundtrip_fail += 1
        n_bytes += len(t.encode("utf-8")); n_chars += len(t); n_words += len(t.split()); n_tok += len(ids)
        doc_toks.append(len(ids))
    d = np.array(doc_toks)
    print(f"\n== {label}: {len(d):,} docs, {n_tok:,} tokens")
    print(f"  bytes/token {n_bytes/n_tok:.2f} | chars/token {n_chars/n_tok:.2f} | tokens/word {n_tok/n_words:.2f}")
    print(f"  doc tokens: median {int(np.median(d))}, mean {d.mean():.0f}, p90 {int(np.percentile(d,90))}, max {d.max()}; >2048 tok: {(d>2048).mean()*100:.1f}%")
    print(f"  round-trip failures: {roundtrip_fail}")
    return n_tok, len(d)


# Italian
docs = [json.loads(l) for l in gzip.open(it_shard, "rt", encoding="utf-8")]
texts = [d["text"] for d in docs]
uniq = len({hashlib.sha1(t.encode()).hexdigest() for t in texts})
print(f"Italian shard: {len(texts):,} docs, exact-duplicate docs: {len(texts)-uniq}")
it_tok, it_docs = stats(texts, "Italian clean_mc4_it (validation shard 0)")

# English: decode documents from the frozen validation token file (first ~2M tokens)
arr = np.fromfile(en_bin, dtype=np.uint16, count=2_000_000)
cuts = np.where(arr == bos)[0]
en_texts = [tok.decode(arr[a + 1:b].tolist(), skip_special_tokens=False) for a, b in zip(cuts[:-1], cuts[1:])]
stats(en_texts, "English frozen val_l2 (first 2M tokens)")

print("\nExample splits:")
for w in ["perché", "città", "università", "è", "Repubblica", "incredibilmente", "gli", "dell'anno", "sarebbero"]:
    ids = tok.encode(w, add_special_tokens=False).ids
    print(f"  {w!r:22} -> {len(ids)} tok {[tok.id_to_token(i) for i in ids]}")

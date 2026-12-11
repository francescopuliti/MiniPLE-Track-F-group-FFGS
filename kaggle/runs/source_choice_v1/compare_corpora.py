"""Side-by-side stats: Clean mC4 IT validation shard 0 vs FineWeb2 ita_Latn test split."""
import gzip, json, sys, random, re, collections
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

tok_path, mc4_path, fw2_path = sys.argv[1:4]
tok = Tokenizer.from_file(tok_path)

mc4 = [json.loads(l) for l in gzip.open(mc4_path, "rt", encoding="utf-8")]
mc4 = [{"text": d["text"], "url": d["url"], "year": d["timestamp"][:4]} for d in mc4]
t = pq.read_table(fw2_path, columns=["text", "url", "date", "minhash_cluster_size"]).to_pylist()
fw2 = [{"text": d["text"], "url": d["url"], "year": (d["date"] or "")[:4], "cluster": d["minhash_cluster_size"]} for d in t]

MARKERS = {
    "cookie": re.compile(r"\bcookie", re.I),
    "copyright/©": re.compile(r"©|tutti i diritti riservati", re.I),
    "url_in_text": re.compile(r"https?://|www\."),
    "Ã-mojibake": re.compile(r"Ã[\x80-\xbf¨©ł]"),
}


def report(name, docs):
    texts = [d["text"] for d in docs]
    enc = tok.encode_batch(texts, add_special_tokens=False)
    toks = np.array([len(e.ids) for e in enc])
    nbytes = sum(len(x.encode()) for x in texts)
    words = sum(len(x.split()) for x in texts)
    lines = np.array([x.count("\n") + 1 for x in texts])
    print(f"\n=== {name}: {len(docs):,} docs, {toks.sum():,} tokens")
    print(f"  bytes/token {nbytes/toks.sum():.2f} | tokens/word {toks.sum()/words:.2f}")
    print(f"  doc tokens: p10 {int(np.percentile(toks,10))}, median {int(np.median(toks))}, mean {toks.mean():.0f}, "
          f"p90 {int(np.percentile(toks,90))}; <200 tok {np.mean(toks<200)*100:.1f}%; >2048 {np.mean(toks>2048)*100:.1f}%")
    print(f"  lines/doc median {int(np.median(lines))}")
    years = collections.Counter(d["year"] for d in docs)
    print("  crawl years:", dict(sorted(years.items())))
    for k, rx in MARKERS.items():
        print(f"  docs with {k}: {np.mean([bool(rx.search(x)) for x in texts])*100:.1f}%")
    if "cluster" in docs[0]:
        c = np.array([d["cluster"] or 1 for d in docs])
        print(f"  minhash_cluster_size>1: {np.mean(c>1)*100:.1f}% (median {np.median(c)}, max {c.max()})")
    random.seed(0)
    for d in random.sample(docs, 2):
        print("  ---", d["url"][:70])
        print("     ", d["text"][:260].replace("\n", " ⏎ "))


report("Clean mC4 IT (validation shard 0)", mc4)
report("FineWeb2 ita_Latn (test split)", fw2)

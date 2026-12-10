"""Load MultiBLiMP ita at the pinned revision (offline, from a copied hub cache) and dump rows + fingerprint."""
import hashlib, json, sys
import datasets, pandas
out = sys.argv[1]
ds = datasets.load_dataset("csv", data_files=sys.argv[3], sep="\t", cache_dir=sys.argv[2])
split = list(ds)[0]
rows = list(ds[split])
h = hashlib.sha256()
for d in rows:
    h.update(json.dumps(d, sort_keys=True, ensure_ascii=False, default=str).encode() + b"\n")
print("pandas", pandas.__version__, "datasets", datasets.__version__, "split", split, len(rows), h.hexdigest())
print("features", ds[split].features)
with open(out, "w") as f:
    for d in rows:
        f.write(json.dumps(d, sort_keys=True, ensure_ascii=False, default=str) + "\n")

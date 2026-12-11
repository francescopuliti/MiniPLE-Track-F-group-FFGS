# English bytes per token, quick check (5 December 2026)

Copied verbatim from the session transcript. This is where the PROPOSAL's "about 4.66 bytes/token" came from. It also printed numbers used in the progress diary (the CE values are the ones of `eval_before_v1`).

Started (UTC): 2026-12-05T10:38:59.028Z

Command, exactly as run:

```
S=/tmp/work; $S/venv312/bin/pip install -q numpy tokenizers 2>&1 | tail -1; cd ~/Desktop/MiniPLE-TrackF/miniple-challenge && ls baselines/validation && $S/venv312/bin/python - <<'EOF'
import json, math, numpy as np
from tokenizers import Tokenizer
tok = Tokenizer.from_file("baselines/validation/tokenizer.json")
special = set(tok.get_added_tokens_decoder())
lens = np.zeros(tok.get_vocab_size(), dtype=np.int64)
for t, i in tok.get_vocab().items():
    if i in special: continue
    lens[i] = len(t)  # byte-level BPE: one char per byte
import glob
f = [p for p in glob.glob("baselines/validation/*.bin")][0]; print(f)
a = np.fromfile(f, dtype=np.uint16)
print("tokens", a.size, "bytes/token", lens[a].sum()/a.size)
bpt = lens[a].sum()/a.size
ce = 2.7997181564569473
print("EN bpb approx", ce/math.log(2)/bpt)
print("IT prob geo", math.exp(-4.221051), "EN", math.exp(-ce), "ppl", math.exp(4.221051), math.exp(ce), "random", math.log(32768))
EOF
```

Output:

```
manifest.json
metadata.json
tokenizer.json
val_l2.bin
baselines/validation/val_l2.bin
tokens 5000001 bytes/token 4.662743267451346
EN bpb approx 0.8662581807586891
IT prob geo 0.014683204344752553 EN 0.0608272039641959 ppl 68.10502506950246 16.44001260667217 random 10.39720770839918
```

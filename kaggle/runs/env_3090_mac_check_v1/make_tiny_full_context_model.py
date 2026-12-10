"""Tiny untrained MiniPLE with the real vocabulary and context length, for a full dry run of the evaluator."""
from dataclasses import asdict
import sys
import torch
sys.path.insert(0, sys.argv[1])
from model import MiniPLE, MiniPLEConfig
torch.manual_seed(1337)
REAL = torch.load(sys.argv[3], map_location="cpu", weights_only=False)["model_config"]["max_seq_len"]   # the 50B's (the 3090 check reads the course checkpoint: py3.13 pilot files do not unpickle on 3.12)
cfg = MiniPLEConfig(vocab_size=32768, max_seq_len=REAL, n_layers=1, d_model=8, d_ff=16, n_heads=2,
                    n_kv_heads=1, head_dim=4, local_window=4, attention_pattern="G", ple_dim=4,
                    attn_backend="sdpa", loss_backend="chunked")
torch.save({"model_config": asdict(cfg), "model": MiniPLE(cfg).eval().state_dict(), "step": 0}, sys.argv[2])
print(cfg)

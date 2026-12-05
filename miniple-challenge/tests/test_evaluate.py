"""CPU checks for scripts/evaluate.py precision options: reference defaults, explicit choices, scoring."""
from dataclasses import asdict
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import MiniPLE, MiniPLEConfig

HAVE_LM_EVAL = importlib.util.find_spec("lm_eval") is not None
TOKENIZER_DIR = ROOT / "baselines/validation"


def load_evaluate():
    # Load by path under a private name: lm_eval depends on the unrelated "evaluate" package.
    spec = importlib.util.spec_from_file_location("miniple_evaluate", ROOT / "scripts/evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(HAVE_LM_EVAL, "lm_eval not installed (pip install -r requirements-eval.txt)")
class EvaluatePrecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.E = load_evaluate()

    def test_defaults_are_the_reference_settings(self):
        E = self.E
        self.assertEqual(E.choose_precision(torch.device("cuda:0")), ("flash", torch.bfloat16))
        self.assertEqual(E.choose_precision(torch.device("cpu")), ("sdpa", None))

    def test_explicit_settings_for_other_gpus(self):
        cuda = torch.device("cuda:0")
        for attn, dtype, expected in [("sdpa", "fp16", ("sdpa", torch.float16)),
                                      ("sdpa", "fp32", ("sdpa", None)),
                                      ("sdpa", "bf16", ("sdpa", torch.bfloat16)),
                                      ("flash", "fp16", ("flash", torch.float16)),
                                      ("auto", "fp16", ("flash", torch.float16)),
                                      ("sdpa", "auto", ("sdpa", torch.bfloat16))]:
            with self.subTest(attn=attn, dtype=dtype):
                self.assertEqual(self.E.choose_precision(cuda, attn, dtype), expected)

    def test_impossible_combinations_are_rejected_before_loading(self):
        E = self.E
        for device, attn, dtype in [("cpu", "flash", "auto"), ("cpu", "sdpa", "fp16"),
                                    ("cpu", "auto", "bf16"), ("cuda:0", "flash", "fp32"),
                                    ("cuda:0", "sdpa", "fp8")]:
            with self.subTest(device=device, attn=attn, dtype=dtype), self.assertRaises(ValueError):
                E.choose_precision(torch.device(device), attn, dtype)
        # The command line refuses them too, without touching the (missing) checkpoint.
        with self.assertRaises(SystemExit):
            E.main(["--checkpoint", "missing.pt", "--data-dir", str(TOKENIZER_DIR), "--attn", "flash"])
        with self.assertRaises(SystemExit):
            E.main(["--checkpoint", "missing.pt", "--data-dir", str(TOKENIZER_DIR), "--dtype", "fp8"])

    def test_scores_match_the_model_and_dtype_reaches_autocast(self):
        E = self.E
        torch.manual_seed(1337)
        cfg = MiniPLEConfig(vocab_size=32768, max_seq_len=16, n_layers=1, d_model=8, d_ff=16, n_heads=2,
                            n_kv_heads=1, head_dim=4, local_window=4, attention_pattern="G", ple_dim=4,
                            attn_backend="sdpa", loss_backend="chunked")
        model = MiniPLE(cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "tiny.pt"
            torch.save({"model_config": asdict(cfg), "model": model.state_dict(), "step": 9}, ckpt)
            default = E.MiniPLEHarness(ckpt, TOKENIZER_DIR, batch_size=2)
            explicit = E.MiniPLEHarness(ckpt, TOKENIZER_DIR, batch_size=3, attn="sdpa", dtype="fp32")
            self.assertEqual((default.attn_backend, default.autocast_dtype), ("sdpa", None))
            self.assertEqual(default.model.cfg.attn_backend, "sdpa")
            self.assertEqual(default.step, 10)

            pairs = [("La capitale d'Italia è", " Roma"), ("Il gatto", " dorme sul divano"),
                     ("Two plus two is", " four"), ("Ciao", " a tutti")]
            requests = [((c, x), default.tok_encode(c), default.tok_encode(x, add_special_tokens=False))
                        for c, x in pairs]
            scores = default._loglikelihood_tokens(requests)
            self.assertEqual(explicit._loglikelihood_tokens(requests), scores)

            # Independent reference: full logits from the model's own forward pass.
            with torch.no_grad():
                for (_, ctx, cont), (logp, _) in zip(requests, scores):
                    ids = torch.tensor([ctx + cont[:-1]])
                    logits = model(ids, return_logits=True)["logits"][0].float()
                    want = torch.log_softmax(logits, -1)[len(ctx) - 1:].gather(
                        1, torch.tensor(cont)[:, None]).sum().item()
                    self.assertAlmostEqual(logp, want, places=4)

            # A reduced-precision choice must actually reach autocast (BF16 autocast also runs on CPU).
            low = E.MiniPLEHarness(ckpt, TOKENIZER_DIR, batch_size=2)
            low.autocast_dtype = torch.bfloat16
            low_scores = low._loglikelihood_tokens(requests)
            self.assertNotEqual([s for s, _ in low_scores], [s for s, _ in scores])
            for (a, _), (b, _) in zip(low_scores, scores):
                self.assertAlmostEqual(a, b, delta=0.05 * max(1.0, abs(b)))


if __name__ == "__main__":
    unittest.main()

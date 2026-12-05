"""CPU checks for scripts/evaluate.py precision options: reference defaults, explicit choices, scoring."""
from dataclasses import asdict
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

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
        # FlashAttention in FP32 is impossible with or without a GPU, so this holds on any machine.
        with self.assertRaises(SystemExit):
            E.main(["--checkpoint", "missing.pt", "--data-dir", str(TOKENIZER_DIR),
                    "--attn", "flash", "--dtype", "fp32"])
        with self.assertRaises(SystemExit):
            E.main(["--checkpoint", "missing.pt", "--data-dir", str(TOKENIZER_DIR), "--dtype", "fp8"])

    @staticmethod
    def tiny_checkpoint(path):
        torch.manual_seed(1337)
        cfg = MiniPLEConfig(vocab_size=32768, max_seq_len=16, n_layers=1, d_model=8, d_ff=16, n_heads=2,
                            n_kv_heads=1, head_dim=4, local_window=4, attention_pattern="G", ple_dim=4,
                            attn_backend="sdpa", loss_backend="chunked")
        model = MiniPLE(cfg).eval()
        torch.save({"model_config": asdict(cfg), "model": model.state_dict(), "step": 9}, path)
        return model

    @staticmethod
    def requests_for(harness):
        pairs = [("La capitale d'Italia è", " Roma"), ("Il gatto", " dorme sul divano"),
                 ("Two plus two is", " four"), ("Ciao", " a tutti")]
        return [((c, x), harness.tok_encode(c), harness.tok_encode(x, add_special_tokens=False)) for c, x in pairs]

    def cpu_harness(self, ckpt, **kwargs):
        # This exactness check compares against plain FP32 math, so it always runs on the CPU,
        # also on a GPU machine; the GPU path has its own test below.
        with patch.object(torch.cuda, "is_available", return_value=False):
            return self.E.MiniPLEHarness(ckpt, TOKENIZER_DIR, **kwargs)

    def test_scores_match_the_model_and_dtype_reaches_autocast(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "tiny.pt"
            model = self.tiny_checkpoint(ckpt)
            default = self.cpu_harness(ckpt, batch_size=2)
            explicit = self.cpu_harness(ckpt, batch_size=3, attn="sdpa", dtype="fp32")
            self.assertEqual(default.device.type, "cpu")
            self.assertEqual((default.attn_backend, default.autocast_dtype), ("sdpa", None))
            self.assertEqual(default.model.cfg.attn_backend, "sdpa")
            self.assertEqual(default.step, 10)

            requests = self.requests_for(default)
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
            low = self.cpu_harness(ckpt, batch_size=2)
            low.autocast_dtype = torch.bfloat16
            low_scores = low._loglikelihood_tokens(requests)
            self.assertNotEqual([s for s, _ in low_scores], [s for s, _ in scores])
            for (a, _), (b, _) in zip(low_scores, scores):
                self.assertAlmostEqual(a, b, delta=0.05 * max(1.0, abs(b)))

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
    def test_gpu_scores_with_sdpa_fp16_match_fp32(self):
        """The setting used on GPUs without FlashAttention/BF16 (e.g. Kaggle T4), run on the real GPU."""
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "tiny.pt"
            self.tiny_checkpoint(ckpt)
            gpu = self.E.MiniPLEHarness(ckpt, TOKENIZER_DIR, batch_size=2, attn="sdpa", dtype="fp16")
            self.assertEqual(gpu.device.type, "cuda")
            self.assertEqual(next(gpu.model.parameters()).device.type, "cuda")
            self.assertEqual((gpu.attn_backend, gpu.autocast_dtype), ("sdpa", torch.float16))
            reference = self.cpu_harness(ckpt, batch_size=2)
            requests = self.requests_for(gpu)
            got, want = gpu._loglikelihood_tokens(requests), reference._loglikelihood_tokens(requests)
            for (a, _), (b, _) in zip(got, want):
                self.assertTrue(torch.isfinite(torch.tensor(a)))
                self.assertAlmostEqual(a, b, delta=0.02 * max(1.0, abs(b)))


if __name__ == "__main__":
    unittest.main()

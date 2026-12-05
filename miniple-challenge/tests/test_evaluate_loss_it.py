"""CPU checks for the Italian loss evaluator: tiny model, real frozen tokenizer, no downloads."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_loss_it as E
from model import MiniPLE, MiniPLEConfig
from validation_reference import TOKENIZER_SHA256

TOKENIZER = ROOT / "baselines/validation/tokenizer.json"
TEXTS = [
    "Perché la città è più bella così? Sì, è così! 🙂",
    "L'università di Roma — caffè, libertà e qualità «tra virgolette».",
    "Prima riga\n\nseconda riga\tcon tabulazione e numeri 1.234,56 €",
]


def tiny_model():
    torch.manual_seed(1337)
    return MiniPLE(MiniPLEConfig(
        vocab_size=32, max_seq_len=8, n_layers=1, d_model=8, d_ff=16,
        n_heads=2, n_kv_heads=1, head_dim=4, local_window=4,
        attention_pattern="G", ple_dim=4, attn_backend="sdpa", loss_backend="chunked")).eval()


class ItalianLossEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.tok = Tokenizer.from_file(str(TOKENIZER))
        self.bos = self.tok.token_to_id("<|bos|>")

    def write_corpus(self, repeats=60):
        """A minimal directory in the prepare_italian_data.py layout (dev split only)."""
        out = self.root / "corpus"
        out.mkdir()
        shutil.copy(TOKENIZER, out / "tokenizer.json")
        tokens, index = [], []
        for text in TEXTS * repeats:
            ids = [self.bos] + self.tok.encode(text, add_special_tokens=False).ids
            index.append({"offset": len(tokens), "tokens": len(ids), "utf8_bytes": len(text.encode("utf-8"))})
            tokens.extend(ids)
        np.asarray(tokens, dtype=np.uint16).tofile(out / "dev_it.bin")
        (out / "dev_it_docs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in index))
        (out / "metadata.json").write_text(json.dumps({
            "kind": "track_f_italian_corpus", "vocab_size": 32768,
            "tokenizer": {"sha256": TOKENIZER_SHA256}, "files": {"dev_it.bin": len(tokens)}}))
        digest = hashlib.sha256((out / "dev_it.bin").read_bytes()).hexdigest()
        (out / "data.sha256").write_text(f"{digest}  dev_it.bin\n")
        return out

    # ------------------------------------------------------------------ #
    def test_token_bytes_add_up_to_utf8_bytes(self):
        lengths = E.token_byte_lengths(self.tok)
        self.assertEqual(lengths[self.bos], 0)
        for text in TEXTS:
            ids = self.tok.encode(text, add_special_tokens=False).ids
            self.assertEqual(int(lengths[ids].sum()), len(text.encode("utf-8")), text)

    def test_split_and_document_checks_reject_tampering(self):
        out = self.write_corpus()
        lengths = E.token_byte_lengths(self.tok)
        facts = E.verify_italian_split(out, "dev")
        tokens = np.fromfile(facts["path"], dtype=np.uint16)
        self.assertEqual(E.check_document_bytes(tokens, facts["index"], lengths), 3 * 60)

        lines = facts["index"].read_text().splitlines()
        wrong = json.loads(lines[5])
        wrong["utf8_bytes"] += 1
        lines[5] = json.dumps(wrong)
        bad_index = self.root / "bad_index.jsonl"
        bad_index.write_text("\n".join(lines) + "\n")
        with self.assertRaisesRegex(ValueError, "different byte count"):
            E.check_document_bytes(tokens, bad_index, lengths)

        changed = tokens.copy()
        changed[10] = (changed[10] + 1) % 32768
        changed.tofile(facts["path"])
        with self.assertRaisesRegex(ValueError, "does not match data.sha256"):
            E.verify_italian_split(out, "dev")

        meta = json.loads((out / "metadata.json").read_text())
        meta["kind"] = "something_else"
        (out / "metadata.json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "not a Track F Italian corpus"):
            E.verify_italian_split(out, "dev")

    def test_loss_equals_mean_over_all_windows_and_bits_per_byte_is_exact(self):
        model = tiny_model()
        rng = np.random.default_rng(0)
        tokens = rng.integers(0, 32, size=8 * 5 + 3).astype(np.uint16)  # 5 windows + 2-token tail
        path = self.root / "stream.bin"
        tokens.tofile(path)
        byte_lengths = np.arange(32) % 4  # includes zero-byte "special" ids
        with torch.no_grad():
            per_window = [model(torch.from_numpy(tokens[w * 8:(w + 1) * 8].astype(np.int64))[None],
                                torch.from_numpy(tokens[w * 8 + 1:(w + 1) * 8 + 1].astype(np.int64))[None]).item()
                          for w in range(5)]
        expected = sum(per_window) / 5
        expected_bytes = int(byte_lengths[tokens[1:41].astype(np.int64)].sum())
        for batch_size in (1, 2, 5):
            with self.subTest(batch_size=batch_size):
                r = E.score_stream(model, path, tokens.size, byte_lengths, torch.device("cpu"),
                                   torch.float32, batch_size, seq_len=8)
                self.assertAlmostEqual(r["loss"], expected, places=5)
                self.assertEqual((r["windows"], r["scored_tokens"], r["unscored_tail_tokens"]), (5, 40, 2))
                self.assertEqual(r["target_utf8_bytes"], expected_bytes)
                self.assertAlmostEqual(r["bits_per_byte"], expected * 40 / math.log(2) / expected_bytes, places=5)
                self.assertTrue(r["complete"])
        partial = E.score_stream(model, path, tokens.size, byte_lengths, torch.device("cpu"),
                                 torch.float32, 2, max_windows=2, seq_len=8)
        self.assertFalse(partial["complete"])
        self.assertAlmostEqual(partial["loss"], sum(per_window[:2]) / 2, places=5)

    def test_test_split_needs_explicit_flag_before_anything_is_loaded(self):
        with patch.object(E, "load_model", side_effect=AssertionError("must not load")), \
                self.assertRaises(SystemExit):
            E.main(["--checkpoint", "missing.pt", "--data-dir", str(self.root), "--out", "x.json",
                    "--splits", "test"])

    def test_auto_backends_match_hardware(self):
        self.assertEqual(E.choose_backends(torch.device("cpu"), "auto", "auto", "auto"),
                         ("sdpa", "chunked", torch.float32))
        cuda = torch.device("cuda")
        with patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)), \
                patch.object(E.model_module, "_FLASH_ATTN_AVAILABLE", True), \
                patch.object(E.model_module, "_LIGER_AVAILABLE", True):
            self.assertEqual(E.choose_backends(cuda, "auto", "auto", "auto"), ("sdpa", "liger", torch.float16))
        with patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)), \
                patch.object(E.model_module, "_FLASH_ATTN_AVAILABLE", True), \
                patch.object(E.model_module, "_LIGER_AVAILABLE", False):
            self.assertEqual(E.choose_backends(cuda, "auto", "auto", "auto"), ("flash", "chunked", torch.bfloat16))
        with self.assertRaises(ValueError):
            E.choose_backends(torch.device("cpu"), "auto", "auto", "fp16")


if __name__ == "__main__":
    unittest.main()

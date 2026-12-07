"""Offline checks for scripts/collect_benchmark_texts.py: fake rows shaped like the pinned datasets."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import collect_benchmark_texts as C
import prepare_italian_data as P

SPEC = {spec.name: spec for spec in C.SPECS}

ROWS = {
    "evalita_te": {"id": 7, "entailment": "SI", "text1": "Il gatto dorme.", "text2": "Un animale riposa."},
    "evalita_sa": {"text": "Che bella giornata!"},
    "evalita_wic": {"sentence1": "Ho preso il treno .", "sentence2": "Ha preso freddo ."},
    "evalita_hs": {"full_text": "Testo di un tweet", "hs": 0},
    "evalita_at": {"Question": "Quanto fa 2+2?", "A": "3", "B": "4", "C": "5", "D": "6", "E": "7", "Correct": "B"},
    "evalita_faq": {"question": "Come pago?", "A": "Con bonifico", "B": "In contanti", "C": "Mai", "D": "Boh",
                    "correct_answer": "A"},
    "multiblimp_ita": {"sen": "può prender li il proprietario di il fondo.",
                       "metadata": "{'sent_id': 'tut-428', 'text': \"può prenderli il proprietario del fondo, l'erede.\", "
                                   "'treebank': 'UD_Italian-ISDT/it_isdt-ud-train.conllu'}"},
    "global_piqa_ita": {"prompt": "Per aprire un barattolo", "solution0": "lo scaldo", "solution1": "lo congelo",
                        "label": 0},
    "xcopa_it": {"premise": "L'uomo aprì il rubinetto.", "choice1": "Il bagno si allagò.",
                 "choice2": "L'acqua uscì.", "label": 1},
    "hellaswag_it": {"activity_label": "Cucina", "ctx_a": "Una donna taglia le cipolle.",
                     "ctx_b": "poi [header] le mette in padella [title] Fase due.",
                     "endings": ["vola via.", "le fa  rosolare [step] piano."], "label": "1"},
    "arc_challenge_it": {"id": "Mercury_1", "instruction": "Quale pianeta è più vicino al Sole?",
                         "option_a": "Marte", "option_b": "Mercurio", "option_c": "Giove", "option_d": "Saturno",
                         "option_e": None, "answer": "B"},
}


class CollectBenchmarkTextsTests(unittest.TestCase):
    def text(self, name, row=None):
        return " ".join(C.item_words(SPEC[name], row or ROWS[name]))

    def test_eleven_benchmarks_at_pinned_revisions(self):
        self.assertEqual(set(SPEC), set(ROWS))
        self.assertEqual(len(C.SPECS), 11)
        for spec in C.SPECS:
            self.assertRegex(spec.revision, r"^[0-9a-f]{40}$", spec.name)
        self.assertEqual(SPEC["hellaswag_it"].split, "val")
        self.assertEqual(SPEC["evalita_hs"].split, "test_all")
        self.assertEqual(SPEC["evalita_faq"].split, "test_1")

    def test_input_and_correct_answer_only(self):
        self.assertEqual(self.text("evalita_te"), "il gatto dorme un animale riposa")
        self.assertEqual(self.text("evalita_wic"), "ho preso il treno ha preso freddo")
        self.assertEqual(self.text("evalita_at"), "quanto fa 2 2 4")
        self.assertEqual(self.text("evalita_faq"), "come pago con bonifico")
        self.assertEqual(self.text("global_piqa_ita"), "per aprire un barattolo lo scaldo")
        self.assertEqual(self.text("xcopa_it"), "l uomo aprì il rubinetto l acqua uscì")
        self.assertEqual(self.text("xcopa_it", {**ROWS["xcopa_it"], "label": 0}),
                         "l uomo aprì il rubinetto il bagno si allagò")
        self.assertEqual(self.text("arc_challenge_it"), "quale pianeta è più vicino al sole mercurio")

    def test_hellaswag_uses_the_okapi_preprocessing(self):
        self.assertEqual(C.okapi_preprocess(" Uno [title] due [x] tre  quattro "), "Uno. due tre quattro")
        self.assertEqual(self.text("hellaswag_it"),
                         "cucina una donna taglia le cipolle poi le mette in padella fase due le fa rosolare piano")

    def test_multiblimp_uses_the_original_treebank_sentence(self):
        self.assertEqual(self.text("multiblimp_ita"), "può prenderli il proprietario del fondo l erede")
        as_dict = {**ROWS["multiblimp_ita"], "metadata": {"text": "Del fondo."}}
        self.assertEqual(self.text("multiblimp_ita", as_dict), "del fondo")
        with self.assertRaisesRegex(ValueError, "treebank text"):
            C.treebank_text({"sen": "x", "metadata": "{'sent_id': 'a'}"})

    def test_malformed_answers_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unexpected answer"):
            C.item_words(SPEC["evalita_at"], {**ROWS["evalita_at"], "Correct": "F"})
        with self.assertRaisesRegex(ValueError, "unexpected answer"):
            C.item_words(SPEC["arc_challenge_it"], {**ROWS["arc_challenge_it"], "answer": "1"})

    def test_output_is_read_by_prepare_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "items.jsonl"
            with patch.object(C, "load_rows", lambda spec: [ROWS[spec.name]] * 2), \
                    contextlib.redirect_stdout(io.StringIO()):
                C.main(["--out", str(out)])
                with self.assertRaises(FileExistsError):
                    C.main(["--out", str(out)])
            items = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(items), 22)
            self.assertEqual([i["index"] for i in items if i["benchmark"] == "xcopa_it"], [0, 1])
            te = next(i for i in items if i["benchmark"] == "evalita_te")
            self.assertEqual((te["source_id"], te["words"], te["revision"]),
                             ("7", 6, SPEC["evalita_te"].revision))
            loaded = P.load_benchmark_set(out, 13)
            self.assertEqual(loaded.per_benchmark["arc_challenge_it"], 2)
            hit = loaded.matches(P.normalize_text("Sai? Quale pianeta è più vicino al Sole? Mercurio, credo."))
            self.assertEqual({loaded.items[i]["benchmark"] for i in hit}, {"arc_challenge_it"})


if __name__ == "__main__":
    unittest.main()

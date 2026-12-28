"""Plots of the RTX 3090 sessions (11-12 and 21-22 December 2026) for the presentation and the report.

Reads only the record folders vast/records/rtx3090_20261211 (50B, A, B and their branches) and
vast/records/rtx3090_20261221 (ablation C1, C2), so the plots can be rebuilt from the repository alone. Writes PNG figures to analysis/plots/<lang>/ and the plotted numbers as CSV to
analysis/plots/data/ (the course asks for the data behind every plot).

    python analysis/make_plots.py            # Italian labels (presentation)
    python analysis/make_plots.py --lang en  # English labels (report)
    python analysis/make_plots.py --lang en --slides  # compact versions for the slides

Colours: 50B neutral grey, A slot 1 (blue), B slot 2 (orange) of the reference categorical palette of the dataviz
guidelines; the first three slots are documented as colour-blind safe in every pairing. The ablation figures (6-8)
encode the replay share, an ordered quantity, with one hue from light to dark (blue steps 250 / 400 / 550 / 700 of
the same guidelines, lightest step allowed on a white surface: 250): 0% A, 10% C1, 20% B, 40% C2. Every series is
also named in a legend or a direct label, so colour never carries identity alone. Figures 1-5 are unchanged; the
slide versions (--slides) of figures 6-8 were added after the presentation.
"""

import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "vast" / "records" / "rtx3090_20261211"
REC2 = ROOT / "vast" / "records" / "rtx3090_20261221"  # ablation session: C1 and C2 (and B evaluated again)
OUT = ROOT / "analysis" / "plots"

TOKENS_PER_UPDATE = 163_840
END_UPDATES = {"1B": 6103, "0.5B": 3051, "0.25B": 1525}
DECAY_FROM = {"1B": 4882, "0.5B": 2441, "0.25B": 1220}
WARMUP = 62

GREY, BLUE, ORANGE = "#8c8c8c", "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"50B": GREY, "A": BLUE, "B": ORANGE}
# Ablation figures: replay share as an ordinal blue ramp (0% lightest, 40% darkest).
ABL = [("A", 0), ("C1", 10), ("B", 20), ("C2", 40)]
RAMP = {"A": "#84b9f3", "C1": "#338ced", "B": "#1b64be", "C2": "#0e3d7e"}

# --slides: compact figures for the presentation (text relatively larger, no title or footnote inside the image,
# since the slide has its own); written to analysis/plots/<lang>_slides/.
SLIDES = False
SLIDE_SCALE = 0.68

T = {
    "it": {
        "tokens": "Token di addestramento (miliardi)",
        "it_panel": "Italiano (dev)",
        "en_panel": "Inglese (validation)",
        "it_bpb": "Bit per byte",
        "en_ce": "Loss (CE)",
        "A": "A: solo italiano (0% inglese)",
        "B": "B: 20% inglese (replay)",
        "A_short": "A (0%)",
        "B_short": "B (20%)",
        "50B": "50B (partenza)",
        "branch": "diramazioni 0,25 / 0,5",
        "full": "valutazione completa",
        "decay": "discesa finale del LR",
        "curves_title": "Durante l'addestramento: l'italiano migliora, l'inglese si perde senza replay",
        "curves_note": "Linee: valutazioni rapide ogni 250 aggiornamenti (256 sequenze italiane, 128 inglesi). "
                       "Punti: valutazioni complete agli arrivi 0,25 / 0,5 / 1 miliardo.",
        "trade_title": "Il compromesso: italiano guadagnato contro inglese perso",
        "trade_x": "Italiano dev: bit per byte",
        "trade_y": "Inglese validation: loss (CE)",
        "trade_50b": "50B (partenza): 2,216 bpb, loss 2,800\n(fuori scala, a destra)",
        "trade_note": "Punti dello stesso braccio: 0,25 → 0,5 → 1 miliardo di token. Valutazioni complete.",
        "better": "meglio",
        "enb_title": "Benchmark inglesi: il replay ne salva una parte",
        "enb_y": "Accuratezza",
        "chance": "caso",
        "enb_note": "Modelli a 1 miliardo di token. Barre d'errore: ±1 errore standard. Linea tratteggiata: risposta a caso.",
        "itb_title": "Benchmark italiani: la grammatica migliora molto, i compiti Evalita non migliorano",
        "itb_top": "Lingua e ragionamento",
        "itb_bottom": "Evalita-LLM (compiti di classificazione; media dei 6 prompt)",
        "itb_y": ("Punteggio", "Punteggio"),
        "origin": {"native": "nativo", "machine": "tradotto\n(automatico)", "human": "tradotto\n(da persone)"},
        "itb_note": "Modelli a 1 miliardo di token. Barre d'errore: ±1 errore standard. Linea tratteggiata: risposta "
                    "a caso. Tra parentesi la metrica di ogni benchmark.",
        "train_title": "Loss di addestramento",
        "train_y": "Loss di addestramento (CE)",
        "train_note": "La loss di B contiene anche il 20% di testo inglese: non è confrontabile direttamente con A.",
        "warmup": "fine riscaldamento",
        "abl_name": {"A": "A: 0% inglese", "C1": "C1: 10% inglese", "B": "B: 20% inglese", "C2": "C2: 40% inglese"},
        "abl_trade_title": "Ablation: più inglese nel mix protegge l'inglese e costa un po' di italiano",
        "abl_trade_note": "Modelli a 1 miliardo di token, stessa ricetta: cambia solo la quota di inglese. "
                          "Valutazioni complete; un solo seed. Linee a puntini: da A a B e da A a C2; ogni "
                          "numero è l'inglese guadagnato (CE) per unità di italiano perso (bpb), partendo da A.",
        "abl_curves_title": "Ablation durante l'addestramento: quattro quote di inglese",
        "abl_curves_note": "Linee: valutazioni rapide ogni 250 aggiornamenti (256 sequenze italiane, 128 inglesi). "
                           "Punti: valutazioni complete a 1 miliardo. A e B dalla sessione del 12 dicembre, C1 e C2 "
                           "da quella del 21-22 dicembre.",
        "abl_it_off": "50B: 2,216 (fuori scala)",
        "abl_enb_title": "Ablation, benchmark inglesi: più inglese nel mix, più se ne conserva",
    },
    "en": {
        "tokens": "Training tokens (billions)",
        "it_panel": "Italian (dev)",
        "en_panel": "English (validation)",
        "it_bpb": "Bits per byte",
        "en_ce": "Loss (CE)",
        "A": "A: Italian only (0% English)",
        "B": "B: 20% English (replay)",
        "A_short": "A (0%)",
        "B_short": "B (20%)",
        "50B": "50B (start)",
        "branch": "branches 0.25 / 0.5",
        "full": "full evaluation",
        "decay": "final LR decay",
        "curves_title": "During training: Italian improves, English is lost without replay",
        "curves_note": "Lines: quick evaluations every 250 updates (256 Italian, 128 English sequences). "
                       "Points: full evaluations at the 0.25 / 0.5 / 1B endpoints.",
        "trade_title": "The trade-off: Italian gained against English lost",
        "trade_x": "Italian dev: bits per byte",
        "trade_y": "English validation: loss (CE)",
        "trade_50b": "50B (start): 2.216 bpb, loss 2.800\n(off scale, to the right)",
        "trade_note": "Points of one arm: 0.25 → 0.5 → 1B tokens. Full evaluations.",
        "better": "better",
        "enb_title": "English benchmarks: replay keeps part of them",
        "enb_y": "Accuracy",
        "chance": "chance",
        "enb_note": "Models at 1B tokens. Error bars: ±1 standard error. Dashed line: random guessing.",
        "itb_title": "Italian benchmarks: grammar improves a lot, the Evalita tasks do not improve",
        "itb_top": "Language and reasoning",
        "itb_bottom": "Evalita-LLM (classification tasks; mean over the 6 prompts)",
        "itb_y": ("Score", "Score"),
        "origin": {"native": "native", "machine": "translated\n(machine)", "human": "translated\n(human)"},
        "itb_note": "Models at 1B tokens. Error bars: ±1 standard error. Dashed line: random guessing. "
                    "Each benchmark's metric in brackets.",
        "train_title": "Training loss",
        "train_y": "Training loss (CE)",
        "train_note": "B's loss also contains its 20% of English text: it is not directly comparable with A.",
        "warmup": "end of warmup",
        "abl_name": {"A": "A: 0% English", "C1": "C1: 10% English", "B": "B: 20% English", "C2": "C2: 40% English"},
        "abl_trade_title": "Ablation: more English in the mix keeps more English and costs some Italian",
        "abl_trade_note": "Models at 1B tokens, same recipe: only the English share changes. Full evaluations; "
                          "a single seed. Dotted: from A to B and from A to C2; each number is the English "
                          "gained (CE) per unit of Italian lost (bpb), starting from A.",
        "abl_curves_title": "Ablation during training: four English shares",
        "abl_curves_note": "Lines: quick evaluations every 250 updates (256 Italian, 128 English sequences). "
                           "Points: full evaluations at 1B. A and B from the session of 12 December, C1 and C2 "
                           "from the session of 21-22 December.",
        "abl_it_off": "50B: 2.216 (off scale)",
        "abl_enb_title": "Ablation, English benchmarks: more English in the mix, more of it is kept",
    },
}


def rec(name):
    """Record folder of a run or model: C1 and C2 come from the ablation session, everything else from December."""
    return REC2 if name in ("C1", "C2") else REC


def read_metrics(run):
    folder = rec(run) / "runs" / run
    path = folder / "metrics.jsonl"
    opener = open
    if not path.exists():
        path, opener = folder / "metrics.jsonl.gz", gzip.open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f]


def quick_evals(run):
    rows = {}
    for d in read_metrics(run):
        if d["event"] in ("evaluation", "complete") and "italian_bpb" in d:
            rows[d["step"]] = (d["step"], d["step"] * TOKENS_PER_UPDATE, d["italian_bpb"], d["english_loss"])
    return [rows[k] for k in sorted(rows)]


def train_losses(run):
    return [(d["step"], d["tokens"], d["loss"]) for d in read_metrics(run) if d["event"] == "train"]


def load(path):
    return json.loads(Path(path).read_text())


def full_eval(model):
    e = rec(model) / "evals" / model
    return load(e / "it_dev.json")["italian"]["dev"]["bits_per_byte"], load(e / "en_val.json")["loss"]


EN_BENCH = [("hellaswag", "acc_norm", "HellaSwag"), ("piqa", "acc", "PIQA"),
            ("arc_easy", "acc", "ARC-Easy"), ("arc_challenge", "acc_norm", "ARC-Challenge")]
EN_CHANCE = {"hellaswag": 0.25, "piqa": 0.5, "arc_easy": 0.25, "arc_challenge": 0.25}


def en_bench(model):
    r = load(rec(model) / "evals" / model / "en_bench.json")["results"]
    return {k: (r[k][f"{m},none"], r[k][f"{m}_stderr,none"]) for k, m, _ in EN_BENCH}


# Origin of each Italian benchmark: native Italian text, or translated from English (by machine or by people).
IT_ORIGIN = {"multiblimp_ita": "native", "hellaswag_it": "machine", "arc_challenge_it": "machine",
             "xcopa_it": "human", "global_piqa_ita": "native", "evalita_te": "native", "evalita_sa": "native",
             "evalita_wic": "native", "evalita_hs": "native", "evalita_at": "native", "evalita_faq": "native"}

IT_BENCH = [("multiblimp_ita", "MultiBLiMP (acc)"), ("hellaswag_it", "HellaSwag-it (acc_norm)"),
            ("arc_challenge_it", "ARC-it (acc_norm)"), ("xcopa_it", "XCOPA-it (acc)"),
            ("global_piqa_ita", "Global PIQA-it (acc)"), ("evalita_te", "Evalita TE (acc)"),
            ("evalita_sa", "Evalita SA (F1)"), ("evalita_wic", "Evalita WiC (F1)"),
            ("evalita_hs", "Evalita HS (F1)"), ("evalita_at", "Evalita AT (acc)"),
            ("evalita_faq", "Evalita FAQ (acc)")]


def it_bench(model):
    b = load(rec(model) / "evals" / model / "it_bench" / "summary.json")["benchmarks"]
    out = {}
    for k, _ in IT_BENCH:
        m = b[k]["main"]
        value = m.get("mean_over_prompts", m.get("value"))
        err = m.get("mean_stderr", m.get("stderr"))
        out[k] = (value, err, m["chance"])
    return out


def write_csv(name, header, rows):
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    with open(OUT / "data" / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def style(ax, lang):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=10)
    if lang == "it":
        comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
        ax.xaxis.set_major_formatter(comma)
        ax.yaxis.set_major_formatter(comma)


def subplots(*args, figsize, scale=None):
    k = (scale or SLIDE_SCALE) if SLIDES else 1.0
    return plt.subplots(*args, figsize=(figsize[0] * k, figsize[1] * k))


def suptitle(fig, text, **kw):
    if not SLIDES:
        fig.suptitle(text, **kw)


def note(fig, text):
    if SLIDES:
        return
    fig.text(0.01, 0.01, text, fontsize=9, color=INK2, ha="left", va="bottom", wrap=True)


def save(fig, lang, name):
    folder = OUT / (f"{lang}_slides" if SLIDES else lang)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / name, dpi=200, facecolor="white")
    plt.close(fig)


def fmt(v, lang, digits=3):
    s = f"{v:.{digits}f}"
    return s.replace(".", ",") if lang == "it" else s


def fig_curves(lang, t):
    fig, axes = subplots(1, 2, figsize=(13, 5.2))
    keys = [("it_bpb", 2), ("en_ce", 3)]
    full_50b = full_eval("50B")
    for ax, (ylabel, col) in zip(axes, keys):
        style(ax, lang)
        ax.axvspan(DECAY_FROM["1B"] * TOKENS_PER_UPDATE / 1e9, END_UPDATES["1B"] * TOKENS_PER_UPDATE / 1e9,
                   color="#f3f3f3", zorder=0, label=t["decay"])
        ref = full_50b[0] if col == 2 else full_50b[1]
        ax.axhline(ref, color=GREY, linestyle="--", linewidth=1.5, label=t["50B"])
        for arm in ("A", "B"):
            rows = quick_evals(arm)
            ax.plot([r[1] / 1e9 for r in rows], [r[col] for r in rows], color=COLOR[arm], linewidth=2,
                    label=t[arm])
            for size in ("0.25B", "0.5B"):
                br = quick_evals(f"{arm}_{size}")
                start = DECAY_FROM[size]
                base = [r for r in rows if r[0] <= start][-1]
                xs = [base[1] / 1e9] + [r[1] / 1e9 for r in br]
                ys = [base[col]] + [r[col] for r in br]
                ax.plot(xs, ys, color=COLOR[arm], linewidth=1.5, linestyle=(0, (4, 2)),
                        label=t["branch"] if (arm == "A" and size == "0.25B") else None)
            for size, model in (("0.25B", f"{arm}_0.25B"), ("0.5B", f"{arm}_0.5B"), ("1B", arm)):
                x = END_UPDATES[size] * TOKENS_PER_UPDATE / 1e9
                y = full_eval(model)[0 if col == 2 else 1]
                ax.plot(x, y, marker="o", markersize=8, color=COLOR[arm], markeredgecolor="white",
                        markeredgewidth=2, zorder=5, label=t["full"] if (arm == "A" and size == "1B") else None)
            end = full_eval(arm)[0 if col == 2 else 1]
            ax.annotate(fmt(end, lang), (1.0, end), xytext=(8, -7 if arm == "A" else 7), textcoords="offset points",
                        va="center", fontsize=10, color=INK)
        ax.set_xlabel(t["tokens"], color=INK, fontsize=11)
        ax.set_ylabel(t[ylabel], color=INK, fontsize=11)
        ax.set_xlim(-0.02, 1.1)
    axes[0].set_title(t["it_panel"], color=INK, fontsize=12, loc="left")
    axes[1].set_title(t["en_panel"], color=INK, fontsize=12, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [t["50B"], t["A"], t["B"], t["branch"], t["full"], t["decay"]]
    pairs = dict(zip(labels, handles))
    labels = [lab for lab in order if lab in pairs]
    handles = [pairs[lab] for lab in labels]
    fig.legend(handles, labels, loc="upper center", ncol=3 if SLIDES else 6, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, 1.0 if SLIDES else 0.93), labelcolor=INK)
    suptitle(fig, t["curves_title"], fontsize=14, color=INK, x=0.01, ha="left", y=0.99)
    note(fig, t["curves_note"])
    fig.tight_layout(rect=(0, 0, 1, 0.82) if SLIDES else (0, 0.04, 1, 0.88))
    save(fig, lang, "1_curve_italiano_inglese.png")


def fig_tradeoff(lang, t):
    fig, ax = subplots(figsize=(8.5, 6), scale=0.8)
    style(ax, lang)
    b50 = full_eval("50B")
    ax.axhline(b50[1], color=GREY, linestyle="--", linewidth=1.5)
    for arm in ("A", "B"):
        pts = [full_eval(m) for m in (f"{arm}_0.25B", f"{arm}_0.5B", arm)]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLOR[arm], linewidth=2, marker="o", markersize=9,
                markeredgecolor="white", markeredgewidth=2, label=t[arm])
        for p, lab in zip(pts, ("0,25" if lang == "it" else "0.25", "0,5" if lang == "it" else "0.5", "1")):
            ax.annotate(lab, p, xytext=(0, 10), textcoords="offset points", ha="center", fontsize=10, color=INK)
    ax.set_xlim(1.0, 1.16)
    ax.set_ylim(2.6, 4.7)
    ax.annotate(t["trade_50b"], (1.16, b50[1]), xytext=(1.158, b50[1] + 0.12), ha="right", va="bottom",
                fontsize=9.5, color=INK2, arrowprops=dict(arrowstyle="->", color=GREY))
    ax.annotate(t["better"], xy=(1.005, 2.68), xytext=(1.035, 2.95), fontsize=10, color=INK2,
                arrowprops=dict(arrowstyle="->", color=INK2))
    ax.set_xlabel(t["trade_x"], color=INK, fontsize=11)
    ax.set_ylabel(t["trade_y"], color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=10, loc="center right", labelcolor=INK)
    suptitle(fig, t["trade_title"], fontsize=14, color=INK, x=0.01, ha="left")
    note(fig, t["trade_note"])
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, lang, "2_compromesso.png")


def fig_en_bench(lang, t):
    models = ["50B", "A", "B"]
    data = {m: en_bench(m) for m in models}
    fig, ax = subplots(figsize=(10, 5.5), scale=0.85)
    style(ax, lang)
    width = 0.26
    for i, (k, _, name) in enumerate(EN_BENCH):
        for j, m in enumerate(models):
            v, e = data[m][k]
            x = i + (j - 1) * (width + 0.02)
            ax.bar(x, v, width, color=COLOR[m], yerr=e, error_kw=dict(ecolor=INK2, lw=1, capsize=3),
                   label=(t["50B"] if m == "50B" else t[m]) if i == 0 else None)
            ax.text(x, v + e + 0.01, fmt(v, lang), ha="center", va="bottom", fontsize=8.5, color=INK)
        c = EN_CHANCE[k]
        ax.plot([i - 0.45, i + 0.45], [c, c], color=INK, linestyle="--", linewidth=1,
                label=t["chance"] if i == 0 else None)
    ax.set_xticks(range(len(EN_BENCH)), [n for _, _, n in EN_BENCH], color=INK, fontsize=11)
    ax.set_ylabel(t["enb_y"], color=INK, fontsize=11)
    ax.set_ylim(0, 0.8)
    if SLIDES:
        fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=10, ncol=2, loc="upper center",
                   bbox_to_anchor=(0.5, 1.0), labelcolor=INK)
    else:
        ax.legend(frameon=False, fontsize=10, ncol=4, loc="upper left", labelcolor=INK)
    suptitle(fig, t["enb_title"], fontsize=14, color=INK, x=0.01, ha="left")
    note(fig, t["enb_note"])
    fig.tight_layout(rect=(0, 0, 1, 0.86) if SLIDES else (0, 0.04, 1, 0.97))
    save(fig, lang, "3_benchmark_inglesi.png")


def fig_it_bench(lang, t):
    models = ["50B", "A", "B"]
    data = {m: it_bench(m) for m in models}
    groups = [(t["itb_top"], IT_BENCH[:5], 1.0, t["itb_y"][0]), (t["itb_bottom"], IT_BENCH[5:], 0.8, t["itb_y"][1])]
    fig, axes = subplots(2, 1, figsize=(11, 9.5), scale=0.8)
    width = 0.26
    for ax, (subtitle, items, ymax, ylabel) in zip(axes, groups):
        style(ax, lang)
        for i, (k, _) in enumerate(items):
            for j, m in enumerate(models):
                v, e, _ = data[m][k]
                x = i + (j - 1) * (width + 0.02)
                ax.bar(x, v, width, color=COLOR[m], yerr=e, error_kw=dict(ecolor=INK2, lw=1, capsize=3),
                       label=(t["50B"] if m == "50B" else t[m]) if i == 0 else None)
                ax.text(x, v + e + 0.01, fmt(v, lang, 2), ha="center", va="bottom", fontsize=8.5, color=INK)
            c = data["50B"][k][2]
            ax.plot([i - 0.45, i + 0.45], [c, c], color=INK, linestyle="--", linewidth=1,
                    label=t["chance"] if i == 0 else None)
        ax.set_xticks(range(len(items)), [name.replace(" (", "\n(") + "\n" + t["origin"][IT_ORIGIN[k]]
                                          for k, name in items], color=INK, fontsize=10)
        ax.set_ylim(0, ymax)
        ax.set_ylabel(ylabel, color=INK, fontsize=11)
        ax.set_title(subtitle, color=INK, fontsize=12, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2 if SLIDES else 4, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 1.0 if SLIDES else 0.95),
               labelcolor=INK)
    suptitle(fig, t["itb_title"], fontsize=14, color=INK, x=0.01, ha="left", y=0.99)
    note(fig, t["itb_note"])
    fig.tight_layout(rect=(0, 0, 1, 0.91) if SLIDES else (0, 0.03, 1, 0.92), h_pad=2.5)
    save(fig, lang, "4_benchmark_italiani.png")


def fig_train(lang, t):
    fig, ax = subplots(figsize=(10, 5))
    style(ax, lang)
    ax.axvspan(DECAY_FROM["1B"] * TOKENS_PER_UPDATE / 1e9, END_UPDATES["1B"] * TOKENS_PER_UPDATE / 1e9,
               color="#f3f3f3", zorder=0, label=t["decay"])
    ax.axvline(WARMUP * TOKENS_PER_UPDATE / 1e9, color=INK2, linestyle=":", linewidth=1, label=t["warmup"])
    for arm in ("A", "B"):
        rows = train_losses(arm)
        ax.plot([r[1] / 1e9 for r in rows], [r[2] for r in rows], color=COLOR[arm], linewidth=1.5, label=t[arm])
    ax.set_xlabel(t["tokens"], color=INK, fontsize=11)
    ax.set_ylabel(t["train_y"], color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=10, labelcolor=INK)
    suptitle(fig, t["train_title"], fontsize=14, color=INK, x=0.01, ha="left")
    note(fig, t["train_note"])
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, lang, "5_loss_addestramento.png")


def fig_abl_tradeoff(lang, t):
    # Full size also on slides: this figure carries more labels than figure 2, and they collide when shrunk.
    fig, ax = subplots(figsize=(8.5, 6), scale=1.0)
    style(ax, lang)
    b50 = full_eval("50B")
    ax.axhline(b50[1], color=GREY, linestyle="--", linewidth=1.5)
    pts = [full_eval(m) for m, _ in ABL]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=INK2, linewidth=1.5, zorder=2)
    offsets = {"A": (10, 0, "left"), "C1": (-12, 0, "right"), "B": (6, 20, "left"), "C2": (6, 20, "left")}
    for (m, _), p in zip(ABL, pts):
        ax.plot(*p, marker="o", markersize=11, color=RAMP[m], markeredgecolor="white", markeredgewidth=2, zorder=5)
        dx, dy, ha = offsets[m]
        ax.annotate(f"{t['abl_name'][m]}\n{fmt(p[0], lang, 4)} bpb · {fmt(p[1], lang, 3)}", p, xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="center", fontsize=9.5, color=INK)
    a = pts[0]
    for m, frac, dx, ha in (("C1", 0.50, -8, "right"), ("B", 0.66, 8, "left"), ("C2", 0.70, 8, "left")):
        q = full_eval(m)
        if m != "C1":  # A -> C1 is already the first piece of the solid line
            ax.plot([a[0], q[0]], [a[1], q[1]], color=INK2, linewidth=1.2, linestyle=":", zorder=1)
        ratio = (a[1] - q[1]) / (q[0] - a[0])
        at = (a[0] + frac * (q[0] - a[0]), a[1] + frac * (q[1] - a[1]))
        ax.annotate(f"A → {m}: ≈{ratio:.0f}", at, xytext=(dx, 0), textcoords="offset points", ha=ha,
                    va="center", fontsize=9.5, color=INK2)
    ax.set_xlim(1.015, 1.10)
    ax.set_ylim(2.6, 4.7)
    ax.annotate(t["trade_50b"], (1.10, b50[1]), xytext=(1.096, b50[1] - 0.06), ha="right", va="top",
                fontsize=9.5, color=INK2, arrowprops=dict(arrowstyle="->", color=GREY))
    ax.set_xlabel(t["trade_x"], color=INK, fontsize=11)
    ax.set_ylabel(t["trade_y"], color=INK, fontsize=11)
    suptitle(fig, t["abl_trade_title"], fontsize=13, color=INK, x=0.01, ha="left")
    note(fig, t["abl_trade_note"])
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, lang, "6_ablation_compromesso.png")


def fig_abl_curves(lang, t):
    fig, axes = subplots(1, 2, figsize=(13, 5.2))
    full_50b = full_eval("50B")
    for ax, col in zip(axes, (2, 3)):
        style(ax, lang)
        ax.axvspan(DECAY_FROM["1B"] * TOKENS_PER_UPDATE / 1e9, END_UPDATES["1B"] * TOKENS_PER_UPDATE / 1e9,
                   color="#f3f3f3", zorder=0, label=t["decay"])
        if col == 3:
            ax.axhline(full_50b[1], color=GREY, linestyle="--", linewidth=1.5, label=t["50B"])
        for m, _ in ABL:
            rows = [r for r in quick_evals(m) if r[0] > 0]
            ax.plot([r[1] / 1e9 for r in rows], [r[col] for r in rows], color=RAMP[m], linewidth=2,
                    label=t["abl_name"][m])
            y = full_eval(m)[0 if col == 2 else 1]
            ax.plot(1.0, y, marker="o", markersize=8, color=RAMP[m], markeredgecolor="white", markeredgewidth=2,
                    zorder=5)
            if col == 3:
                # On the smaller slide figure the end values of C1, B and C2 are too close: spread them a little.
                dy = {"C1": 5, "B": 0, "C2": -5}.get(m, 0) if SLIDES else 0
                ax.annotate(f"{m} {fmt(y, lang)}", (1.0, y), xytext=(8, dy), textcoords="offset points",
                            va="center", fontsize=9.5, color=INK)
        ax.set_xlabel(t["tokens"], color=INK, fontsize=11)
        ax.set_ylabel(t["it_bpb" if col == 2 else "en_ce"], color=INK, fontsize=11)
        ax.set_xlim(-0.02, 1.14)
    axes[0].set_ylim(1.0, 1.3)
    axes[0].text(0.99, 0.97, t["abl_it_off"], transform=axes[0].transAxes, ha="right", va="top", fontsize=9.5,
                 color=INK2)
    axes[0].set_title(t["it_panel"], color=INK, fontsize=12, loc="left")
    axes[1].set_title(t["en_panel"], color=INK, fontsize=12, loc="left")
    handles, labels = axes[1].get_legend_handles_labels()
    order = [t["50B"]] + [t["abl_name"][m] for m, _ in ABL] + [t["decay"]]
    pairs = dict(zip(labels, handles))
    fig.legend([pairs[lab] for lab in order], order, loc="upper center", ncol=3 if SLIDES else 6, frameon=False,
               fontsize=9.5, bbox_to_anchor=(0.5, 1.0 if SLIDES else 0.93), labelcolor=INK)
    suptitle(fig, t["abl_curves_title"], fontsize=14, color=INK, x=0.01, ha="left", y=0.99)
    note(fig, t["abl_curves_note"])
    fig.tight_layout(rect=(0, 0, 1, 0.82) if SLIDES else (0, 0.04, 1, 0.88))
    save(fig, lang, "7_ablation_curve.png")


def fig_abl_en_bench(lang, t):
    models = ["50B"] + [m for m, _ in ABL]
    colors = {"50B": GREY, **RAMP}
    names = {"50B": t["50B"], **t["abl_name"]}
    data = {m: en_bench(m) for m in models}
    fig, ax = subplots(figsize=(11, 5.5), scale=0.85)
    style(ax, lang)
    width = 0.16
    for i, (k, _, name) in enumerate(EN_BENCH):
        for j, m in enumerate(models):
            v, e = data[m][k]
            x = i + (j - 2) * (width + 0.01)
            ax.bar(x, v, width, color=colors[m], yerr=e, error_kw=dict(ecolor=INK2, lw=1, capsize=2),
                   label=names[m] if i == 0 else None)
            ax.text(x, v + e + 0.01, fmt(v, lang, 2), ha="center", va="bottom", fontsize=7.5, color=INK)
        c = EN_CHANCE[k]
        ax.plot([i - 0.47, i + 0.47], [c, c], color=INK, linestyle="--", linewidth=1,
                label=t["chance"] if i == 0 else None)
    ax.set_xticks(range(len(EN_BENCH)), [n for _, _, n in EN_BENCH], color=INK, fontsize=11)
    ax.set_ylabel(t["enb_y"], color=INK, fontsize=11)
    ax.set_ylim(0, 0.9)
    if SLIDES:
        fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=10, ncol=3, loc="upper center",
                   bbox_to_anchor=(0.5, 1.0), labelcolor=INK)
    else:
        ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="upper left", labelcolor=INK)
    suptitle(fig, t["abl_enb_title"], fontsize=14, color=INK, x=0.01, ha="left")
    note(fig, t["enb_note"])
    fig.tight_layout(rect=(0, 0, 1, 0.84) if SLIDES else (0, 0.04, 1, 0.97))
    save(fig, lang, "8_ablation_benchmark_inglesi.png")


def write_data():
    rows = []
    for run in ("A", "A_0.25B", "A_0.5B", "B", "B_0.25B", "B_0.5B", "C1", "C2"):
        rows += [(run, s, tok, f"{bpb:.6f}", f"{ce:.6f}") for s, tok, bpb, ce in quick_evals(run)]
    write_csv("quick_evals.csv", ["run", "update", "tokens", "italian_dev_bpb_256seq", "english_ce_128seq"], rows)
    rows = []
    for run in ("A", "B", "C1", "C2"):
        rows += [(run, s, tok, f"{loss:.6f}") for s, tok, loss in train_losses(run)]
    write_csv("train_loss.csv", ["run", "update", "tokens", "train_loss"], rows)
    tokens = {"50B": 0, "A_0.25B": END_UPDATES["0.25B"], "A_0.5B": END_UPDATES["0.5B"], "A": END_UPDATES["1B"],
              "B_0.25B": END_UPDATES["0.25B"], "B_0.5B": END_UPDATES["0.5B"], "B": END_UPDATES["1B"],
              "C1": END_UPDATES["1B"], "C2": END_UPDATES["1B"]}
    write_csv("full_evals.csv", ["model", "adaptation_tokens", "italian_dev_bpb", "english_val_ce"],
              [(m, u * TOKENS_PER_UPDATE, f"{full_eval(m)[0]:.6f}", f"{full_eval(m)[1]:.6f}")
               for m, u in tokens.items()])
    rows = []
    for m in ("50B", "A", "B", "C1", "C2"):
        d = en_bench(m)
        rows += [(m, k, metric, f"{d[k][0]:.6f}", f"{d[k][1]:.6f}", EN_CHANCE[k]) for k, metric, _ in EN_BENCH]
    write_csv("english_benchmarks.csv", ["model", "task", "metric", "value", "stderr", "chance"], rows)
    rows = []
    for m in ("50B", "A", "B", "C1", "C2"):
        d = it_bench(m)
        rows += [(m, k, name, f"{d[k][0]:.6f}", f"{d[k][1]:.6f}", f"{d[k][2]:.6f}") for k, name in IT_BENCH]
    write_csv("italian_benchmarks.csv", ["model", "benchmark", "label", "value", "stderr", "chance"], rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lang", choices=("it", "en"), default="it")
    p.add_argument("--slides", action="store_true", help="compact figures for the presentation")
    args = p.parse_args()
    lang = args.lang
    global SLIDES
    SLIDES = args.slides
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    t = T[lang]
    write_data()
    fig_curves(lang, t)
    fig_tradeoff(lang, t)
    fig_en_bench(lang, t)
    fig_it_bench(lang, t)
    fig_train(lang, t)
    # The ablation came after the presentation; its figures follow the same layout rules as figures 1-3.
    fig_abl_tradeoff(lang, t)
    fig_abl_curves(lang, t)
    fig_abl_en_bench(lang, t)
    print(OUT / (f"{lang}_slides" if SLIDES else lang))


if __name__ == "__main__":
    main()

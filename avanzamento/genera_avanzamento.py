"""Genera "Avanzamento step_by_step.pdf" sulla Scrivania.

Diario dei passi del progetto MiniPLE Track F. Si aggiorna modificando il contenuto qui sotto
(una sezione per passo, piu' la tabella "Mappa dei passi" e il registro in fondo) e rilanciando:
    python genera_avanzamento.py ["~/Desktop/Avanzamento step_by_step.pdf"]
Richiede reportlab (pip install reportlab).
"""
from pathlib import Path
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "~/Desktop/Avanzamento step_by_step.pdf").expanduser()
AGGIORNATO = "28 dicembre 2026"

pdfmetrics.registerFont(TTFont("Body", "/Library/Fonts/Arial Unicode.ttf"))
pdfmetrics.registerFont(TTFont("Body-Bold", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"))
pdfmetrics.registerFont(TTFont("Body-Italic", "/System/Library/Fonts/Supplemental/Arial Italic.ttf"))
pdfmetrics.registerFont(TTFont("Body-BoldItalic", "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf"))
registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-BoldItalic")

NAVY = colors.HexColor("#1f2d3d")
TEAL = colors.HexColor("#0f7f7a")
LIGHT = colors.HexColor("#e8f3f2")
GREY = colors.HexColor("#6b7680")
RULE = colors.HexColor("#c9d6d5")

title = ParagraphStyle("t", fontName="Body-Bold", fontSize=22, leading=27, textColor=NAVY, spaceAfter=2)
subtitle = ParagraphStyle("st", fontName="Body", fontSize=12, leading=16, textColor=TEAL, spaceAfter=14)
h1 = ParagraphStyle("h1", fontName="Body-Bold", fontSize=15, leading=19, textColor=NAVY, spaceBefore=10, spaceAfter=6)
h2 = ParagraphStyle("h2", fontName="Body-Bold", fontSize=11.5, leading=15, textColor=TEAL, spaceBefore=8, spaceAfter=4)
body = ParagraphStyle("b", fontName="Body", fontSize=10, leading=14.2, alignment=TA_LEFT, spaceAfter=5)
note = ParagraphStyle("n", parent=body, fontName="Body-Italic", textColor=GREY, fontSize=9.3, leading=13)
cell = ParagraphStyle("c", fontName="Body", fontSize=8.9, leading=11.6)
cell_head = ParagraphStyle("ch", parent=cell, fontName="Body-Bold", textColor=colors.white)
cell_num = ParagraphStyle("cn", parent=cell, alignment=2)
callout = ParagraphStyle("co", parent=body, fontSize=9.6, leading=13.4, spaceAfter=0)


def T(*pieces):
    """Token pieces in monospace, separated by thin bars."""
    return ' <font color="#0f7f7a">|</font> '.join(f'<font face="Courier">{p}</font>' for p in pieces)


def P(text, style=body):
    return Paragraph(text, style)


def bullets(items):
    return ListFlowable([ListItem(P(i), leftIndent=12, value="circle") for i in items], bulletType="bullet",
                        start="•", leftIndent=14, bulletColor=TEAL, bulletFontSize=9, spaceAfter=4)


def numbered(items):
    return ListFlowable([ListItem(P(i), leftIndent=14) for i in items], bulletType="1", leftIndent=16,
                        bulletFontName="Body-Bold", bulletColor=TEAL, bulletFontSize=9.5, spaceAfter=4)


def table(rows, widths, numeric_cols=(), pad=4):
    data = [[P(c, cell_head) for c in rows[0]]]
    for r in rows[1:]:
        data.append([P(c, cell_num if j in numeric_cols else cell) for j, c in enumerate(r)])
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), pad), ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def box(text):
    t = Table([[P(text, callout)]], colWidths=[170 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("LINEBEFORE", (0, 0), (0, -1), 3, TEAL),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Body", 8)
    canvas.setFillColor(GREY)
    canvas.drawString(20 * mm, 12 * mm, f"MiniPLE Challenge — Track F · Avanzamento step by step · aggiornato al {AGGIORNATO}")
    canvas.drawRightString(190 * mm, 12 * mm, str(doc.page))
    canvas.restoreState()


FATTO, PROSSIMO, DA_FARE = "<b>Completato</b>", "<b>Prossimo</b>", "Da fare"
s = []

# ============================================================================================= #
# PAGINA 1: RIEPILOGO
s += [P("Avanzamento step by step", title),
      P("MiniPLE Challenge — Track F: un modello che parla italiano", subtitle),
      box("<b>In breve</b><br/>"
          "• <b>Obiettivo:</b> far imparare l'italiano al modello inglese 50B della challenge senza fargli "
          "dimenticare l'inglese. L'unica cosa che facciamo variare è la quota di inglese rimescolata "
          "nell'addestramento (il <i>replay</i>).<br/>"
          "• <b>Fatto (passi 0–6):</b> dal corpus italiano alle run finali sulla RTX 3090.<br/>"
          "• <b>Punto di partenza:</b> il 50B ha loss 4,22 in italiano e 2,80 in inglese (più bassa è meglio).<br/>"
          "• <b>Pilota:</b> l'italiano migliora di un terzo, l'inglese peggiora di più con learning rate "
          "alti. Scelto <b>1×</b>.<br/>"
          "• <b>12 dicembre:</b> A (0%) e B (20%) fatti sulla RTX 3090 fino a 1 miliardo di token, 3,54 dollari. "
          "<b>Previsione confermata.</b><br/>"
          "• <b>13–22 dicembre:</b> grafici, analisi, presentazione (21/12), ablation 10% e 40% fatta (22/12, 5,04 "
          "dollari; totale 8,59 su 9).<br/>"
          "• <b>28 dicembre:</b> ablation analizzata nel gruppo; grafici, analisi, README e <i>result.json</i> nella "
          "repo. Ora repo pubblica su GitHub e report (29/12)."),
      Spacer(1, 8),
      P("Regole di lavoro concordate", h2),
      bullets([
          "<b>I numeri da consegnare si misurano solo sulla RTX 3090 a noleggio.</b> Le prove su altre schede "
          "(Kaggle, Mac) sono ammesse dalle regole, ma vanno annotate con scheda e impostazioni e tenute "
          "separate dai risultati finali. <b>Il professore ha confermato</b> che le prove sulla T4 vanno bene, "
          "purché i risultati finali siano fatti su una 3090.",
          "<b>La versione di riferimento del codice è quella sul Mac.</b> Kaggle ne riceve una copia; ogni "
          "modifica si fa prima in locale.",
          "<b>La parte di test dei dati si usa una sola volta</b>, alla fine. Durante il lavoro si usa il dev.",
          "<b>Ogni modifica alla repo e ogni esecuzione partono solo dopo un sì del gruppo.</b>",
          "Le credenziali (token di Kaggle) non si scrivono mai in file, log o report.",
          "<b>Ogni scelta va tracciata</b> (nella proposta e in questo documento) e per ogni esecuzione "
          "dev'essere possibile ritrovare il codice e il contesto esatti di quel momento.",
      ]),
      P("Il progetto in breve", h2),
      P("La challenge fornisce il modello <b>50B</b>: circa 146 milioni di parametri, addestrato su 50 "
        "miliardi di token di inglese. Lo facciamo continuare ad addestrarsi su testo italiano (<i>continued "
        "pretraining</i>). Il rischio è che dimentichi l'inglese. Il rimedio che studiamo è il replay: "
        "mescolare un po' di inglese all'italiano. Confrontiamo 0% e 20% di inglese, a parità di tutto il resto. Il termine di confronto è il 50B originale. Il tokenizer, che "
        "spezza il testo in token, è quello del corso: la traccia chiede di usarlo per primo. Cambiarlo è "
        "permesso solo come esperimento avanzato a parte, che non facciamo."),
      P("Mappa dei passi", h2),
      table([["#", "Passo", "Stato"],
             ["0", "Ambiente di prova su Kaggle", FATTO],
             ["1", "Corpus italiano (train 3 miliardi di token, dev e test separati)", FATTO],
             ["2", "Punto di partenza del 50B: loss italiana, loss inglese, 4 benchmark inglesi",
              FATTO + " (su Kaggle)"],
             ["3", "Codice di adattamento (50B, optimizer nuovo, dati, learning rate)",
              FATTO + " (provato su Kaggle)"],
             ["4", "Pilota corto su Kaggle: scelta del learning rate", FATTO + " (scelto 1×)"],
             ["5", "Benchmark italiani (scelta, script, prova su Kaggle)", FATTO],
             ["6", "Esecuzioni finali sulla RTX 3090 (replay 0% / 20%, fino a 1 miliardo di token)", FATTO],
             ["7", "Grafici, analisi, presentazione, ablation fatti; ora report e consegna", "<b>In corso</b>"]],
            [10, 110, 50], pad=3),  # celle più strette: la mappa deve stare tutta in pagina 1
      PageBreak()]

# ============================================================================================= #
s += [P("Decisioni prese e perché", h1),
      table([["Decisione", "Perché"],
             ["<b>Corpus FineWeb2</b>, parte italiana, a una versione fissata",
              "Confrontato con Clean mC4: col nostro tokenizer rendono uguale, ma FineWeb2 è più recente (fino "
              "al 2024) e ha una parte di test ufficiale da cui ricavare dev e test. La versione fissata rende "
              "il lavoro ripetibile da chiunque. Misure e script nella scheda kaggle/runs/source_choice_v1/."],
             ["<b>3 miliardi di token</b> di train",
              "Il tokenizer è fatto per l'inglese e spezza l'italiano in molti pezzi (circa 2,75 byte per "
              "token contro 4,67 dell'inglese), quindi 1 miliardo sarebbe poco testo. Con 3 miliardi possiamo misurare "
              "una curva: fermarci a 0,5 / 1 / 2 / 3 miliardi e vedere quanto italiano si guadagna e quanto "
              "inglese si perde. <b>Aggiornamento 11 dicembre:</b> per tempo e costi l'addestramento ne legge "
              "solo il primo miliardo (curva a 0,25 / 0,5 / 1); il corpus preparato resta lo stesso."],
             ["<b>Dev e test da circa 5 milioni di token</b>, dalla parte di test ufficiale",
              "Abbastanza per una misura stabile, misurabili in pochi minuti."],
             ["<b>Mescolamento con seme fisso</b> (1337)",
              "Il file di FineWeb2 è in ordine cronologico: prendendone solo l'inizio mancherebbero le pagine "
              "recenti. Con il seme fisso il mescolamento dà sempre lo stesso risultato."],
             ["<b>Prove su Kaggle, risultati finali sulla 3090</b>",
              "Il Mac non ha una GPU NVIDIA. Kaggle offre una GPU T4 gratis (circa 30 ore a settimana); la "
              "3090 costa a ore. Abbiamo verificato che la T4 dà gli stessi numeri (passo 2)."],
             ["<b>Sulla T4: precisione fp16 e attenzione sdpa</b>",
              "La T4 non supporta FlashAttention né la precisione bf16 della 3090. Abbiamo verificato che "
              "questo non cambia i risultati in modo rilevante."],
             ["<b>Anche i bits per byte</b>, oltre alla loss",
              "Lo stesso testo richiede più token in italiano che in inglese. I bits per byte misurano "
              "l'errore per carattere e permettono un confronto onesto tra le due lingue."],
             ["<b>Learning rate 1×</b> (quello del 50B) per tutte le prove",
              "Nel pilota impara meglio l'italiano, ed è ciò che sceglie la regola fissata prima. Costa più "
              "inglese degli altri valori: lo scriviamo come limite. Misurare quanto inglese si perde, e quanto "
              "ne salva il replay, è proprio lo scopo delle prove A e B."]],
            [52, 118]),
      Spacer(1, 6)]

# ============================================================================================= #
s += [P("Passo 0 — Ambiente di prova su Kaggle", h1),
      P("<b>Che cosa abbiamo fatto.</b> Abbiamo caricato su Kaggle una copia privata del codice; lo script "
        "<i>kaggle/sync_code.sh</i> la aggiorna. Poi abbiamo creato un notebook di controllo che installa "
        "tutto, lancia i test della repo, scarica il 50B e ne misura la loss inglese."),
      P("<b>Risultati.</b> 51 test su 51 superati, checkpoint 50B identico all'originale, loss inglese 2,7964 "
        "sulla T4 contro 2,7997 sulla 3090. <b>Deduzione:</b> l'ambiente è affidabile, ma i numeri non sono "
        "identici a quelli della 3090, quindi le prove restano separate dai risultati finali."),

      P("Passo 1 — Corpus italiano", h1),
      P("<b>Che cosa serve.</b> Testo italiano diviso in tre parti che non devono sovrapporsi: <b>train</b> "
        "(per addestrare), <b>dev</b> (per controllare i progressi, si usa spesso) e <b>test</b> (per il voto "
        "finale, si usa una volta). Se un testo del dev o del test finisse nel train, il modello lo avrebbe già "
        "visto e sembrerebbe più bravo del vero."),
      P("<b>Come.</b> Nuovo script <i>prepare_italian_data.py</i>. Quando lo si lancia:"),
      numbered([
          "scarica FineWeb2 alla versione fissata e controlla che i file siano integri (impronta sha256);",
          "costruisce dev e test dalla parte di test ufficiale, senza doppioni tra loro;",
          "costruisce il train e scarta ogni documento uguale o <b>quasi uguale</b> a uno di dev o test, cioè "
          "con almeno 50 sequenze di 13 parole in comune, oppure almeno metà delle proprie. Scarta anche i "
          "documenti con lo stesso indirizzo web;",
          "trasforma il testo in token col tokenizer della challenge, nello stesso formato dei dati originali, "
          "e salva i file con le loro impronte e un file che descrive come sono stati costruiti.",
      ]),
      P("<b>Controlli.</b> 7 test automatici verificano, tra l'altro, che dal file si ricostruisca esattamente "
        "il testo, che nel train non ci sia niente di dev e test e che lo stesso seme dia lo stesso risultato. "
        "Per verificare che i test servano davvero, abbiamo disattivato una protezione alla volta: ogni volta "
        "almeno un test è fallito. Prima del lancio completo abbiamo fatto una prova ridotta sul Mac."),
      P("<b>Esecuzione.</b> Notebook Kaggle su CPU, perché preparare il testo non usa la GPU: 1 ora e 55 minuti. "
        "Il primo tentativo era fallito subito per un problema di configurazione (vedi “Problemi incontrati”)."),
      table([["Risultato", "Valore"],
             ["Train", "3.000.000.001 token, 2.610.377 documenti"],
             ["Dev / Test", "5.000.541 token (4.099 documenti) / 5.001.665 token (4.134 documenti)"],
             ["Documenti scartati dal train", "35.282 quasi uguali a dev o test (1,33%), 105 con lo stesso URL, "
                                              "0 copie esatte"],
             ["Resa del tokenizer sull'italiano", "2,75 byte per token, 2,38 token per parola"],
             ["Testo reale nel train", "circa 8,3 GB, circa 1,26 miliardi di parole"]],
            [50, 120]),
      Spacer(1, 4),
      P("<b>Che cosa ne deduciamo.</b>"),
      bullets([
          "Il corpus è valido e <b>riproducibile</b>: dev e test prodotti su Kaggle sono identici byte per byte "
          "a quelli prodotti sul Mac.",
          "Il filtro serviva: senza, circa 35 mila documenti quasi uguali a dev e test sarebbero finiti nel "
          "train e avrebbero falsato le misure.",
          "Abbiamo usato l'80% del primo file di FineWeb2: se servissero più dati, ci sono.",
          "Sulla 3090 non conviene ripreparare il corpus, perché si pagherebbe la GPU ferma: si scaricano i "
          "file pronti e se ne controllano le impronte.",
      ]),
      P("Come il tokenizer spezza l'italiano", h2),
      P("Il tokenizer della challenge (di tipo <i>BPE</i>) è stato costruito su testo <b>inglese</b>: le "
        "sequenze di lettere più frequenti sono diventate un pezzo unico (token), fino a 32.768 pezzi. Per "
        "ogni testo usa i pezzi più lunghi che conosce. Le parole inglesi frequenti sono quindi quasi sempre "
        "un token solo, mentre quelle italiane, rare nel testo su cui è stato costruito, vengono "
        "<b>spezzate in frammenti</b>. Esempi reali (il simbolo · indica lo spazio, che fa parte del token):"),
      table([["Inglese", "Token", "Italiano", "Token"],
             ["house", T("house") + " (1)", "casa", T("c", "asa") + " (2)"],
             ["development", T("development") + " (1)", "sviluppo", T("s", "vil", "upp", "o") + " (4)"],
             ["why", T("why") + " (1)", "perché", T("per", "ch", "é") + " (3)"],
             ["they would have done", T("they", "·would", "·have", "·done") + " (4)", "avrebbero fatto", T("av", "re", "b", "ber", "o", "·fat", "to") + " (7)"],
             ["unfortunately", T("un", "fortunately") + " (2)", "sfortunatamente",
              T("s", "fortun", "at", "ament", "e") + " (5)"],
             ["<i>The weather is nice today and we are going to the beach.</i>", "<b>13</b>, quasi uno per parola",
              "<i>Oggi il tempo è bello e stiamo andando al mare.</i>", "<b>20</b>, anche se la frase è più corta"]],
            [34, 46, 34, 56]),
      Spacer(1, 4),
      bullets([
          "<b>Desinenze e coniugazioni vengono staccate:</b> " + T("·bell", "o") + ", " + T("·st", "iam", "o") + ", "
          + T("ved", "rem", "o") + ". L'italiano cambia la fine delle parole; l'inglese quasi no.",
          "<b>Le lettere accentate costano di più:</b> à, è, é… occupano 2 byte. A volte esiste un token per "
          "loro (la “è” da sola), altre volte no: in “tempo è bello” lo spazio con la “è” diventa 2 frammenti "
          "di byte che da soli non sono nemmeno una lettera.",
          "<b>In media</b> servono circa il 70–80% di token in più per lo stesso testo: circa 2,75 byte per token "
          "e 2,4 token per parola in italiano, contro circa 4,7 byte e 1,3 token per parola in inglese.",
      ]),
      P("<b>Perché ci interessa.</b>"),
      bullets([
          "La loss per token non è confrontabile tra le due lingue: per questo riportiamo anche i bits per byte.",
          "3 miliardi di token italiani sono circa 1,26 miliardi di parole, contro i circa 2,3 miliardi che "
          "avremmo in inglese: era uno dei motivi per scegliere 3B. Con il piano ridotto dell'11 dicembre "
          "(1 miliardo di token) leggiamo circa 420 milioni di parole italiane.",
          "La finestra del modello (2.048 token) contiene circa 1.500 parole inglesi ma solo circa 860 italiane.",
          "Il modello deve imparare a ricomporre le parole dai frammenti, quindi l'italiano è più difficile da "
          "imparare.",
          "Teniamo il tokenizer del corso, come la traccia chiede di fare per primo. Cambiarlo è permesso come "
          "esperimento a parte, con regole precise per il confronto, ma non lo facciamo: è un limite da "
          "dichiarare nel report.",
      ]),
      P("Le misure complete chieste dalla traccia (11 dicembre)", h2),
      P("La traccia F chiede di misurare token per carattere e per byte, copertura del corpus e lunghezza dei "
        "documenti. Li abbiamo raccolti sul corpus definitivo (<i>data_it_v3</i>) con uno script salvato nella "
        "scheda <i>kaggle/runs/tokenizer_stats_v1/</i>. Il train non andava riscaricato: le sue statistiche erano "
        "già state calcolate su Kaggle durante la preparazione."),
      table([["Misura", "Train", "Dev", "Test"],
             ["Token per carattere", "0,369", "0,368", "0,369"],
             ["Token per byte (byte per token)", "0,363 (2,75)", "0,364 (2,75)", "0,364 (2,75)"],
             ["Lunghezza mediana di un documento", "689 token", "698 token", "683 token"],
             ["Documenti più lunghi di 2.048 token", "12,1%", "13,8%", "13,7%"],
             ["Token che stanno in quei documenti", "—", "49%", "50%"]],
            [64, 36, 35, 35]),
      Spacer(1, 4),
      bullets([
          "<b>Copertura:</b> abbiamo letto 2,66 milioni di documenti su 239 milioni di FineWeb2 italiano, cioè "
          "circa l'1,1%, tutti da 1 dei suoi 85 file. Non abbiamo controllato che quel file rappresenti gli "
          "altri: è un limite da dichiarare.",
          "<b>Documenti lunghi:</b> solo un documento su otto supera la finestra del modello, ma contiene metà "
          "del testo: molte finestre non vedono l'inizio del loro documento.",
          "<b>Vocabolario:</b> il dev usa il 58% dei 32.768 token; il 22% dei token è un byte singolo, "
          "soprattutto desinenze (i, o, a, e) e le due metà delle lettere accentate.",
          "Nessuna impostazione cambia: sono numeri per il report e per l'analisi degli errori.",
      ]),
      PageBreak()]

# ============================================================================================= #
s += [P("Passo 2 — Punto di partenza del 50B", h1),
      P("<b>Perché.</b> Prima di addestrare dobbiamo sapere da dove parte il modello: quanto va male in "
        "italiano e quanto va in inglese. In più dovevamo verificare che la T4 di Kaggle dia gli stessi numeri "
        "della 3090. Tutte le misure qui sotto sono prove di sviluppo fatte sulla T4, in fp16 con attenzione "
        "sdpa."),
      P("<b>Modifica necessaria allo script dei benchmark.</b> <i>scripts/evaluate.py</i>, lo script "
        "ufficiale dei 4 benchmark inglesi, usava sempre le impostazioni della 3090 (FlashAttention e bf16), "
        "che la T4 non supporta: si fermava con un errore. Abbiamo aggiunto due opzioni, <i>--attn</i> e "
        "<i>--dtype</i>, per scegliere attenzione e precisione su <b>qualsiasi scheda</b>. "
        "<b>Se non si passa nessuna opzione, lo script fa esattamente quello che faceva prima</b>, quindi i "
        "numeri della 3090 restano confrontabili con quelli ufficiali. Le impostazioni usate vengono scritte "
        "nei risultati. Il nuovo test (<i>tests/test_evaluate.py</i>) controlla che le impostazioni di "
        "default siano quelle ufficiali, che i punteggi siano corretti e, sulla GPU vera, che fp16 dia gli "
        "stessi punteggi di fp32. È stato verificato anche inserendo errori apposta."),
      P("Loss sul dev italiano e sul validation inglese", h2),
      table([["Misura", "fp16", "fp32", "Riferimento 3090"],
             ["Loss italiana (dev completo, 2.441 finestre)", "4,22108", "4,22105", "—"],
             ["Bits per byte italiano", "2,21544", "2,21542", "—"],
             ["Loss inglese", "2,79636", "2,79629", "2,79972"]],
            [76, 28, 28, 38], numeric_cols=(1, 2, 3)),
      P("<b>Rimisura sul dev ripulito (9 dicembre).</b> Dopo il controllo di contaminazione (passo 5) il dev è "
        "cambiato di pochi documenti, quindi abbiamo rimisurato il 50B: loss italiana 4,22115 e 2,21553 bits per "
        "byte in fp16, inglese invariato. Questo è il nuovo punto di partenza. Nella stessa prova il dev vecchio "
        "ha ridato esattamente i numeri della tabella. Scheda: <i>kaggle/runs/eval_50b_dev_v3/</i>.", note),
      Spacer(1, 4),
      P("Come leggere la loss italiana", h2),
      P("<b>Il 50B non è stato addestrato sull'italiano.</b> Lo abbiamo usato così come lo fornisce la challenge "
        "e gli abbiamo fatto solo <b>leggere</b> il dev italiano, testo che non ha mai visto, per vedere quanto "
        "lo capisce: è come un compito in una lingua mai studiata, che misura il livello di partenza senza "
        "cambiare lo studente. Il train da 3 miliardi di token non è ancora stato usato: servirà dal passo 3."),
      P("<b>Come funziona.</b> Il modello legge il testo un token alla volta e, prima di vedere il successivo, "
        "assegna una probabilità a ciascuno dei 32.768 token possibili. La loss misura quanta probabilità ha "
        "dato al token giusto (poca → loss alta) ed è la media su tutto il dev."),
      table([["", "Italiano (dev)", "Inglese (validation)", "Tirando a caso"],
             ["Loss (più bassa è meglio)", "<b>4,22</b>", "2,80", "10,40"],
             ["Probabilità media data al token giusto", "<b>1,5%</b>", "6,1%", "0,003%"],
             ["Tra quante possibilità è “indeciso” (perplexity)", "<b>circa 68</b>", "circa 16", "32.768"],
             ["Bits per byte (errore per carattere)", "<b>2,22</b>", "circa 0,87", "—"]],
            [64, 34, 38, 34], numeric_cols=(1, 2, 3)),
      Spacer(1, 4),
      bullets([
          "<b>In italiano il modello va molto peggio che in inglese:</b> per ogni token esita tra circa 68 "
          "possibilità invece che tra circa 16.",
          "<b>Il divario reale è ancora più grande.</b> Un token italiano è più corto di uno inglese (in media "
          "2,75 byte di testo contro 4,67), quindi la loss per token lo sottostima. Misurato per carattere (bits per "
          "byte), il modello sbaglia circa <b>2,6 volte di più</b> in italiano.",
          "<b>Qualcosa di italiano lo sa già:</b> 4,22 è molto meglio di 10,4. Nei suoi 50 miliardi di token "
          "inglesi c'erano quasi certamente frammenti di italiano, e le due lingue hanno in comune alfabeto, "
          "numeri, nomi propri e molte radici di parole.",
          "<b>A che cosa serve:</b> è il punto di partenza. Dopo l'addestramento la loss italiana sullo stesso dev "
          "deve scendere, mentre loss e benchmark inglesi devono restare il più possibile uguali. Il confronto "
          "tra 0%, 10%, 20% e 40% di replay dirà quale quota dà il miglior compromesso.",
      ]),
      P("I bits per byte dell'inglese (circa 0,87) sono una stima: sono calcolati con la lunghezza media dei "
        "token di tutto il file di validation, mentre la loss ufficiale usa 128 sequenze di quel file.", note),
      P("4 benchmark inglesi (risposte giuste su domande a scelta multipla, set completi)", h2),
      table([["Benchmark", "Domande", "T4", "3090", "Differenza", "Margine d'errore"],
             ["HellaSwag", "10.042", "0,3906", "0,3923", "−0,0017", "± 0,0049"],
             ["PIQA", "1.838", "0,6779", "0,6795", "−0,0016", "± 0,0109"],
             ["ARC-Easy", "2.376", "0,5829", "0,5838", "−0,0008", "± 0,0101"],
             ["ARC-Challenge", "1.172", "0,2782", "0,2765", "+0,0017", "± 0,0131"]],
            [36, 22, 22, 22, 30, 38], numeric_cols=(1, 2, 3, 4, 5)),
      Spacer(1, 3),
      P("0,39 = 39% di risposte giuste. Per ogni benchmark usiamo la stessa misura dei valori ufficiali "
        "(acc_norm per HellaSwag e ARC-Challenge, acc per gli altri).", note),
      P("<b>Verifica con i valori ufficiali (5 dicembre).</b> I valori della 3090 vengono dalla repo: "
        "<i>README.md</i>, <i>docs/BASELINE.md</i> e <i>baselines/50b/evaluation.json</i>. Sono identici byte "
        "per byte a quelli attuali su GitHub, la cui ultima modifica è del 27 novembre. Abbiamo confrontato anche "
        "la seconda misura che i benchmark riportano (acc o acc_norm): tutte e 8 le misure differiscono al massimo "
        "di 0,0033, cioè meno di mezzo margine d'errore. La loss inglese ufficiale (2,79972) è misurata in "
        "bf16 con batch 20; la nostra (2,79636 in fp16, 2,79629 in fp32) è più bassa di 0,0034, cioè dello 0,12%. "
        "Poiché fp16 e fp32 coincidono tra loro, la differenza viene quasi certamente dalla precisione bf16 "
        "della 3090, come prevede <i>docs/PROTOCOL.md</i>. Per i confronti finali useremo le stesse impostazioni "
        "su entrambi i modelli."),
      P("<b>Che cosa ne deduciamo.</b>"),
      bullets([
          "<b>In italiano il 50B va molto peggio</b> (loss 4,22 contro 2,80; per carattere circa 2,6 volte "
          "peggio), ma qualcosa lo sa già: è il margine che l'addestramento deve recuperare.",
          "<b>La T4 riproduce la 3090:</b> sui benchmark le differenze sono sotto 0,002, molto dentro il margine "
          "d'errore; sulla loss inglese la differenza è circa 0,003. Le prove su Kaggle sono affidabili.",
          "<b>fp16 non falsa le misure:</b> la differenza con fp32 è 0,00002, e fp16 è più del doppio più "
          "veloce.",
          "<b>Le misure sono rapide</b> (4 minuti il dev, 6 minuti i benchmark): potremo ripeterle spesso durante "
          "l'addestramento.",
      ]),
      P("<b>Questi sono i valori “prima”.</b> Dopo l'addestramento la loss italiana deve scendere, mentre la "
        "loss inglese e i benchmark dovrebbero restare il più vicino possibile a questi. I valori ufficiali di "
        "partenza si rimisureranno sulla 3090.", note),
      Spacer(1, 4)]

# ============================================================================================= #
s += [P("Passo 3 — Codice di adattamento (fatto)", h1),
      P("<b>Che cosa deve fare.</b> Caricare il 50B e farlo continuare ad addestrarsi su testo italiano con una "
        "quota fissa di inglese (replay), misurando lungo la strada quanto migliora in italiano e quanto "
        "peggiora in inglese. <i>train.py</i> non basta così com'è: la sua opzione di ripresa (<i>--resume</i>) "
        "serve a continuare lo stesso addestramento e rifiuta dati, learning rate e durata diversi; conosce "
        "solo i file inglesi del corso e misura solo la loss inglese."),
      P("<b>Tempi.</b> Una run completa da 3 miliardi di token richiederebbe circa 120 ore sulla T4 (stima), "
        "cioè circa 4 settimane del limite di Kaggle (circa 30 ore di GPU a settimana), contro circa 11–14 ore "
        "sulla 3090. Le run complete si fanno quindi solo sulla 3090. Su Kaggle si fanno una <b>prova di "
        "funzionamento</b> (5–10 minuti: il programma va dall'inizio alla fine senza errori e si misurano "
        "velocità e memoria reali) e un <b>pilota</b> (addestramenti veri ma corti, circa 30 milioni di token "
        "ciascuno, per scegliere il learning rate e vedere i primi segnali; circa 5 ore in tutto). Il pilota "
        "indica quale impostazione è migliore, ma non prevede i numeri finali."),
      P("Decisioni (le prendiamo una alla volta)", h2),
      table([["#", "Decisione", "Scelta", "Perché"],
             ["1", "Script nuovo oppure modificare <i>train.py</i>", "<b>Script nuovo</b> che riusa i pezzi di "
              "<i>train.py</i> senza modificarlo", "L'addestramento ufficiale resta intatto e il nostro codice è "
              "più semplice da leggere e spiegare"],
             ["2", "Da dove parte il modello", "<b>Solo i pesi del 50B, optimizer nuovo</b> dello stesso tipo "
              "(Muon + AdamW), stessi token per passo (163.840)", "Lo chiede la Track F; lo “slancio” "
              "dell'optimizer verso l'inglese non serve e può disturbare; più facile da verificare con un test"],
             ["3", "Che inglese usare per il replay", "<b>Lo stesso mix finale del 50B</b>: 50% web, 25% "
              "domande-risposte, 25% stile (corpus inglese del corso, mai il validation)", "Il replay ripropone "
              "esattamente l'inglese con cui il 50B si era fermato: l'unica novità è l'italiano. Su Kaggle i dati "
              "si scaricano in una cartella temporanea (la licenza vieta di ripubblicarli)"],
             ["4", "Come contare i token", "<b>Stesso totale</b>: 3 miliardi di token per ogni prova; l'inglese "
              "prende il posto di una parte dell'italiano (20% = 2,4 miliardi di italiano + 0,6 di inglese)",
              "Ogni prova costa uguale, i dati inglesi bastano anche al 40%, risponde alla domanda pratica; i punti "
              "intermedi permettono anche un confronto a parità di italiano letto"],
             ["5", "Curva del learning rate (quanto è grande ogni correzione dei pesi)", "<b>Riscaldamento</b> "
              "di 10 milioni di token, <b>tratto costante</b>, <b>discesa finale</b> fino a 0 sull'ultimo 20%; "
              "<b>valore massimo</b> scelto nel pilota fra 1×, ½× e ¼× quello del 50B; calcolo completo delle "
              "probabilità (niente scorciatoia <i>sampled softmax</i>)", "Passi troppo grandi fanno dimenticare "
              "l'inglese, troppo piccoli insegnano poco italiano: il valore giusto si misura. Il 20% di discesa è "
              "un compromesso fra qualità e costo (ogni punto intermedio ha la sua discesa)"]],
            [8, 50, 52, 60]),
      Spacer(1, 4),
      P("Piano delle prove (base condivisa)", h2),
      table([["Prova", "Replay", "Composizione inglese", "Lunghezza", "Ruolo"],
             ["50B originale", "—", "—", "—", "punto di partenza (fatto)"],
             ["A", "0%", "—", "3 miliardi (punti a 0,5 / 1 / 2)", "principale: senza replay"],
             ["B", "20%", "50 / 25 / 25", "3 miliardi (punti a 0,5 / 1 / 2)", "principale: con replay"],
             ["C1, C2", "10%, 40%", "50 / 25 / 25", "1 miliardo", "aggiuntiva: <i>quanto</i> replay"],
             ["D", "20%", "solo web", "1 miliardo", "aggiuntiva: <i>quale</i> inglese"]],
            [24, 20, 36, 46, 44]),
      Spacer(1, 3),
      P("<b>Aggiornamento 11 dicembre:</b> piano ridotto per tempo e costi. A e B arrivano a 1 miliardo "
        "(punti a 0,25 / 0,5 / 1), C1, C2 e D sono tolte. Vedi il paragrafo sul cambio di programma.", note),
      P("Si cambia una cosa alla volta. Costo stimato sulla 3090: circa 44–52 ore. Ogni prova si fa con un solo "
        "seme, quindi i risultati sono preliminari e le differenze piccolissime possono essere casuali.", note),
      P("<b>Proposta scritta.</b> Il modello del professore <i>templates/PROPOSAL.md</i> è compilato (in inglese, "
        "come il modello e la repo). Contiene domanda, ipotesi con criterio di successo, controllo e trattamento, "
        "dati con le loro impronte, budget, piano delle prove, controlli di correttezza, condizioni di arresto, "
        "uso del test e registro delle esecuzioni. In quel momento mancavano i nomi del gruppo, la scelta dei "
        "benchmark italiani e il valore massimo del learning rate: sono stati fissati dopo (6 e 7 dicembre, "
        "passi 4 e 5).", note),
      P("Come funziona la curva del learning rate (decisione 5)", h2),
      P("Il learning rate è la grandezza di ogni correzione che il modello fa ai suoi pesi dopo aver letto un "
        "pezzo di testo. Non resta fisso, ma segue tre fasi, come un'auto che parte, viaggia e parcheggia: "
        "<b>riscaldamento</b> (si parte da zero e si sale piano, perché l'optimizer è nuovo e all'inizio sbaglia "
        "direzione), <b>tratto costante</b> (dove si impara di più) e <b>discesa finale</b> fino a zero (con passi "
        "sempre più corti il modello si assesta nel punto migliore invece di “rimbalzarci” intorno). Il 50B aveva "
        "già finito la sua discesa: per insegnargli l'italiano si riparte con una nuova curva."),
      P("Per vedere il modello a 0,5 / 1 / 2 miliardi di token si fa una <b>copia</b> che scende a parte mentre "
        "l'originale prosegue: per esempio il punto a 1 miliardo parte dalla copia salvata a 0,8 miliardi. Ogni "
        "discesa costa testo in più (circa 0,7 miliardi di token, circa 2,6 ore sulla 3090 per ogni prova "
        "principale)."),
      P("<b>Il pilota sulla T4.</b> Tre prove corte (circa 30 milioni di token, circa 70 minuti ciascuna: 10 di "
        "riscaldamento, 14 costanti, 6 di discesa), una per valore massimo, tutte con 20% di replay. Regola fissata "
        "prima di vedere i risultati: vince il valore con i bits per byte italiani più bassi; se due valori distano "
        "meno di 0,01 si sceglie il più piccolo (fa dimenticare meno l'inglese); un valore che porta la loss inglese "
        "oltre 3,5 (oggi è 2,8) viene scartato. Poi un confronto veloce 0% contro 20% al valore scelto. Circa 5 ore "
        "di GPU su Kaggle in tutto. Il pilota è l'1% di una run vera: dà un'indicazione, non una garanzia.", note),
      P("Lo script di adattamento (scritto il 5 dicembre)", h2),
      P("<b>Che cosa fa.</b> <i>adapt_italian.py</i> riusa i pezzi di <i>train.py</i> (che resta intatto) e, "
        "in ordine: (1) controlla le impronte di tutti i dati e si rifiuta di partire se un file di verifica "
        "(dev, test, validation inglese) finirebbe nell'addestramento o se i dati non bastano per tutta la prova; "
        "(2) carica solo i pesi del 50B con un optimizer nuovo; (3) compone ogni aggiornamento con 80 sequenze "
        "secondo uno schema fisso (al 20%: 64 italiane, 8 web, 4 domande-risposte, 4 stile), leggendo ogni fonte "
        "dall'inizio e in ordine; (4) applica la curva del learning rate; (5) ogni 250 aggiornamenti misura "
        "italiano (256 sequenze del dev, in bits per byte) e inglese (le 128 sequenze del validation); "
        "(6) salva le copie del tratto costante, una copia di sicurezza ogni 1.000 aggiornamenti e il modello "
        "finale; (7) si ferma da solo se la loss diventa non valida o, nel pilota, se l'inglese supera 3,5."),
      P("<b>Mescolare sequenza per sequenza</b> (scelta concordata): l'inglese è distribuito dentro ogni "
        "aggiornamento, non a blocchi. Così la T4 e la 3090 leggono esattamente gli stessi dati, anche se la T4 "
        "deve lavorare a pezzi più piccoli per la memoria. Può anche <b>riprendere</b> dopo un'interruzione "
        "(<i>--resume</i>) e fare i <b>rami</b> con la loro discesa (<i>--branch-from</i>)."),
      table([["Test (9, sul Mac, modello minuscolo e dati finti)", "Esito"],
             ["Quote esatte di 0%, 10%, 20%, 40% e “solo web”; quote impossibili rifiutate", "passa"],
             ["Curva del learning rate con i numeri veri (riscaldamento 62 aggiornamenti; discesa da 14.648 su "
              "18.310 per 3 miliardi; da 4.882 per 1 miliardo; da 146 nel pilota)", "passa"],
             ["Partenza: pesi identici al 50B, optimizer vuoto, valore massimo scalato", "passa"],
             ["Ogni sequenza letta viene dal file giusto, nell'ordine giusto; mai dev, test o validation; "
              "stessi dati con blocchi da 20 o da 5", "passa"],
             ["L'italiano letto con il 20% di replay è l'inizio di quello letto con lo 0%", "passa"],
             ["Rifiuti prima di partire: dati insufficienti, dev travestito da train, file modificati, "
              "inglese diverso dal manifest del corso, prova troppo corta", "passa"],
             ["Ripresa dopo un'interruzione = corsa senza interruzioni (anche cambiando la grandezza dei blocchi)",
              "passa"],
             ["Un ramo dà esattamente lo stesso modello di una prova pianificata con quella lunghezza", "passa"],
             ["Arresti: inglese oltre la soglia, loss non valida", "passa"]],
            [140, 30]),
      P("Prova dei test: abbiamo rotto apposta lo script in 12 modi (mix sbagliato, niente discesa, ripresa "
        "senza posizioni dei dati o senza optimizer, niente controllo dei file di verifica…): i test se ne "
        "accorgono in 11 casi; il dodicesimo (ordine delle fonti dentro un blocco) non cambia il risultato. "
        "Tutti i 70 test della repo passano. Il checkpoint 50B e il corpus stanno su Kaggle: la prova con il "
        "modello vero è la prova di funzionamento, da lanciare solo dopo il via del gruppo.", note),
      KeepTogether([P("Prova di funzionamento su Kaggle (5 dicembre)", h2),
      P("<b>Che cosa abbiamo fatto.</b> Una prova corta con il 50B vero sulla T4 (circa 23 minuti di GPU): "
        "24 aggiornamenti (circa 3,9 milioni di token) con 20% di replay e valore massimo ½×, poi una ripresa "
        "dall'aggiornamento 20 e un ramo dall'aggiornamento 13 fino al 16. <b>Non è un esperimento</b>: serve "
        "a vedere che tutto funziona e a misurare velocità e memoria per il pilota. Il notebook è rimasto "
        "<b>in coda circa 8 ore e mezza</b> (T4 molto richieste il sabato) prima di partire.")]),
      table([["Controllo", "Risultato", "Che cosa vuol dire"],
             ["Grandezza dei blocchi", "5 sequenze per blocco (16 blocchi per aggiornamento); 8 o più non "
              "entrano", "Sulla T4 (14,6 GB) si lavora a pezzi piccoli; i dati restano identici alla 3090"],
             ["Memoria", "13,5 GB al massimo (memoria usata)", "Il margine reale è un po' meno di 1 GB: la memoria "
              "riservata (sempre un po' di più) non era misurata; dal pilota sì"],
             ["Velocità", "circa 6.700 token al secondo", "Una prova del pilota (30 milioni) dura circa "
              "75 minuti; una run completa da 3 miliardi sulla T4 circa 124 ore"],
             ["Precisione fp16", "0 aggiornamenti saltati, loss sempre valida", "La T4 regge l'addestramento"],
             ["Mix dei dati", "esatto: 3.145.728 token italiani, 393.216 web, 196.608 + 196.608 sintetici",
              "Proprio 64 / 8 / 4 / 4 sequenze per aggiornamento"],
             ["Curva del learning rate", "sale in 8 passi, costante, scende a 0 negli ultimi 5", "Come previsto"],
             ["Ripresa", "stesse misure finali (fino alla 4ª cifra), stessi dati letti; pesi uguali entro "
              "0,0002", "Sulla GPU i calcoli non sono identici al bit, ma la differenza è trascurabile"],
             ["Ramo", "learning rate 1 → 0,5 → 0 in 3 passi", "I rami funzionano"]],
            [32, 62, 76]),
      Spacer(1, 3),
      table([["Misura (sottoinsiemi fissi)", "Inizio (50B)", "Dopo 8", "Dopo 16", "Dopo 24 (con discesa)"],
             ["Italiano, bits per byte (↓ meglio)", "2,211", "1,999", "1,862", "1,795"],
             ["Inglese, loss (↓ meglio)", "2,796", "2,833", "2,893", "2,909"]],
            [50, 28, 28, 28, 36]),
      P("Già dopo 4 milioni di token l'italiano migliora molto (−19% di bits per byte) mentre l'inglese "
        "peggiora un po' (+0,11): è proprio il compromesso che l'esperimento deve misurare. Sono numeri di una "
        "prova di 24 aggiornamenti, non risultati. Il valore iniziale inglese (2,7964) coincide con quello "
        "misurato al passo 2: lo script misura come gli strumenti già verificati.", note),
      Spacer(1, 6),
      KeepTogether([P("Passo 4 — Pilota (6 dicembre, su Kaggle): fatto", h2),
      P("<b>A che cosa serve.</b> Fissa l'unico numero che non ereditiamo dal 50B: il valore massimo del "
        "learning rate, che poi entra in tutte le prove sulla 3090 (circa 45–50 ore a pagamento). Serve anche "
        "da assicurazione: se un valore fa crollare l'inglese lo scopriamo con ore gratuite di Kaggle. "
        "<b>Non prevede i risultati finali.</b>")]),
      table([["Scelta", "Che cosa vuol dire"],
             ["Tre prove: 1×, ½×, ¼× il valore del 50B", "20% di replay, circa 30 milioni di token (183 "
              "aggiornamenti) ciascuna, stessi dati nello stesso ordine; circa 75 minuti l'una"],
             ["Regola di scelta (fissata prima)", "scartato chi porta l'inglese sopra 3,5; vince l'italiano più "
              "basso a fine discesa; quasi pari (sotto 0,01) → vince il valore più basso"],
             ["Tolto il confronto 0% / 20%", "Non cambierebbe nessuna decisione: A (0%) e B (20%) si fanno "
              "comunque sulla 3090"],
             ["Aggiunta a: misure ogni 25 aggiornamenti", "Si legge anche la tendenza: se il valore basso sta "
              "recuperando, su 3 miliardi probabilmente andrebbe meglio"],
             ["Aggiunta b: misura completa anche prima della discesa", "Dice quanto rende la discesa finale "
              "(circa 12 minuti in più)"],
             ["Aggiunta c: 4 benchmark inglesi sui 3 modelli finali", "Primo legame fra loss e capacità; prova "
              "generale della valutazione sui modelli adattati (circa 18 minuti in più)"],
             ["Aggiunta d: i 3 modelli finali salvati su Kaggle", "Serviranno a provare i benchmark italiani "
              "(passo 5) senza addestrare di nuovo"]],
            [62, 108]),
      P("Totale circa 5 ore di GPU, un solo notebook. Limiti noti: la prova è l'1% di quella vera, quindi "
        "tende a favorire il valore più alto; un solo seme (differenze sotto 0,01 non contano); T4 in fp16 "
        "invece della 3090 in bf16.", note),
      KeepTogether([P("Risultati del pilota", h2),
      P("<b>Com'è andato.</b> Lanciato il 6 dicembre all'01:13 (ora italiana), finito alle 06:37: circa "
        "5,3 ore di GPU, nessun errore, test superati anche sulla T4, nessun aggiornamento saltato in fp16. "
        "Memoria: 13,5 GB usati e <b>14,0 GB riservati</b> su 14,6: il margine vero sulla T4 è circa mezzo GB, "
        "basta ma è stretto. Scheda completa: <i>kaggle/runs/pilot_lr_v1/RUN.md</i>.")]),
      table([["Misura a fine prova (↓ = più basso è meglio)", "50B", "1×", "½×", "¼×"],
             ["Italiano, bits per byte ↓", "2,215", "<b>1,366</b>", "1,411", "1,490"],
             ["Inglese, loss ↓", "2,796", "3,186 (+14%)", "2,996 (+7%)", "2,900 (+4%)"],
             ["HellaSwag (% giuste)", "39,1", "34,5", "37,2", "38,0"],
             ["PIQA (% giuste)", "67,8", "63,0", "65,6", "66,7"],
             ["ARC-Easy (% giuste)", "58,3", "49,8", "54,0", "55,6"],
             ["ARC-Challenge (% giuste)", "27,8", "24,7", "26,5", "27,8"]],
            [62, 22, 30, 28, 28]),
      Spacer(1, 3),
      P("Numeri di prova su T4: servono a scegliere, non vanno nel report.", note),
      table([["Che cosa vediamo", "Che cosa vuol dire"],
             ["L'italiano migliora molto con tutti e tre (−33% / −38%)", "Il metodo funziona già con l'1% dei "
              "dati"],
             ["Più il learning rate è alto, più italiano impara e più inglese dimentica",
              "Non esiste un valore migliore in tutto: è un compromesso"],
             ["I test inglesi calano insieme alla loss inglese (con 1× di 3–8,5 punti)",
              "È la stessa dimenticanza vista in un altro modo; con 1× l'inglese torna circa al livello del "
              "modello del corso addestrato su 3 miliardi di token"],
             ["La discesa finale migliora ancora l'italiano (di 0,03–0,05) e un po' l'inglese",
              "I modelli vanno confrontati sempre dopo la discesa"],
             ["Nel tratto costante ½× recuperava su 1× (distacco da 0,089 a 0,032)",
              "Su 3 miliardi un valore più basso potrebbe raggiungerlo: è una previsione, non una misura. "
              "Lo scriviamo come limite"]],
            [80, 90]),
      Spacer(1, 3),
      P("<b>La decisione (7 dicembre).</b> La regola sceglie 1×: italiano migliore, nessuno sopra 3,5 in "
        "inglese, nessun quasi pari. Il gruppo l'ha confermato. <b>Sul limite di 3,5:</b> era un freno "
        "d'emergenza contro una prova che si rompe, non un limite alla dimenticanza; è una cifra tonda (2,8 + "
        "circa 25%) scelta prima del pilota, non ricavata dai dati. Non è mai scattato (massimo 3,25) e 1× "
        "vince con qualunque limite sopra 3,19; con un limite al livello del modello da 3 miliardi (3,01) "
        "avrebbe vinto ½×. Tutto questo è scritto nella proposta. Non abbiamo messo un limite più stretto "
        "perché misurare la dimenticanza è proprio il compito delle prove A e B; sulla 3090 il freno non si "
        "usa."),
      Spacer(1, 6),
      KeepTogether([P("Passo 5 — Benchmark italiani (fatto)", h2),
      P("<b>A che cosa servono.</b> La loss italiana dice se il modello \"riconosce\" l'italiano; i benchmark "
        "dicono se lo capisce: grammatica, buon senso, significato. <b>Che cosa chiede il corso</b> (documenti e "
        "slide): un elenco <b>fisso</b> di task italiani <b>adatti</b>, almeno in parte nati in italiano (i "
        "tradotti da soli non bastano), con prompt e metriche originali, più esempi di errori. Evalita-LLM e "
        "ItaEval sono citati come esempi: <b>non vanno usati per intero</b>."),
      P("<b>Il punto chiave.</b> Il nostro modello è piccolo e non sa seguire istruzioni. Nei test con domanda "
        "(\"qual è il sentiment di questo tweet?\") probabilmente risponde quasi a caso. Nei test \"quale frase "
        "suona meglio?\" invece mostra differenze chiare. Per questo teniamo entrambi i tipi.")]),
      table([["Benchmark", "Nato in italiano?", "Che cosa misura", "Domande"],
             ["Evalita-LLM, 6 task a scelta (6 prompt ciascuno)", "sì", "implicazione tra frasi, sentiment, "
              "significato di una parola, discorso d'odio, test di medicina, FAQ", "400–2.000 per task"],
             ["MultiBLiMP", "sì", "grammatica: frase giusta o sbagliata", "2.999 coppie"],
             ["Global PIQA", "sì", "buon senso, spesso su cose italiane", "100"],
             ["XCOPA", "tradotto da persone", "causa ed effetto", "500"],
             ["HellaSwag italiano", "tradotto a macchina", "come continua una scena", "9.193"],
             ["ARC-Challenge italiano", "tradotto a macchina", "domande di scienze difficili", "1.169"]],
            [52, 30, 62, 26]),
      P("Elenco deciso dal gruppo il 7 dicembre (opzione 1, con i tre tradotti), <b>prima di vedere qualsiasi "
        "risultato</b>; si riportano tutti, anche quelli che vanno male. Tutti sono già nella versione di lm-eval "
        "del corso e hanno la versione dei dati fissata. Esclusi i task di Evalita in cui il modello deve "
        "scrivere (riassunti, entità): un modello base così piccolo non li sa fare. Scartato ItaEval come "
        "programma: richiede una seconda versione di lm-eval, più vecchia.", note),
      P("<b>Esempi di errore (deciso il 7 dicembre).</b> Il corso chiede di mostrare dove il modello sbaglia. "
        "Li prendiamo da MultiBLiMP: per 50B, A e B contiamo gli errori per tipo di regola (accordo soggetto–verbo "
        "di persona, numero e genere; accordo soggetto–participio di genere e numero) e mostriamo 2 coppie per "
        "tipo estratte a caso (seme 1337) tra quelle che B sbaglia. Servono solo a spiegare i risultati: non "
        "cambiano il modello e non entrano mai nell'addestramento. <b>Niente testi generati</b>: non cambiano "
        "nessuna misura né decisione. Limite: sono solo errori di grammatica; inoltre le frasi di MultiBLiMP "
        "hanno le preposizioni articolate spezzate (\"di il\" invece di \"del\"), uguale nelle due frasi "
        "della coppia, quindi il confronto resta giusto.", note),
      P("<b>Controllo di contaminazione (deciso il 7 dicembre).</b> Se il modello avesse letto le domande dei "
        "benchmark durante l'addestramento, all'esame le \"ricorderebbe\" invece di dimostrare di saper "
        "l'italiano: il punteggio non varrebbe più. Il corso chiede di <b>evitarlo prima di addestrare</b>, "
        "anche per le copie trasformate. Quindi: confrontiamo tutti gli 11 benchmark con train, dev e test "
        "italiani (testi uniformati, sequenze di 13 parole uguali, o la frase intera se è più corta); "
        "<b>togliamo ogni documento</b> che ne contiene uno, senza soglie; ripreparamo il corpus con l'elenco "
        "degli esclusi (i documenti tolti dal train vengono sostituiti, così i token restano gli stessi). "
        "Tutto prima delle prove sulla 3090. Conseguenze: nuove impronte del corpus e nuova misura del 50B sul "
        "dev; il pilota ha usato il corpus precedente (lo dichiariamo).", note),
      P("<b>Controllo scritto e misurato (7 dicembre).</b> Il <i>raccoglitore</i> (nuovo script) ha fatto la "
        "lista delle 19.525 domande, ognuna con la sua risposta giusta. Per MultiBLiMP usiamo la frase "
        "originale, che il dataset conserva (\"del fondo\", \"prenderli\"), invece di ricostruirla con regole. "
        "Poi abbiamo <b>contato</b>, su un campione, quanti documenti verrebbero tolti: 33 su 41.029 nella fonte di "
        "dev/test e 172 su 200.000 nel train (0,09%; circa 2.300 sull'intero train, sostituiti con altri). "
        "147 dei 172 vengono da 4 frasi corte e comuni (\"buona scuola\" 116, \"non so cosa fare\" 21, …); "
        "25 sono copie vere di testi pubblici (Dichiarazione dei diritti umani, Costituzione, Codice civile, "
        "leggi). <b>Decisione del gruppo:</b> regola lasciata com'è, perché costa pochissimo e una soglia "
        "scelta adesso sarebbe arbitraria; nel report diciamo quante rimozioni sono casuali. Scheda: "
        "<i>kaggle/runs/decon_count_v1/</i>.", note),
      P("<b>Corpus ripulito (7–9 dicembre).</b> Su Kaggle (solo CPU, circa 3 ore) abbiamo rifatto il corpus "
        "con la regola: tolti <b>2.355 documenti</b>, cioè 2.348 dal train (0,09%) e 7 da dev e test, tutti per "
        "\"buona scuola\" o \"non so cosa fare\". Quasi tutti vengono dal benchmark sul sentiment (1.977); poi "
        "MultiBLiMP (265), FAQ (48), WiC (40), pochi gli altri. Il train ha ancora esattamente 3 miliardi di "
        "token: i documenti tolti sono stati sostituiti dai successivi. Il notebook ha controllato che, a parte "
        "questi, tutto sia identico al corpus precedente e nello stesso ordine. Dev: 4 documenti tolti e 5 "
        "nuovi; test: 8 usciti (3 esclusi, 5 passati al dev) e 2 nuovi. Il 9 dicembre il gruppo ha adottato "
        "questo corpus (<i>data_it_v3</i>) al posto del precedente; proposta aggiornata (nuove impronte). Il "
        "pilota era stato fatto sul corpus vecchio: la scelta del learning rate resta, e lo dichiariamo. "
        "Scheda: <i>kaggle/runs/data_it_v3/</i>, con l'elenco dei documenti tolti.", note),
      P("<b>50B rimisurato sul nuovo dev (9 dicembre).</b> Su una T4 di Kaggle (21 minuti), con le stesse "
        "impostazioni del passo 2: <b>2,2155 bits per byte</b> (loss 4,2211), contro 2,2154 sul dev vecchio; "
        "l'inglese resta 2,7964. Per controllo abbiamo rimisurato anche il dev vecchio nella stessa prova: "
        "numeri identici, fino all'ultima cifra, a quelli del 2 dicembre. Quindi la piccolissima differenza "
        "viene solo dai 4 documenti cambiati. Da ora i confronti in italiano partono da 2,2155. Scheda: "
        "<i>kaggle/runs/eval_50b_dev_v3/</i>.", note),
      P("<b>Script dei benchmark italiani: le 6 decisioni (9 dicembre).</b> Prese prima di vedere qualsiasi "
        "risultato italiano; il codice non è ancora scritto.", note),
      table([["#", "Decisione", "Perché"],
             ["1", "Script nuovo, che riusa il caricamento del modello dello script inglese senza modificarlo",
              "i numeri inglesi restano quelli del codice del corso"],
             ["2", "Per ogni domanda (circa 47.000 per modello) una riga compatta: risposta giusta, punteggio "
                   "di ogni opzione, scelta del modello. Il testo solo per MultiBLiMP",
              "servono per gli esempi di errore e per confrontare due modelli domanda per domanda; pochi MB"],
             ["3", "Per ogni benchmark la sua metrica ufficiale (accuratezza, accuratezza normalizzata o F1), con "
                   "margine d'errore e livello del caso. Dove ce ne sono due, il voto principale segue la scelta "
                   "del corso per l'inglese. Evalita: media dei 6 prompt",
              "ogni esame ha le sue trappole (opzioni lunghe, risposte sbilanciate); scegliere adesso evita di "
              "prendere poi il voto più comodo"],
             ["4", "Controllo che le domande scaricate siano esattamente quelle fissate (numero e impronta); "
                   "altrimenti lo script si ferma",
              "tutti i modelli rispondono alle stesse domande, quelle controllate per la contaminazione"],
             ["5", "Prima test automatici sul Mac (dati finti, errori inseriti apposta), poi una prova breve con "
                   "dati e modello veri sul Mac",
              "niente GPU finché lo script non è verificato"],
             ["6", "Prima prova completa su Kaggle T4: 50B + 3 modelli del pilota (circa 1,5–2 ore)",
              "tempi per la 3090, verifica completa, quali benchmark restano al caso; nessuna decisione "
              "dipende da questi numeri"]],
            [6, 92, 72]),
      Spacer(1, 3),
      P("<b>Script scritto e provato sul Mac (9–10 dicembre).</b> Lo script (<i>scripts/evaluate_it_benchmarks.py</i>) "
        "ha 11 test automatici. Abbiamo anche inserito apposta 22 errori nel codice: i test li trovano tutti. "
        "Abbiamo poi scaricato da zero gli 11 benchmark: tutti alla versione fissata, con il numero di domande "
        "atteso, e con le stesse impronte della copia usata per il controllo di contaminazione. Le impronte sono "
        "ora scritte nello script, che si ferma se le domande cambiano. Infine una prova breve con un modello del "
        "pilota (20 domande per compito, voti non usati): tutti i 41 compiti funzionano. Scheda: "
        "<i>kaggle/runs/bench_it_mac_check_v1/</i>.", note),
      P("<b>Prima prova su Kaggle fallita (9–10 dicembre).</b> Il notebook si è fermato dopo circa 6 minuti, "
        "durante i test dello script, prima di valutare qualsiasi modello. Un test leggeva la proposta "
        "(<i>templates/PROPOSAL.md</i>), che non carichiamo su Kaggle perché contiene nomi e matricole. "
        "Corretto il test: quel confronto ora si fa solo dove la proposta c'è (sul Mac). Provati tutti i test "
        "anche su una copia del codice identica a quella di Kaggle. Scheda: <i>kaggle/runs/bench_it_check_v1/</i>.", note),
      P("<b>Seconda prova su Kaggle fallita (10 dicembre).</b> I test sono passati, ma il controllo delle domande ha "
        "fermato la prova breve sul 50B dopo circa 8 minuti, prima di dare qualsiasi voto. Solo per MultiBLiMP "
        "l'impronta era diversa. Il motivo: Kaggle ha pandas 2, il Mac pandas 3, e le due versioni leggono 16 numeri "
        "di una colonna che non usiamo con un'ultima cifra diversa. Le frasi sono identiche. Ora l'impronta "
        "arrotonda i decimali a 12 cifre. Scheda: <i>kaggle/runs/bench_it_check_v2/</i>.", note),
      P("<b>Una copia dell'ambiente di Kaggle sul Mac (10 dicembre).</b> Per trovare questi problemi prima di usare "
        "la GPU abbiamo rifatto sul Mac l'ambiente di Kaggle: Python 3.13 e gli stessi pacchetti alle stesse "
        "versioni (79 su 79; solo torch è la versione senza GPU). Lì le 41 impronte coincidono con quelle del Mac, "
        "tutti i test passano e la prova breve dà le stesse risposte della prova del 9 dicembre.", note),
      P("Nella stessa copia abbiamo poi fatto girare tutte le 47.345 domande con un modello minuscolo non "
        "addestrato (stesso vocabolario e stessa lunghezza massima del testo): finito senza errori in 5 minuti e "
        "mezzo, tutti i voti ricalcolati coincidono con quelli di lm_eval. I voti di questo modello non contano: "
        "serviva solo a provare ogni domanda.", note),
      P("<b>Terza prova su Kaggle riuscita (10 dicembre).</b> Il notebook ha girato per intero in 1 ora e 46 "
        "minuti (circa 1,8 ore di T4): test passati, prova breve sul 50B, poi il 50B e i 3 modelli del pilota "
        "su tutte le domande. Ogni modello richiede circa 24 minuti, di cui 13 e mezzo di calcolo vero sulla GPU; "
        "il resto è caricare e controllare le domande e calcolare i voti. Numeri di prova (T4, fp16), non da "
        "consegnare; il pilota è stato addestrato sul corpus prima della pulizia. Scheda: "
        "<i>kaggle/runs/bench_it_check_v3/</i>.", note),
      table([["Benchmark (voto principale)", "Caso", "50B", "1×", "½×", "¼×"],
             ["MultiBLiMP (% giuste)", "50,0", "56,3", "<b>80,6</b>", "77,4", "73,0"],
             ["HellaSwag tradotto (% giuste, norm.)", "25,0", "28,8", "29,3", "29,2", "29,4"],
             ["ARC-Challenge tradotto (% giuste, norm.)", "25,0", "24,3", "22,0", "21,6", "23,0"],
             ["XCOPA tradotto (% giuste)", "50,1", "49,6", "52,8", "51,8", "51,4"],
             ["Global PIQA (% giuste)", "50,0", "52,0", "49,0", "51,0", "46,0"],
             ["Evalita TE (% giuste)", "50,0", "51,6", "50,7", "50,5", "51,1"],
             ["Evalita SA (F1)", "46,7", "34,9", "39,2", "34,6", "32,2"],
             ["Evalita WiC (F1)", "49,9", "44,4", "44,4", "37,6", "42,3"],
             ["Evalita HS (F1)", "47,7", "61,4", "54,6", "52,0", "54,2"],
             ["Evalita AT (% giuste)", "20,0", "19,7", "16,9", "18,0", "18,7"],
             ["Evalita FAQ (% giuste)", "24,9", "26,1", "26,3", "26,5", "26,7"]],
            [62, 18, 22, 22, 22, 22], numeric_cols=(1, 2, 3, 4, 5)),
      Spacer(1, 3),
      P("Evalita: media dei 6 prompt. <b>Che cosa si vede.</b> MultiBLiMP (\"quale frase è grammaticale?\") "
        "distingue bene i modelli: da 56% del 50B a 81% del pilota 1×, nello stesso ordine della loss italiana. "
        "HellaSwag è appena sopra il caso per tutti. Gli altri sono al caso o sotto, come ci aspettavamo per un "
        "modello di queste dimensioni. In molti prompt di Evalita il modello dà quasi sempre la stessa risposta: "
        "il \"prompt migliore\" di WiC e HS viene da prompt con la stessa risposta al 94–100% delle domande, "
        "quindi nel report va detto. Nessuna decisione dipendeva da questa prova: elenco, metriche e piano "
        "restano quelli fissati.", note),
      P("<b>L'ambiente della RTX 3090 ricreato sul Mac (10 dicembre).</b> Abbiamo installato sul Mac i pacchetti "
        "come fa l'installatore del corso per la 3090 (Python 3.12, torch 2.8) e fatto girare lì tutto ciò che non "
        "richiede la GPU, sulla copia del codice senza la proposta: controlli del corso, 96 test, impronte delle "
        "domande, prova breve sul 50B, tutte le domande con il modello minuscolo, loss italiana e inglese, benchmark "
        "inglesi. Tutti i numeri sono identici a quelli dell'ambiente di Kaggle; la loss inglese del 50B sulla CPU "
        "è 2,7963 (T4 2,7964, riferimento ufficiale 3090 2,7997). Scheda: <i>kaggle/runs/env_3090_mac_check_v1/</i>.", note),
      P("Due cose trovate. (1) I modelli salvati su Kaggle (Python 3.13) non si aprono con Python 3.12: dentro c'è "
        "il percorso delle cartelle, salvato in un formato che cambia con la versione di Python. Non blocca il piano "
        "(sulla 3090 si parte dal 50B); corretto l'11 dicembre: ora i percorsi si salvano come testo, e un "
        "checkpoint salvato con Python 3.13 si apre e si riprende con 3.12. (2) L'installatore del corso fissa "
        "solo alcuni pacchetti: gli altri prenderebbero l'ultima versione del giorno del noleggio.", note),
      P("Prossimi passi, prima della 3090 (Vast.ai), uno alla volta con il via del gruppo: script di lancio che "
        "registra tutto, versioni dei pacchetti fissate, procedura per "
        "Vast.ai (niente credenziali né dati personali sulla macchina), prova breve sulla 3090 prima di A e B.", note),
      P("<b>Lo script di lancio per la 3090 (11 dicembre).</b> Nella cartella <i>vast/</i> ci sono due strumenti: "
        "<i>run_3090.py</i>, che sulla macchina fa i controlli nell'ordine del corso, lancia le run con le "
        "impostazioni del PROPOSAL e del lanciatore del corso, riprende da solo dopo un'interruzione e registra "
        "GPU, versioni, tempi persi e impronte; <i>mac_sync.py</i>, che dal Mac manda codice e corpus italiano "
        "(senza la proposta, che ha i nostri dati) e riporta indietro i risultati controllandone le impronte. "
        "I comandi sulla macchina partono via SSH dal Mac, così sulla macchina non ci sono credenziali. "
        "28 test: tra questi una run interrotta e ripresa che finisce con gli stessi pesi di una run senza "
        "interruzioni. Con 23 errori inseriti apposta i test ne hanno scoperti 22 (l'ultimo si controlla dopo "
        "il commit); le prove hanno trovato e fatto correggere tre difetti veri.", note),
      P("<b>Il controllo a ritroso (11 dicembre).</b> Abbiamo ricontrollato tutto il lavoro contro i documenti "
        "del corso. In regola: file del corso intatti, 18 schede delle run con il loro esito, ore T4 che "
        "tornano, nessuna credenziale o dato personale dove non deve stare, citazioni e licenze verificate. "
        "Corretto quello che mancava: (1) le misure fatte il 2 dicembre <i>prima</i> di scegliere il corpus, "
        "come chiede la traccia, erano solo nella chat; ora sono nella scheda <i>source_choice_v1</i>, con gli "
        "script originali rilanciati sugli stessi file, che danno numeri identici; (2) il dato inglese "
        "\"4,66 byte per token\" non aveva una scheda: rimisurato con uno script salvato, il valore giusto è "
        "<b>4,67</b> (il 4,66 contava anche i separatori tra documenti, che non sono testo); (3) nella proposta "
        "il numero di token del dev era ancora quello della v2 (5.000.541 invece di 5.000.022); (4) mancava il "
        "conteggio dei parametri \"deployed\" (uguale agli altri, 146.496.016); (5) lo script di lancio ora "
        "salva anche il rapporto completo della GPU (<i>nvidia-smi -q</i>: limiti di potenza e frequenze). "
        "Nessuna impostazione dell'esperimento cambia. Da scrivere nel report: il task <i>word in context</i> "
        "di Evalita non dichiara una licenza.", note),
      P("<b>Le versioni fissate dei pacchetti (11 dicembre).</b> Lo script di installazione del corso fissa la "
        "versione solo di pochi pacchetti; tutti gli altri arrivano nell'ultima versione del giorno in cui si "
        "installa. Il file <i>vast/constraints_3090.txt</i> elenca le versioni dell'ambiente provato sul Mac il "
        "10 dicembre, e il lanciatore obbliga pip a usare proprio quelle; alla fine controlla le versioni "
        "installate e si ferma se una è diversa. Provato sul Mac: un ambiente ricostruito da zero con il file è "
        "identico a quello provato (84 pacchetti), con gli stessi test e le stesse impronte dei benchmark. "
        "Simulando l'installazione su Linux abbiamo trovato un problema vero: l'indice di PyTorch, da cui il "
        "corso prende torch, non ha tre delle versioni provate (filelock, setuptools, MarkupSafe), quindi "
        "l'installazione si sarebbe fermata; e senza il file la 3090 avrebbe avuto versioni diverse da quelle "
        "provate. Corretto lasciando a pip anche l'indice ufficiale PyPI: torch arriva comunque nella versione "
        "CUDA. Scheda <i>kaggle/runs/constraints_mac_check_v1/</i>.", note),
      P("<b>La procedura per la 3090 (11 dicembre).</b> Il file <i>vast/PROCEDURE.md</i> descrive passo per "
        "passo ogni sessione: come scegliere la macchina su Vast.ai (una sola RTX 3090, a richiesta e non "
        "interrompibile, CUDA 12.8, disco da 100 GB, Ubuntu 24.04 con Python 3.12), l'installazione e i "
        "controlli nell'ordine del corso, le copie di sicurezza sul Mac ogni 30 minuti, cosa fare se la "
        "macchina si guasta, e come chiudere una sessione (copia verificata, poi distruzione della macchina). "
        "Le sessioni previste sono quattro: (1) prova breve e misura del 50B, circa 3 ore; (2) A; (3) B; (4) "
        "C1, C2, D e il test finale; in tutto circa 46–52 ore, circa 9 dollari. Preparandola abbiamo trovato "
        "un buco: per il test finale, su una macchina nuova servono di nuovo i modelli A e B e le loro "
        "valutazioni, ma lo strumento di copia sapeva rimandare una sola run e nessuna valutazione. Ora ne "
        "rimanda quante servono, senza sovrascrivere nulla e controllando le impronte. Cartelle del Mac scelte "
        "l'11 dicembre: <i>~/MiniPLE-TrackF-data/italian_corpus</i> per il corpus italiano (scaricato da Kaggle, "
        "5,6 GB, impronte verificate) e <i>~/MiniPLE-TrackF-data/backup_3090</i> per le copie dei risultati; "
        "Time Machine non è attivo, quindi dopo ogni sessione serve una seconda copia su un disco esterno o un "
        "cloud. Resta da decidere il budget massimo.", note),
      P("<b>Cambio di programma (11 dicembre, sera).</b> Il piano completo richiedeva circa 46–52 ore di 3090 "
        "in quattro noleggi: troppo, sia per il tempo che serve a preparare la presentazione prima della "
        "scadenza (29 dicembre), sia per il costo. Il gruppo ha scelto la versione ridotta: A (solo italiano) e "
        "B (20% di inglese) arrivano a <b>1 miliardo di token</b> (6.103 aggiornamenti) invece di 3, con punti "
        "intermedi a 0,25 e 0,5 miliardi; le prove C1, C2 e D sono tolte. Restano uguali la domanda (A contro "
        "B), le soglie dell'ipotesi, il learning rate (sempre 1× come valore massimo, con la stessa forma), i "
        "dati, le valutazioni e il test finale. La traccia non chiede 3 miliardi né le prove aggiuntive: il "
        "budget di adattamento lo dichiariamo noi e il replay è indicato come facoltativo. Si fa tutto su "
        "<b>un'unica macchina</b>, circa 13–15 ore e circa 2,5 dollari, con una pausa dopo la prova breve per "
        "controllare la velocità vera prima di partire con A e B. Opzioni scartate: 2 miliardi (circa 21–24 "
        "ore) e 1 miliardo senza punti intermedi (circa 11–12 ore; i punti costano solo il 15% in più e danno "
        "una curva). Nel report diremo che non sappiamo cosa succede oltre 1 miliardo e che proviamo una sola "
        "quota di inglese. Aggiornati la proposta, lo script di lancio con i suoi test e la procedura.", note),
      P("<b>La sessione sulla RTX 3090 (11–12 dicembre).</b> Una sola macchina in Belgio (0,246 dollari "
        "l'ora), dalle 23:25 dell'11 alle 13:00 circa del 12 (ora italiana). Installazione e controlli passati; "
        "prova breve con interruzione e ripresa identica (loss 3,0414 prima, 3,0413 dopo); il 50B dà gli stessi "
        "numeri ufficiali (loss inglese 2,7996, benchmark uguali alla quarta cifra). Velocità circa 68.600 "
        "token al secondo, circa il 9% sotto il riferimento. Poi, di fila e senza errori: A (4 ore e 14 minuti), le "
        "sue diramazioni, le valutazioni, B (4 ore e 12 minuti), le sue diramazioni, le valutazioni e il test "
        "finale, usato una sola volta. Spesa <b>3,54 dollari</b> su 9 di massimo. Tutto è copiato e verificato "
        "sul Mac (29 GB, 214 file, 0 differenze), poi la macchina è stata distrutta. Scheda: "
        "<i>vast/records/rtx3090_20261211/RUN.md</i>.", note),
      table([["Modello", "Italiano dev (bpb)", "Inglese (loss)", "HellaSwag", "MultiBLiMP", "Italiano test (bpb)"],
             ["50B (partenza)", "2,216", "2,800", "0,392", "0,564", "2,214"],
             ["A 0,25 / 0,5 / 1 mld", "1,104 / 1,061 / 1,026", "4,333 / 4,445 / 4,483", "0,282", "0,953", "1,022"],
             ["B 0,25 / 0,5 / 1 mld", "1,127 / 1,081 / 1,043", "3,204 / 3,193 / 3,177", "0,320", "0,948", "1,040"]],
            [30, 36, 34, 20, 22, 28]),
      Spacer(1, 3),
      P("Bpb = bit per byte; per bpb e loss più basso è meglio. HellaSwag (inglese) e MultiBLiMP (grammatica "
        "italiana) sono dei modelli a 1 miliardo. <b>La previsione della proposta è confermata</b>, con soglie "
        "fissate prima: con il 20% di inglese la loss inglese sale di 0,38 invece di 1,68 (−78%, serviva almeno "
        "−50%) e l'italiano costa l'1,7% (massimo ammesso 2%). Il margine sull'italiano è stretto. Nel report "
        "vanno ancora le differenze dei benchmark con i loro errori e l'analisi degli errori di MultiBLiMP.", note),
      P("<b>Due cose andate diversamente dalla procedura.</b> (1) Verso le 3:30 la macchina ha cambiato "
        "indirizzo IP: il lavoro è andato avanti, ma per circa 9 ore il Mac non l'ha raggiunta, quindi niente "
        "copie e niente controllo di divergenza. Il controllo è stato rifatto dopo su tutte le loss registrate "
        "e non scatta mai. (2) L'interruzione voluta della prova breve è registrata come «failed (exit 1)» "
        "invece che «interrupted»; la ripresa ha funzionato e il codice non è stato cambiato durante la "
        "sessione, per non rifare i controlli.", note),
      Spacer(1, 6),
      KeepTogether([P("Passo 7 — Grafici, analisi e presentazione (13–18 dicembre)", h2),
      P("<b>Seconda copia (13 dicembre).</b> Dei risultati della 3090 (29 GB) è stata fatta una seconda copia "
        "di sicurezza, oltre a quella in <i>~/MiniPLE-TrackF-data/backup_3090</i> sul Mac.", note)]),
      P("<b>I grafici (14–15 dicembre).</b> Lo script nuovo <i>analysis/make_plots.py</i> legge i risultati "
        "salvati della 3090 e fa 5 grafici, in italiano e in inglese, più una versione compatta per le slide: "
        "(1) italiano e inglese durante l'addestramento; (2) il compromesso, con l'italiano su un asse e "
        "l'inglese sull'altro; (3) i benchmark inglesi; (4) i benchmark italiani, con scritto sotto ognuno se è "
        "nato in italiano o tradotto; (5) la loss di addestramento. Le barre d'errore sono di ±1 errore "
        "standard e una linea tratteggiata segna il livello del caso. I numeri di ogni grafico sono salvati "
        "anche in tabelle (<i>analysis/plots/data/</i>), come chiede il corso.", note),
      P("<b>Due analisi per la presentazione (13–17 dicembre).</b> (1) Global PIQA ha solo 100 domande, quindi "
        "abbiamo confrontato i modelli domanda per domanda (test di McNemar): B contro 50B 26 a 9 (p = 0,006), "
        "A contro 50B 25 a 12 (p = 0,047), A contro B nessuna differenza significativa. (2) Caso di fallimento, "
        "Evalita sentiment: A e B rispondono \"positivo\" al 64–99% dei tweet (secondo il prompt), mentre i "
        "positivi sono il 16%, e B non dice quasi mai \"negativo\"; il punteggio scende sotto il caso. Il "
        "modello ha imparato la lingua, non il compito. Questi due calcoli erano stati fatti a parte; il 28 "
        "dicembre sono stati rifatti con uno script salvato (<i>analysis/benchmark_stats.py</i>), che ridà "
        "esattamente gli stessi numeri.", note),
      P("<b>La presentazione (14–18 dicembre).</b> 8 slide in inglese, al massimo 8 minuti, lunedì 21 "
        "dicembre, con il template della Sapienza (LaTeX). Ordine: problema e ipotesi, dati, esperimento, "
        "andamento durante l'addestramento, benchmark inglesi, benchmark italiani, risultati. Contiene quello "
        "che il corso chiede alla dimostrazione: l'ipotesi (slide 2), una valutazione riproducibile (slide 4: "
        "un comando, modello identificato dall'impronta, dati fissati) e un caso di fallimento (slide 7). I "
        "file sono fuori dalla repo, in <i>~/Desktop/Presentation</i>.", note),
      P("<b>Decisione del gruppo: l'ablation (18 dicembre).</b> Il report chiede un'ablation. Faremo C1 (10% "
        "di inglese) e C2 (40%), identiche ad A e B in tutto il resto, a 1 miliardo di token, <b>dopo la "
        "presentazione</b>; la slide 2 lo annuncia come prossimo passo. Stima: una nuova 3090, circa 10–11 ore, "
        "2,5–3 dollari (credito rimasto 6,46 dollari, cioè 5,46 sotto il massimo di 9). La prova D (solo testo "
        "web) resta fuori per ora. La proposta, lo script di lancio e i suoi test si aggiornano quando "
        "l'ablation si fa davvero.", note),
      P("<b>Riesame del progetto (18 dicembre).</b> Ricontrollato il lavoro contro i documenti del corso e le "
        "slide della challenge (<i>MiniPLE_Challenge.pdf</i>). Trovata e corretta la frase sul tokenizer "
        "(pagine 1 e 4): le regole non vietano di cambiarlo. <b>Ancora da fare entro il 29 dicembre:</b> "
        "l'ablation; il report e <i>result.json</i>; il modello da consegnare con impronta e istruzioni per "
        "caricarlo; gli esempi di errore di MultiBLiMP; le differenze dei benchmark con i loro errori; i due "
        "calcoli qui sopra in uno script salvato; la nota sulla licenza del task <i>word in context</i>. "
        "(Al 28 dicembre è tutto fatto tranne il report; il modello va nella Release di GitHub.)", note),
      P("<b>Presentazione fatta e ablation preparata (21 dicembre).</b> Presentazione svolta lunedì 21. Poi il "
        "gruppo ha deciso, un punto alla volta, come fare l'ablation: (1) C1 (10% di inglese) e C2 (40%) sono "
        "uguali a B in tutto tranne la quota di inglese, 1 miliardo di token, senza diramazioni; (2) sulla nuova "
        "macchina si rivaluta prima B già addestrato, per controllare che una macchina diversa dia gli stessi "
        "numeri; (3) solo dev, il test italiano resta usato una volta sola su 50B, A e B; (4) anche i benchmark "
        "italiani su C1 e C2. Aggiornati lo script di lancio e i suoi test, la proposta (ablazioni, voce del 21 "
        "dicembre, righe del registro) e la procedura (nuova sezione \"Session 2\", con una cartella di copia "
        "nuova, <i>backup_3090_ablation</i>, per non sovrascrivere i risultati di dicembre). Stima: circa 10–11 "
        "ore, 2,5–3,5 dollari, dentro il massimo di 9.", note),
      P("<b>Ablation fatta (21–22 dicembre).</b> Seconda 3090 noleggiata su Vast.ai, in Austria (la prima, in "
        "Macedonia del Nord, non è partita ed è stata distrutta subito). La scheda era limitata a 200 W dal "
        "proprietario (a dicembre 300): il gruppo ha scelto di continuare. Il gruppo doveva uscire e il Mac è "
        "rimasto spento, quindi è partita tutta la catena insieme (controlli, B rivalutato, C1, C2) alle 13:03 "
        "UTC del 21, finita senza errori alle 03:10 UTC del 22. <b>B rivalutato è identico a dicembre</b> "
        "(tutti i numeri, anche le risposte dei benchmark italiani): la macchina nuova dà gli stessi risultati. "
        "Risultati sul dev (bits per byte italiano / loss inglese; più bassi è meglio): A 0% 1,0259 / 4,4829; "
        "<b>C1 10% 1,0334 / 3,3133</b>; B 20% 1,0432 / 3,1766; <b>C2 40% 1,0683 / 3,0534</b>. Più inglese "
        "nel mix protegge di più l'inglese e costa un po' di più in italiano (C2: +4,1% rispetto ad A). "
        "Training più lento del 37% (6,4–6,6 ore a run invece di 4,2). Copia verificata sul Mac "
        "(<i>backup_3090_ablation</i>), poi macchina distrutta. Spesa 5,04 dollari, più della stima, per la "
        "scheda lenta e circa 5 ore di macchina ferma dopo la fine, di notte: <b>totale 8,59 dollari su 9</b>, "
        "non c'è spazio per altro sulla 3090. Scheda <i>vast/records/rtx3090_20261221/</i>; proposta aggiornata "
        "(registro e voce del 22 dicembre).", note),
      P("<b>Analisi dell'ablation e preparazione della consegna (28 dicembre).</b> Risultati discussi nel "
        "gruppo. Quanto inglese si salva per ogni unità di italiano persa, partendo da A: <b>C1 circa 155</b>, B "
        "circa 76, C2 circa 34. Il primo 10% di inglese fa quasi tutto il lavoro. I benchmark però raccontano "
        "di più: confrontando i modelli domanda per domanda (test appaiati, nuovo script "
        "<i>analysis/benchmark_stats.py</i>), tra A e B non c'è nessuna differenza sui benchmark italiani "
        "(Evalita a parte, dove contano le risposte sbilanciate); in inglese i benchmark continuano a salire "
        "fino al 40%; l'unica differenza italiana chiara dell'ablation è la grammatica (MultiBLiMP), dove C1 "
        "sbaglia meno di B e C2 (120 coppie su 2.999 contro 155 e 169). Quindi C1 è il più efficiente sulla "
        "loss, ma non si può dire che sia il compromesso migliore in assoluto. Fatti e messi nella repo: i "
        "grafici 6–8 dell'ablation (anche in versione da slide; i grafici 1–5 restano quelli della "
        "presentazione), lo script delle analisi con 14 test, il <i>README</i> principale (risultati, comandi "
        "per rifare tutto, modelli, licenze) e i <i>result.json</i> del corso per A, B, C1 e C2, compilati da "
        "uno script che legge le schede. Il task <i>word in context</i> non dichiara nessuna licenza (scritto "
        "nel README). <b>Consegna</b> (dal form del corso): nomi, report di 2 pagine con il template "
        "fornito, slide e link a una repo GitHub <b>pubblica</b>. Deciso dal gruppo: nomi sì, matricole no; "
        "la storia dei commit si ripulisce in una copia (via matricole ed email), la repo del Mac resta "
        "com'è; i 4 modelli (A, B, C1, C2) nella Release di GitHub, così come sono. Il report si scrive per "
        "ultimo.", note)]

s += [KeepTogether([P("Problemi incontrati e lezioni", h1),
      table([["Problema", "Causa", "Soluzione / lezione"],
             ["Notebook del corpus fallito subito", "Kaggle ha già installato un pacchetto chiamato "
              "<i>tests</i> che nascondeva i nostri test", "Cercare i test per percorso "
              "(<i>unittest discover -s tests</i>)"],
             ["Il log del corpus sembrava fermo a 0%", "La barra di avanzamento si aggiorna sulla stessa riga e "
              "Kaggle non la mostra", "Nei notebook stampiamo righe normali con l'ora"],
             ["Preparazione del corpus lenta (quasi 2 ore)", "La CPU di Kaggle è circa 4 volte più lenta del "
              "Mac", "Non ripreparare i dati sulla 3090: scaricarli e controllare le impronte"],
             ["Benchmark, 1° tentativo fermato dai test", "Il test era stato provato solo sul Mac, senza GPU",
              "Test corretto e provato anche simulando una GPU; aggiunto un test che usa la GPU vera"],
             ["Benchmark, 2° tentativo fermato dai test", "Kaggle ha dato al notebook la versione precedente "
              "del codice, appena caricata", "Il notebook controlla le impronte del codice prima di partire"],
             ["Mancava la storia del codice (scoperto il 6 dicembre)", "La cartella non era sotto controllo "
              "di versione; nel registro mancavano comandi e versione del codice, richiesti dal corso", "Archivio "
              "git ricostruito e verificato file per file con Kaggle; una scheda per esecuzione; si carica su "
              "Kaggle solo codice salvato"],
             ["Un notebook lanciato senza il via del gruppo", "Il prossimo passo era stato indicato, ma non "
              "autorizzato", "Ogni esecuzione parte solo dopo un sì esplicito"],
             ["Prova di funzionamento in coda per 8 ore e mezza", "Le T4 gratuite erano tutte occupate (sabato "
              "pomeriggio)", "L'attesa non consuma ore di GPU; Kaggle non dice quanto manca. Per il pilota "
              "conviene lanciare presto e non aspettare risultati in giornata"],
             ["Il limite di 3,5 del pilota non era giustificabile (notato il 7 dicembre)", "Era una cifra tonda "
              "scelta prima, senza legarla a un riferimento", "Le soglie si legano a un riferimento esistente "
              "(per esempio i modelli del corso) e si dichiara apertamente come sono state scelte"],
             ["Prima prova dei benchmark italiani su Kaggle fermata dai test (10 dicembre)",
              "Un test leggeva la proposta, che "
              "non carichiamo su Kaggle (nomi e matricole); sul Mac il file c'era e il test passava",
              "Il test salta quel confronto se il file manca. Lezione: provare i test anche sulla copia del codice "
              "che va su Kaggle, prima di usare la GPU"],
             ["Seconda prova dei benchmark italiani su Kaggle fermata dal controllo delle domande (10 dicembre)",
              "Kaggle ha pandas 2, il Mac pandas 3: 16 numeri di una colonna non usata di MultiBLiMP letti con "
              "un'ultima cifra diversa, quindi impronta diversa anche se le domande erano identiche",
              "L'impronta arrotonda i decimali a 12 cifre. Lezione: rifare sul Mac l'ambiente di Kaggle (stesse "
              "versioni) e provare tutto lì prima di lanciare"],
             ["I modelli del pilota non si aprono con Python 3.12 (trovato sul Mac il 10 dicembre, prima della 3090)",
              "Nel checkpoint ci sono i percorsi delle cartelle, salvati in un formato che dipende dalla versione di "
              "Python (Kaggle 3.13, 3090 3.12)",
              "Corretto l'11 dicembre: i percorsi si salvano come testo (test nuovo). Lezione: "
              "ricreare sul Mac anche l'ambiente della 3090 prima di noleggiarla"],
             ["Contatto con la 3090 perso per circa 9 ore (12 dicembre, notte)",
              "La macchina ha cambiato indirizzo IP pubblico; porta e chiave sono rimaste uguali e il lavoro è "
              "continuato",
              "Nuovo indirizzo letto dalla console di Vast.ai, chiave dell'host confrontata. Lezione: se la porta "
              "non risponde, guardare subito l'indirizzo nella console invece di aspettare"],
             ["Prima 3090 della seconda sessione non partita (21 dicembre)",
              "Docker Hub non rispondeva (timeout) mentre la macchina scaricava l'immagine",
              "Distrutta subito (circa 1 centesimo) e noleggiata un'altra macchina, di un altro host"],
             ["Nessuna copia né controllo per circa 6 ore e mezza (21 dicembre)",
              "Il gruppo doveva uscire e il Mac è rimasto spento; la catena è partita tutta insieme",
              "Al rientro: controllo di B (identico), copie ogni 30 minuti, regola della divergenza applicata a "
              "tutte le loss (mai scattata). Scostamento annotato nella proposta"],
             ["Spesa della seconda sessione 5,04 dollari invece di 2,5–3,5",
              "Scheda limitata a 200 W (37% più lenta) e macchina rimasta accesa circa 5 ore dopo la fine, "
              "di notte",
              "Lezione: guardare il limite di potenza appena accesa la macchina e mettere in conto più ore; far "
              "finire le catene quando qualcuno può distruggere la macchina"]],
            [45, 62, 63])]),
      Spacer(1, 3),
      P("In tutti i casi le protezioni hanno funzionato: nessun numero è stato prodotto con codice non "
        "verificato.", note),

      KeepTogether([P("Codice aggiunto o modificato nella repo", h1),
      table([["File", "Nuovo / modificato", "A che cosa serve", "Test (in <i>tests/</i>)"],
             ["<i>prepare_italian_data.py</i>", "nuovo", "costruisce il corpus italiano; con "
              "<i>--benchmark-texts</i> toglie i documenti che contengono domande dei benchmark",
              "12 test"],
             ["<i>scripts/collect_benchmark_texts.py</i>", "nuovo", "raccoglitore: fa la lista delle domande "
              "(con risposta giusta) degli 11 benchmark italiani, da cercare nel corpus", "6 test"],
             ["<i>scripts/evaluate_loss_it.py</i>", "nuovo", "loss e bits per byte sul dev italiano (il test "
              "solo con <i>--allow-test</i>); con <i>--english</i> anche la loss inglese",
              "5 test"],
             ["<i>scripts/evaluate.py</i>", "modificato", "opzioni <i>--attn</i> e <i>--dtype</i> per i benchmark "
              "su qualsiasi scheda; default invariati", "5 test"],
             ["<i>adapt_italian.py</i>", "nuovo", "fa ripartire il 50B sull'italiano con la quota di inglese "
              "scelta (decisioni 1–5 del passo 3)", "11 test"],
             ["<i>scripts/evaluate_it_benchmarks.py</i>", "nuovo", "gli 11 benchmark italiani (41 compiti), "
              "con controllo delle domande e livello del caso", "13 test"],
             ["<i>vast/run_3090.py</i>, <i>vast/mac_sync.py</i>", "nuovi (fuori da <i>miniple-challenge/</i>)",
              "lancio di tutto sulla 3090; copie tra Mac e macchina controllate con le impronte",
              "24 + 9 test (in <i>vast/</i>)"],
             ["<i>analysis/make_plots.py</i>", "nuovo (fuori da <i>miniple-challenge/</i>)",
              "i grafici e le tabelle dei loro numeri (dal 28 dicembre anche i grafici 6–8 dell'ablation)", "—"],
             ["<i>analysis/benchmark_stats.py</i>", "nuovo (fuori da <i>miniple-challenge/</i>)",
              "confronti domanda per domanda tra modelli, caso di fallimento di Evalita, errori di MultiBLiMP",
              "14 test (in <i>analysis/</i>)"],
             ["<i>analysis/make_result_json.py</i>", "nuovo (fuori da <i>miniple-challenge/</i>)",
              "compila i <i>result.json</i> del corso leggendo le schede delle run", "—"],
             ["<i>README.md</i>", "nuovo (cartella principale)", "la prima pagina della repo su GitHub", "—"],
             ["<i>templates/result*.json</i>", "compilati", "i dati di ogni modello nel formato del corso", "—"],
             ["<i>docs/SETUP.md</i>", "modificato", "due righe che spiegano le nuove opzioni", "—"],
             ["<i>templates/PROPOSAL.md</i>", "compilato", "la proposta dell'esperimento per il professore", "—"]],
            [50, 26, 70, 24])]),
      Spacer(1, 3),
      P("I file originali della challenge che non compaiono qui non sono stati toccati. Tutti i test della "
        "repo passano.", note),

      KeepTogether([P("Dove trovare le cose", h1),
      table([["Che cosa", "Dove"],
             ["Codice (versione di riferimento)", "<i>MiniPLE-TrackF/miniple-challenge/</i> sul Mac"],
             ["Storia del codice", "archivio git locale in <i>MiniPLE-TrackF/</i>: etichetta <i>upstream-99aa2da</i> "
              "= codice del corso; <i>kaggle-code-v1…v10</i> = ogni versione caricata su Kaggle; dal pilota "
              "<i>run/&lt;nome&gt;</i> per ogni lancio; <i>vast-code-v1</i> e <i>vast-code-v2</i> = il codice "
              "delle due sessioni sulla 3090"],
             ["Notebook Kaggle (sorgenti)", "<i>MiniPLE-TrackF/kaggle/</i>: <i>setup</i>, <i>data_it</i> (corpus), "
              "<i>eval_before</i> (loss), <i>bench_before</i> (benchmark), <i>smoke_adapt</i> (prova), "
              "<i>pilot_lr</i> (pilota), <i>data_it_v3</i> (corpus ripulito), <i>eval_50b_dev_v3</i> (50B sul nuovo "
              "dev)"],
             ["Log e risultati di ogni esecuzione", "<i>MiniPLE-TrackF/kaggle/runs/</i>, una cartella per "
              "tentativo, compresi quelli falliti, con la scheda <i>RUN.md</i> (scopo, versione del codice, "
              "comandi esatti, risultato, decisione) e il sorgente esatto del notebook"],
             ["Risultati finali della RTX 3090", "scheda e file piccoli in <i>MiniPLE-TrackF/vast/records/"
              "rtx3090_20261211/</i> (A, B) e <i>rtx3090_20261221/</i> (C1, C2); i checkpoint in "
              "<i>~/MiniPLE-TrackF-data/backup_3090</i> (29 GB) e <i>backup_3090_ablation</i> (14 GB) sul Mac"],
             ["Grafici e loro numeri", "<i>MiniPLE-TrackF/analysis/plots/</i> (<i>it</i>, <i>en</i>, "
              "<i>en_slides</i>; tabelle in <i>data/</i>), fatti da <i>analysis/make_plots.py</i>"],
             ["Analisi dei benchmark", "<i>MiniPLE-TrackF/analysis/stats/</i>, fatte da "
              "<i>analysis/benchmark_stats.py</i>"],
             ["Riassunto per chi apre la repo", "<i>MiniPLE-TrackF/README.md</i>; dati di ogni modello in "
              "<i>miniple-challenge/templates/result.json</i> (B) e <i>result_A / _C1 / _C2.json</i>"],
             ["Presentazione (21 dicembre)", "<i>~/Desktop/Presentation/</i>, fuori dalla repo"],
             ["Corpus italiano (circa 6 GB)", "output del notebook Kaggle <i>miniple-track-f-data-it-v3</i> (quello "
              "in uso); il precedente è in <i>miniple-track-f-data-it</i>"],
             ["Questo documento", "generato da <i>MiniPLE-TrackF/avanzamento/genera_avanzamento.py</i>"]],
            [55, 115])]),
      PageBreak()]

# ============================================================================================= #
s += [P("Glossario", h1),
      table([["Parola", "Significato"],
             ["Token / tokenizer", "Il pezzetto di testo che il modello legge (una parola o un pezzo di parola) "
                                   "e lo strumento che spezza il testo in token."],
             ["Loss", "Quanto il modello sbaglia nell'indovinare il token successivo. Più bassa è, meglio è."],
             ["Bits per byte", "La loss contata per carattere invece che per token: serve a confrontare le lingue."],
             ["Accuratezza (grezza / normalizzata)", "Percentuale di risposte giuste. Nella normalizzata il "
                                   "punteggio di ogni opzione è diviso per la sua lunghezza, così le risposte "
                                   "lunghe non sono svantaggiate."],
             ["F1", "Voto per esami con risposte sbilanciate: guarda quanti casi \"sì\" il modello trova e quanti "
                    "dei suoi \"sì\" sono giusti. Chi risponde sempre \"no\" prende 0."],
             ["Checkpoint", "Il file del modello salvato."],
             ["Train / dev / test", "Dati per addestrare / per controllare durante il lavoro / per il voto "
                                    "finale (si usa una volta)."],
             ["Learning rate", "Quanto è grande ogni correzione dei pesi. Segue una curva: riscaldamento (sale), "
              "tratto costante, discesa finale fino a zero."],
             ["Replay", "Testo inglese rimescolato all'italiano per non far dimenticare l'inglese."],
             ["Benchmark", "Domande a scelta multipla con risposta nota; il punteggio è la quota di risposte "
                           "giuste."],
             ["Impronta (sha256)", "Codice calcolato dal contenuto di un file: se cambia anche un byte, cambia. "
                                   "Dimostra che due file sono identici."],
             ["Seme", "Numero di partenza delle scelte casuali: stesso seme, stesso risultato."],
             ["fp32 / fp16 / bf16", "Precisione dei calcoli: fp32 è la più precisa e lenta; bf16 è quella della "
                                    "3090, fp16 quella che la T4 sa fare bene."],
             ["FlashAttention / sdpa", "Due modi di calcolare l'attenzione del modello: il primo è più veloce ma "
                                       "solo su schede recenti, il secondo funziona ovunque."],
             ["Kaggle: notebook / dataset", "Programma eseguito sulle macchine di Kaggle / file caricati su "
                                            "Kaggle."]],
            [42, 128]),
      Spacer(1, 6),
      KeepTogether([
          P("Registro degli aggiornamenti", h1),
          table([["Data", "Modifica"],
                 ["2 dicembre 2026", "Passi 0, 1 e 2 completati e documentati (passo 2 come prova su Kaggle). "
                                     "Documento riorganizzato per chi non ha seguito il lavoro passo per passo."],
                 ["5 dicembre 2026", "Verificati i valori inglesi ufficiali del 50B su GitHub e confrontati con "
                                     "i nostri: tutto coincide entro il margine d'errore. Aggiunte le spiegazioni della loss italiana "
                                     "e di come il tokenizer spezza l'italiano."],
                 ["5 dicembre 2026", "Passo 3 avviato (discussione): stime dei tempi, prova di funzionamento e "
                                     "pilota spiegati; decisione 1 presa: script nuovo. Decisione 2 presa: pesi del 50B, "
                                     "optimizer nuovo. Decisione 3 presa: replay con il mix finale del 50B."],
                 ["5 dicembre 2026", "Decisione 4 presa: stesso totale di token. Piano delle prove condiviso. "
                                     "Compilata la proposta in templates/PROPOSAL.md."],
                 ["5 dicembre 2026", "Decisione 5 presa: curva del learning rate con riscaldamento di 10 milioni di "
                                     "token, discesa sull'ultimo 20%, valore massimo scelto nel pilota (1×, ½×, ¼×), "
                                     "calcolo completo delle probabilità. Stima 3090 aggiornata a circa 44–52 ore. "
                                     "Proposta (templates/PROPOSAL.md) aggiornata di conseguenza."],
                 ["5 dicembre 2026", "Piano dello script approvato (mescolare sequenza per sequenza; misure veloci "
                                     "su 256 sequenze italiane e 128 inglesi). Scritti adapt_italian.py e 9 test, "
                                     "verificati sul Mac (70 test della repo tutti passati). "
                                     "Proposta corretta: mix sequenza per sequenza, riscaldamento di 62 aggiornamenti."],
                 ["5 dicembre 2026", "Prova di funzionamento su Kaggle riuscita (dopo 8 ore e mezza di coda): "
                                     "blocchi da 5, 13,5 GB, circa 6.700 token/s, fp16 senza problemi, ripresa e "
                                     "ramo funzionanti. Passo 3 completato."],
                 ["6 dicembre 2026", "Proposta aggiornata con i risultati della prova di funzionamento (memoria, "
                                     "velocità, ore di GPU usate: circa 0,8 su Kaggle) e tempo stimato del pilota "
                                     "(circa 75 minuti per prova)."],
                 ["6 dicembre 2026", "Pilota impostato: tre valori del learning rate (1×, ½×, ¼×) con le "
                                     "aggiunte a–d, senza il confronto 0% / 20%; circa 5 ore di GPU. Non ancora "
                                     "lanciato. Nuova regola: ogni scelta tracciata e codice/contesto di ogni "
                                     "esecuzione ricostruibili."],
                 ["6 dicembre 2026", "Tracciabilità sistemata: archivio git locale ricostruito (codice del corso + "
                                     "le 5 versioni caricate su Kaggle, verificate file per file), schede delle 8 "
                                     "esecuzioni con comandi esatti e sorgente del notebook, script di caricamento "
                                     "che accetta solo codice salvato. Proposta: cartelle delle esecuzioni nel "
                                     "registro, articoli citati con la versione esatta, limite sulla messa a punto "
                                     "del learning rate dichiarato. Riletta tutta la documentazione del corso."],
                 ["6 dicembre 2026", "Il professore conferma: T4 per le prove, risultati finali su 3090. Lo script "
                                     "registra anche la memoria riservata (10 test). Proposta aggiornata: pilota "
                                     "come deciso, strumento ufficiale per la loss inglese sulla 3090, benchmark "
                                     "italiani nativi e controllati contro il corpus, sezione dei cambi di piano."],
                 ["6 dicembre 2026", "Notebook del pilota scritto (kaggle/pilot_lr/) e provato sul Mac senza GPU "
                                     "con 6 prove (regola di scelta e flusso completo simulato). Non ancora "
                                     "lanciato: serve il via del gruppo."],
                 ["6 dicembre 2026", "Nomi del gruppo nella proposta (Francesco Puliti, Sara Marini); la proposta "
                                     "non viene caricata su Kaggle (dati personali). Nuovo token Kaggle. Controlli "
                                     "finali passati (77 test, nessun segreto nell'archivio). Codice caricato come "
                                     "versione 6 e verificato; pilota lanciato all'01:13 senza coda (etichetta "
                                     "run/pilot_lr_v1)."],
                 ["7 dicembre 2026", "Pilota finito senza errori (circa 5,3 ore di GPU). Risultati discussi nel "
                                     "gruppo, che ha confermato il learning rate <b>1×</b>. Chiarito e scritto "
                                     "nella proposta il ruolo del limite di 3,5. Risultati, scheda e impronte "
                                     "dei 3 modelli salvati in kaggle/runs/pilot_lr_v1/; proposta aggiornata "
                                     "(registro, memoria, ore Kaggle, cambi di piano). Passo 4 completato."],
                 ["7 dicembre 2026", "Passo 5 avviato: riletti regole e slide del corso sui benchmark italiani "
                                     "(serve un elenco fisso e adatto, non tutto). Il gruppo ha scelto l'opzione 1: "
                                     "6 task di Evalita-LLM, MultiBLiMP, Global PIQA, più XCOPA, HellaSwag e "
                                     "ARC-Challenge tradotti. Elenco con versioni dei dati scritto nella proposta."],
                 ["7 dicembre 2026", "Esempi di errore da MultiBLiMP con regola di scelta fissata prima (conteggio "
                                     "per tipo, 2 esempi a caso per tipo); deciso di non fare testi generati. "
                                     "Scritto nella proposta."],
                 ["7 dicembre 2026", "Controllo di contaminazione deciso (opzione C): tutti i benchmark contro "
                                     "train, dev e test; ogni documento contaminato tolto e corpus ripreparato prima "
                                     "della 3090. Scritto nella proposta."],
                 ["7 dicembre 2026", "Scritto il codice del controllo (raccoglitore + opzione della preparazione, "
                                     "12 test nuovi, 82 test in tutto). Lista delle 19.525 domande fatta; per "
                                     "MultiBLiMP si usa la frase originale (proposta corretta). Contati i documenti "
                                     "da togliere su un campione: 0,09%, quasi tutti per 4 frasi comuni; regola "
                                     "lasciata com'è (gruppo). Scheda kaggle/runs/decon_count_v1/."],
                 ["7–9 dicembre 2026", "Corpus rifatto su Kaggle con il controllo di contaminazione (circa 3 ore "
                                     "di CPU): 2.355 documenti tolti, train sempre di 3 miliardi di token, tutti "
                                     "i confronti con il corpus precedente superati. Il 9 dicembre il gruppo lo "
                                     "ha adottato; proposta aggiornata (nuove impronte, registro, cambi di "
                                     "piano). Scheda kaggle/runs/data_it_v3/."],
                 ["9 dicembre 2026", "50B rimisurato sul nuovo dev (T4, 21 minuti): 2,2155 bits per byte, loss "
                                     "4,2211, inglese 2,7964; il controllo sul dev vecchio ridà esattamente i "
                                     "numeri del 2 dicembre. Proposta aggiornata (punto di partenza, registro, ore "
                                     "Kaggle circa 6,5). Scheda kaggle/runs/eval_50b_dev_v3/."],
                 ["9 dicembre 2026", "Decise le 6 regole dello script dei benchmark italiani (struttura, righe "
                                     "per domanda, metriche e voto principale, controllo delle domande, test, "
                                     "prima prova su Kaggle con 50B e pilota). Scritte nella proposta."],
                 ["10 dicembre 2026", "Script dei benchmark italiani scritto (11 test, 22 errori inseriti apposta "
                                      "tutti trovati) e provato sul Mac: impronte delle domande fissate, tutti i "
                                      "41 compiti funzionano. Scheda kaggle/runs/bench_it_mac_check_v1/."],
                 ["10 dicembre 2026", "Prima prova completa su Kaggle fermata dopo 6 minuti da un test che leggeva "
                                      "la proposta (non caricata su Kaggle). Test corretto e provato sul Mac anche "
                                      "sulla copia di Kaggle; prova registrata come fallita. Scheda "
                                      "kaggle/runs/bench_it_check_v1/."],
                 ["10 dicembre 2026", "Seconda prova su Kaggle fermata dopo 8 minuti dal controllo delle domande "
                                      "(MultiBLiMP: pandas 2 su Kaggle, pandas 3 sul Mac). Impronta corretta; "
                                      "ambiente di Kaggle ricreato sul Mac e controlli ripetuti lì. Scheda "
                                      "kaggle/runs/bench_it_check_v2/."],
                 ["10 dicembre 2026", "Terza prova su Kaggle riuscita (1 ora e 46 minuti): 50B e 3 modelli del "
                                      "pilota su tutte le domande, circa 24 minuti per modello. MultiBLiMP "
                                      "distingue i modelli (50B 56%, pilota 1× 81%); quasi tutto il resto al caso. "
                                      "Ore Kaggle circa 8,5. Scheda kaggle/runs/bench_it_check_v3/."],
                 ["10 dicembre 2026", "Ambiente della RTX 3090 ricreato sul Mac (Python 3.12, torch 2.8): test, "
                                      "impronte, prove dei benchmark e loss identici all'ambiente di Kaggle. Trovati "
                                      "due punti da sistemare prima del noleggio (modelli di Kaggle non apribili con "
                                      "Python 3.12; pacchetti non fissati). Scheda kaggle/runs/env_3090_mac_check_v1/."],
                 ["11 dicembre 2026", "Scelta Vast.ai per la 3090 (proposta aggiornata). Corretto adapt_italian.py: "
                                      "i percorsi nei checkpoint si salvano come testo, così si aprono con ogni "
                                      "versione di Python (test nuovo; ripresa da 3.13 a 3.12 provata)."],
                 ["11 dicembre 2026", "Proposta riletta contro i documenti del corso: risultati inglesi indicati "
                                      "come misure sul set di sviluppo, scadenza del 29 dicembre annotata. Misurate "
                                      "le statistiche del tokenizer e del corpus (scheda "
                                      "kaggle/runs/tokenizer_stats_v1/)."],
                 ["11 dicembre 2026", "Chiave SSH creata e caricata su Vast.ai. Scritto e provato lo script di "
                                      "lancio per la 3090 (cartella vast/): 28 test, nessun noleggio ancora."],
                 ["11 dicembre 2026", "Controllo a ritroso di tutto il lavoro. Registrate le misure del 2 dicembre "
                                      "per la scelta del corpus, rilanciate con risultati identici (scheda "
                                      "kaggle/runs/source_choice_v1/); dato inglese corretto da 4,66 a 4,67 byte "
                                      "per token; due numeri della proposta corretti; rapporto completo della GPU "
                                      "nello script di lancio."],
                 ["11 dicembre 2026", "Preparato e provato sul Mac il file con le versioni fissate dei pacchetti "
                                      "per la 3090 (vast/constraints_3090.txt): ambiente identico a quello provato; "
                                      "trovato e corretto un blocco dell'installazione di torch su Linux. Scheda "
                                      "kaggle/runs/constraints_mac_check_v1/."],
                 ["11 dicembre 2026", "Scritta la procedura per le sessioni sulla 3090 (vast/PROCEDURE.md); lo "
                                      "strumento di copia ora rimanda più run e anche le valutazioni, per il test "
                                      "finale."],
                 ["11 dicembre 2026", "Scelte le cartelle del Mac per corpus e copie (~/MiniPLE-TrackF-data); "
                                      "scaricato da Kaggle il corpus italiano data_it_v3 (5,6 GB), impronte "
                                      "identiche a quelle della proposta."],
                 ["11 dicembre 2026", "Cambio di programma deciso dal gruppo: A e B fino a 1 miliardo di token "
                                      "(punti a 0,25 e 0,5), niente C1, C2, D; tutto su un'unica macchina, circa "
                                      "13–15 ore. Aggiornati proposta, script di lancio, test e procedura."],
                 ["11 dicembre 2026", "Budget approvato dal gruppo: 10 dollari di credito su Vast.ai, senza "
                                      "ricarica automatica; spesa massima 9 dollari (stima prudente circa 7)."],
                 ["11 dicembre 2026", "Noleggiata la RTX 3090 su Vast.ai (Belgio, 0,246 dollari l'ora). Fasi 1 e 2: "
                                      "installazione, controlli, prova breve con ripresa, 50B identico ai valori "
                                      "ufficiali. Via del gruppo per A e B."],
                 ["12 dicembre 2026", "A e B finiti con diramazioni, valutazioni e test finale, senza errori. "
                                      "Previsione confermata (inglese −78%, italiano +1,7%). Copia verificata sul "
                                      "Mac, macchina distrutta; spesa 3,54 dollari. Scheda vast/records/"
                                      "rtx3090_20261211/; proposta aggiornata."],
                 ["13 dicembre 2026", "Seconda copia di sicurezza dei risultati della 3090."],
                 ["14–15 dicembre 2026", "Grafici dei risultati della 3090 (analysis/make_plots.py), in italiano e "
                                         "in inglese, più la versione per le slide, con le tabelle dei numeri."],
                 ["13–17 dicembre 2026", "Analisi per la presentazione: confronto domanda per domanda su Global "
                                         "PIQA (McNemar) e caso di fallimento di Evalita sentiment (calcoli da "
                                         "salvare in uno script per il report)."],
                 ["14–18 dicembre 2026", "Presentazione del 21 dicembre: 8 slide in inglese, template Sapienza."],
                 ["18 dicembre 2026", "Decisione del gruppo: ablation C1 (10%) e C2 (40%) a 1 miliardo di token "
                                      "dopo la presentazione, per il report; annunciata nella slide 2. Proposta e "
                                      "script si aggiornano quando si fa. Riesame del progetto contro i documenti "
                                      "del corso."],
                 ["18 dicembre 2026", "Corretta la frase sul tokenizer (pagine 1 e 4): le regole non vietano di "
                                      "cambiarlo. Il corso lo tiene fisso perché i punteggi restino confrontabili "
                                      "(slide 14 di MiniPLE_Challenge.pdf); la traccia F chiede di usare prima "
                                      "quello del corso e permette di cambiarlo come esperimento avanzato a parte "
                                      "(docs/TRACKS.md). Noi teniamo quello del corso."],
                 ["21 dicembre 2026", "Presentazione fatta. Decisi i dettagli dell'ablation C1/C2 (uguali a B "
                                      "tranne la quota, rivalutazione di B sulla nuova macchina, solo dev, anche "
                                      "benchmark italiani); aggiornati script di lancio, test, proposta e "
                                      "procedura."],
                 ["21–22 dicembre 2026", "Ablation fatta sulla seconda 3090 (Austria, 200 W): B rivalutato identico "
                                         "a dicembre; C1 e C2 a 1 miliardo di token, valutati (dev e benchmark "
                                         "italiani). Copia verificata, macchina distrutta; spesa 5,04 dollari, "
                                         "totale 8,59 su 9. Scheda vast/records/rtx3090_20261221/; proposta "
                                         "aggiornata."],
                 ["28 dicembre 2026", "Ablation analizzata nel gruppo (C1 il più efficiente sulla loss; benchmark "
                                      "italiani quasi uguali, grammatica a favore di C1). Nella repo: grafici "
                                      "6–8, script delle analisi con 14 test, README, result.json di A, B, C1, "
                                      "C2. Decisi i dettagli della consegna su GitHub (repo pubblica, matricole "
                                      "tolte, storia ripulita in una copia, 4 modelli nella Release)."]],
                [35, 135])])]
doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                        bottomMargin=20 * mm, title="Avanzamento step by step — MiniPLE Track F",
                        author="Gruppo Track F")
doc.build(s, onFirstPage=footer, onLaterPages=footer)
print(OUT)

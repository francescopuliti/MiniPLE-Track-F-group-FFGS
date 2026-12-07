# Ambiente Kaggle — MiniPLE Track F

Solo **sviluppo e prove**. I numeri prodotti qui (T4, FP16/FP32, attenzione SDPA) non sono
confrontabili con i risultati finali su RTX 3090 (BF16, FlashAttention) e non vanno nelle tabelle
del report. Ogni prova va comunque segnata nel registro delle corse come "sviluppo".

## Cosa c'è su Kaggle (account `francescopuliti`, tutto privato)

| Risorsa | Indirizzo | Sorgenti qui | Contenuto |
|---|---|---|---|
| Dataset codice | `francescopuliti/miniple-trackf-code` | `sync_code.sh` | copia del codice versionato (senza dati, run, checkpoint) + `CODE_VERSION.txt` |
| Notebook setup | `francescopuliti/miniple-track-f-setup` | `setup/` | dipendenze, test, 50B verificato, loss inglese FP16/FP32 |
| Notebook corpus | `francescopuliti/miniple-track-f-data-it` | `data_it/` | prepara il corpus italiano (CPU); il suo output è montato dagli altri notebook |
| Notebook valutazione | `francescopuliti/miniple-track-f-eval-before` | `eval_before/` | loss italiana (dev) e inglese del 50B |
| Notebook benchmark | `francescopuliti/miniple-track-f-bench-before` | `bench_before/` | 4 benchmark inglesi del 50B |
| Notebook prova di funzionamento | `francescopuliti/miniple-track-f-smoke-adapt` | `smoke_adapt/` | `adapt_italian.py` sul 50B vero (avvio, ripresa, ramo) |
| Notebook pilota | `francescopuliti/miniple-track-f-pilot-lr` | `pilot_lr/` | 3 valori del learning rate, valutazioni, scelta con la regola; `test_pilot_lr.py` lo prova sul Mac senza GPU |

Le esecuzioni, con scheda, sorgente esatto del notebook e risultati, sono in [runs/](runs/README.md).

## Tracciabilità (dal 6 dicembre 2026)

La cartella `MiniPLE-TrackF` è un archivio git **locale** (non caricato da nessuna parte).

1. Ogni modifica approvata si salva con un commit che dice quale decisione l'ha causata.
2. `sync_code.sh` carica su Kaggle **solo codice già salvato nei commit** (rifiuta se ci sono modifiche non salvate). Aggiunge `CODE_VERSION.txt` con il commit e mette l'etichetta `kaggle-code-vN`, dove N è la versione del dataset su Kaggle. Non carica `templates/PROPOSAL.md`, che contiene nomi e matricole del gruppo.
3. Ogni notebook controlla l'impronta (sha256) dei file che usa e copia `CODE_VERSION.txt` e l'elenco completo dei pacchetti (`pip freeze`) nel suo rapporto.
4. Prima di ogni lancio: commit del notebook e etichetta `run/<nome cartella>`. Dopo l'esecuzione: cartella in `runs/` con `RUN.md` (dal modello `runs/RUN_TEMPLATE.md`) e `notebook_source.py`, riga nel registro di `PROPOSAL.md`, voce nel diario.

```bash
export KAGGLE_API_TOKEN=...        # mai scriverlo in un file, in un notebook o in un log
bash kaggle/sync_code.sh "cosa è cambiato"
kaggle datasets status francescopuliti/miniple-trackf-code   # aspettare "ready" prima di lanciare
```

Per ritrovare il codice di un'esecuzione passata: vedi [runs/README.md](runs/README.md).

## Lanciare e scaricare un notebook

```bash
kaggle kernels push -p kaggle/<cartella> --accelerator NvidiaTeslaT4
kaggle kernels status francescopuliti/<notebook>
kaggle kernels output francescopuliti/<notebook> -p kaggle/runs/<nome>_vN
kaggle kernels pull francescopuliti/<notebook>/<versione> -p <cartella>   # sorgente esatto di una versione
```

L'attesa in coda non consuma ore di GPU; Kaggle non dice quanto manca.

## Note tecniche sulle T4

- Usare `--attn sdpa`: FlashAttention non funziona sulle T4.
- Passare sempre `--dtype fp16`: PyTorch dichiara il bf16 "supportato" sulla T4 (emulato), quindi la scelta automatica sceglierebbe bf16.
- `scripts/evaluate_loss.py` forza FlashAttention su CUDA: per la loss usare `scripts/evaluate_loss_it.py` (`--english` per l'inglese).
- Memoria della T4: 14,56 GiB; `adapt_italian.py` entra con `--micro-batch 5` (pilota: 13,54 GiB usati, 14,04 riservati, margine circa 0,5 GiB), da 8 in su non entra.

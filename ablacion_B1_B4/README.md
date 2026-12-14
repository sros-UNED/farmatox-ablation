# Ablation study: input representation × extractor

This folder contains the controlled ablation of the paper: the same Section 4.8
of 26 SmPCs is given to five extractors in three representations, and every
configuration is scored against the gold standard
(`../ground_truth_meddra_limpio.xlsx`, 1,934 ADR–SOC–frequency triplets).

| Representation | Input |
|---|---|
| **A** | Raw HTML of Section 4.8, as served by CIMA (AEMPS) |
| **B** | Flattened Markdown: no headings, emphasis, bullets or table borders |
| **C** | Discourse-aware scaffold: the heading tree with its active substances |

| Extractor (alias) | How it runs |
|---|---|
| Induced-lexicon dictionary (`lexico-inducido`) | `baselines.py`, CPU only, representations B and C |
| Llama 3.1 8B Instruct (`llama-3.1-8b`) | loaded in-process with `transformers` (bfloat16, GPU) |
| Mistral Nemo 12B Instruct (`mistral-nemo-12b`) | served with vLLM (GPU) |
| Llama 3.3 70B Instruct, FP8 (`llama-3.3-70b-fp8`) | served with vLLM (GPU) |
| GPT-4o (`gpt-4o`) | OpenAI API (`gpt-4o-2024-08-06`) |

All language models receive the same system prompt and output schema
(imported from `vendor/`, never rewritten), at temperature 0 with an output
limit of 16,000 tokens. Each configuration is called a *cell* and named
`<extractor>__<representation>`, for example `gpt-4o__C`.

## What you can do without a GPU or an API key

Everything needed to check the published numbers is in this folder: the
materialised inputs, the model outputs of the 14 cells, their scores, and the
embeddings of every term the matcher compares. From this folder:

```bash
python config.py                                        # check paths and settings
python reproducir.py                                    # the six tables of the paper
python evaluar_celda.py --celda gpt-4o__C --umbral 0.85 # re-score one cell
python baselines.py --extractor lexico-inducido --condicion C   # re-run the dictionary
```

Re-running the language models needs a GPU (open-weight models) or an
`OPENAI_API_KEY` (GPT-4o); see steps 2 and 3 below.

## Folder layout

```
ablacion_B1_B4/
├── config.py                  # every setting of the ablation, in one place
├── preparar_snapshot.py       # step 1: frozen Section 4.8 of the 26 SmPCs
├── representaciones.py        # step 1: builds representations A, B and C
├── ejecutar_celda.py          # step 2: runs a language model on one representation
├── baselines.py               # step 3: dictionary baseline
├── evaluar_celda.py           # step 4: scores a cell against the gold standard
├── agregar_matriz.py          # step 5: results matrix of all cells
├── reproducir.py              # step 6: the tables of the paper
├── articulo/generar_tablas.py # builds every table of the paper from the scores
├── curva_umbral.py            # matcher validation: scores at thresholds 0.70–0.95
├── muestra_emparejador.py     # matcher validation: blind adjudication sample
├── vendor/                    # FarmaTox extractor and evaluator (see below)
├── emet/                      # serving the open-weight models on a GPU server
├── representaciones/          # A.json, B.json, C.json and snapshot_gt.json
├── predicciones/              # model output of each cell, with its telemetry
├── evaluaciones/              # scores of each cell at each matcher threshold
├── embeddings_cache_openai.json.gz   # matcher embeddings of every term above
├── muestra_emparejador.xlsx   # adjudication sheet (sheet "anotado": expert verdicts)
└── clave_muestra.csv          # adjudication key: similarity and matcher decision per pair
```

Generated folders (`matriz/`, `articulo/tablas85/`, `respuestas_crudas/`) are
not versioned; the scripts recreate them.

## Setting up

```bash
pip install -r requirements-local.txt   # from this folder; no PyTorch needed
python config.py
```

`config.py` prints the paths it uses and a configuration fingerprint
(`huella_config`, currently `e7836e676fa3`). The fingerprint is written into
every output, and `agregar_matriz.py` refuses to mix cells produced with
different settings. Settings are changed only in `config.py` (or through the
environment variables it reads), never in the individual scripts.

`crear_entorno.sh` creates the same environment with conda. With the argument
`local-torch` it adds PyTorch and sentence-transformers with pinned versions
that also work on Intel Macs (`requirements-local-torch.txt`); with `gpu` it
creates the environment for a GPU server (`requirements-gpu.txt`).

Credentials and local paths are read from the `.env` file at the repository
root (template: `../.env.example`).

## The workflow, step by step

### 1. Inputs (only to rebuild them; they are already included)

`representaciones/` holds the exact inputs of every cell. To rebuild them you
need two large files produced by the pipeline notebooks (`../pipeline/`):
`medicamentos.pkl` (HTML and Markdown of every SmPC, for A and B), which is not
distributed, and `secciones_con_consenso_OK.json` (the heading trees with active
substances, for C), which is on Zenodo (`python ../descargar_datos.py --solo
secciones`). Put them in the data folder (`FARMATOX_OUTPUTS`) and run:

```bash
python preparar_snapshot.py          # extracts the 26 SmPCs of the gold standard
python representaciones.py --todas   # writes representaciones/{A,B,C}.json
python representaciones.py --comprobar-deriva   # A/B and C come from the same text
```

All three representations are built from the same April 2026 snapshot, so
differences between them come from the presentation, not from revisions of the
SmPCs. (`--fuente cima` downloads the HTML again from CIMA instead; it is kept
only as a fallback and warns each time.)

### 2. Running the language models

```bash
python ejecutar_celda.py --extractor gpt-4o --condicion C
python ejecutar_celda.py --extractor gpt-4o --condicion C --solo 06960,39411   # quick test on two SmPCs
```

- `--reanudar` continues an interrupted cell; results are saved after each SmPC.
- GPT-4o needs `OPENAI_API_KEY`.
- Llama 3.1 8B is loaded in the same process (bfloat16, about 22 GB of GPU
  memory with a long document).
- Mistral Nemo 12B and Llama 3.3 70B FP8 are queried on a vLLM server whose
  address is given in `VLLM_URL` (default `http://localhost:8000/v1`); several
  SmPCs are sent at once (`--paralelo`). How to create the vLLM environment and
  serve each model on the GPU server is described in `emet/README_EMET.md`.

Each cell writes `predicciones/<cell>.json` and
`predicciones/<cell>.telemetria.json` (input size, truncation, invalid JSON,
latency and cost per SmPC).

### 3. Dictionary baseline

```bash
python baselines.py --extractor lexico-inducido --condicion B
python baselines.py --extractor lexico-inducido --condicion C
```

The vocabulary for each SmPC is induced from the ADR terms of the other 25
SmPCs of the gold standard (leave-one-out). The dictionary does not predict the
SOC or the frequency: it inherits them from the context of each match, the
enclosing headings in C and the last heading seen in reading order in B. Any
difference between B and C therefore comes from the representation alone.

### 4. Scoring

```bash
python evaluar_celda.py --listar
python evaluar_celda.py --celda gpt-4o__C --umbral 0.85
python evaluar_celda.py --todas
```

Predicted and annotated ADRs are paired one-to-one, first-fit: the annotated
triplets are taken in annotation order, and each takes the first unused
prediction whose ADR term matches it, either literally after normalisation or
by cosine similarity of OpenAI `text-embedding-3-small` embeddings at or above
a threshold. **The paper reports the
threshold 0.85** (files `evaluaciones/<cell>__u0.85.json`); files ending in
`__semantico` use the earlier default of 0.72, and `__u0.70` … `__u0.95` form
the threshold sweep.

Scoring needs no API key when every term is in the embeddings cache
(`embeddings_cache_openai.json.gz`), as it is for all stored outputs. With new
outputs, the evaluator asks for `OPENAI_API_KEY` only for the terms it has not
seen, and says which they are.

`evaluar_celda.py` binds the threshold before importing the evaluator and
checks that it was bound: in the original evaluator the threshold is a default
argument fixed at import time, so changing it afterwards had no effect.

### 5. Results matrix

```bash
python agregar_matriz.py --modo u0.85
```

Writes to `matriz/` the macro and micro F1 of every cell and field (ADR, SOC,
frequency and complete triplet) with document-level bootstrap intervals
(2,000 resamples of the 26 SmPCs), the same table in LaTeX, the telemetry of
every cell and a figure.

### 6. Tables of the paper

```bash
python reproducir.py
```

Runs step 5 at the six thresholds, computes the threshold curve, and writes to
`articulo/tablas85/` the six tables included in the manuscript:

| File | Content |
|---|---|
| `matriz_semantico.tex` | F1 by field, extractor and representation |
| `significancia_completa.tex` | paired contrasts on complete-triplet F1 (bootstrap 95% CI, Wilcoxon, Holm over 13 contrasts) |
| `significancia_detec.tex` | the same contrasts on conditional SOC and frequency precision |
| `robustez_triplete.tex` | gain of the full pipeline at each threshold |
| `descomposicion_macro.tex` | detection versus attribution of SOC and frequency |
| `adjudicacion.tex` | blind adjudication of the matcher |

### 7. Validation of the matcher

- **Threshold sensitivity.** The stored sweep covers 0.70–0.95 for every cell;
  `curva_umbral.py` summarises it and `robustez_triplete.tex` reports it.
- **Blind adjudication.** `muestra_emparejador.py` drew, for GPT-4o on
  representation C, every pair the matcher accepted with similarity below 1,
  and, for each annotated ADR left unmatched that had leftover predictions in
  the same SmPC, the most similar of them (410 pairs). A hospital pharmacist judged each pair without
  seeing the similarity or the matcher's decision:
  `muestra_emparejador.xlsx` holds the verdicts (sheet `anotado`: s = same ADR,
  n = different, d = undecided) and `clave_muestra.csv` the similarity and the
  decision for each pair. The matcher's decision at any threshold follows from
  the similarity, so the adjudication does not depend on the threshold.

## What is fixed across cells

- the same 26 SmPCs, the same inputs and the same gold standard;
- the same system prompt and output schema for every language model;
- temperature 0 and the same output limit (16,000 tokens);
- one embeddings model and one threshold for the matcher in each evaluation;
- document-level resampling with fixed seeds for every interval.

## `vendor/`

The extractor and evaluator are the cells of the pipeline notebooks, copied
literally. The only changes are relative paths, the option to score from the
embeddings cache without a key, and the HTML-entity fix in the text
normalisation (`V&#243;mitos` → `vómitos`), which representation A needs.

| File | Origin |
|---|---|
| `farmatox_extractor.py` | cell 7 of `../pipeline/5_enriqueciendo_json_final.ipynb` |
| `farmatox_evaluador.py` | cell 3 of `../pipeline/6_evaluacion.ipynb` |
| `entry_point_original.py`, `entry_point_evaluador.py` | cells 9 and 6 of the same notebooks (reference only, not executed) |

## Other scripts

Kept for the record; none is needed to reproduce the paper.

| Script | Purpose |
|---|---|
| `segundo_emparejador.py` | robustness of the matcher with a second embeddings model (not reported in the paper) |
| `generar_robustez_umbral.py` | threshold sweep of conditional SOC precision (not reported in the paper) |
| `arreglar_entidades.py` | applied once: the HTML-entity fix of the evaluator, already in `vendor/` |
| `recuperar_embedding.py`, `proteger_cache.py` | applied once: repair of the embeddings cache and atomic writing of it, already in `vendor/` |
| `preparar_paquete_emet.sh` | packs this folder to run the open-weight models on a GPU server |
| `baselines.py --extractor lexico-gazetteer / bsc-zeroshot` | other dictionary and encoder baselines (not reported in the paper) |

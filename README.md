# Code to reproduce the results of the FarmaTox paper

This repository contains the code to reproduce the results of the paper
*FarmaTox: Bringing Adverse Drug Reaction Information from Spanish Regulatory Documents to the Point of Care*: the pipeline that extracts adverse drug reaction (ADR) – system
organ class (SOC) – frequency triplets from Section 4.8 of Spanish Summaries of
Product Characteristics (SmPCs, *fichas técnicas*), and the ablation study that
chose the extraction configuration. The FarmaTox application itself is not part
of this repository.

> S. Ros, E. Villamañán, M. Diaconu, L. González-García, R. Álvarez-Sala, C. Carpio.
> *Manuscript under review; full reference to be added on publication.*

The ablation crosses three representations of Section 4.8 with five extractors
and scores the joint extraction of each ADR with its SOC and its frequency:

| Representation | Input given to the extractor |
|---|---|
| **A** | Raw HTML of Section 4.8, as served by CIMA (AEMPS) |
| **B** | Flattened Markdown: markup, emphasis and table borders removed |
| **C** | Discourse-aware scaffold: the section rebuilt as an explicit heading hierarchy with its active substances |

Extractors: an induced-lexicon dictionary baseline, Llama 3.1 8B, Mistral Nemo
12B, Llama 3.3 70B (FP8) and GPT-4o.

## Repository layout

```
.
├── README.md                     # this file
├── .env.example                  # template for local settings and credentials
├── ground_truth_meddra_limpio.xlsx   # gold standard: 1,934 annotated triplets, 26 SmPCs
├── descargar_datos.py            # downloads the corpus data from Zenodo (see "Data")
├── estadisticas_corpus.py        # corpus figures given in the paper, computed from the Zenodo data
├── cima/                         # CIMA API client
├── grafo/                        # export of the FarmaTox knowledge graph to CSV
├── pipeline/                     # corpus pipeline: CIMA download → scaffold → extraction
│   ├── README.md                 # what each notebook does, inputs and outputs
│   ├── rutas.py                  # shared paths (data folder, .env)
│   └── 1_ … 7_*.ipynb
├── requirements-pipeline.txt     # dependencies of the notebooks
└── ablacion_B1_B4/               # ablation study
    ├── README.md                 # detailed guide (Spanish): every step and option
    ├── reproducir.py             # one command: regenerates the tables of the paper
    ├── regenerar_grafo_70b.py    # Llama 3.3 70B extraction over the whole corpus (knowledge graph)
    ├── articulo/generar_tablas.py   # builds every table from the stored scores
    ├── config.py                 # paths, models, prompt settings, matcher settings
    ├── preparar_snapshot.py      # frozen Section 4.8 snapshot of the 26 SmPCs
    ├── representaciones.py       # builds representations A, B and C
    ├── ejecutar_celda.py         # runs one extractor on one representation
    ├── baselines.py              # dictionary baseline
    ├── evaluar_celda.py          # scoring: semantic and exact matching, thresholds
    ├── agregar_matriz.py         # aggregates all configurations into the results matrix
    ├── muestra_emparejador.py, segundo_emparejador.py   # blind adjudication of the matcher
    ├── curva_umbral.py, generar_robustez_umbral.py      # threshold sensitivity
    ├── vendor/                   # FarmaTox extractor and evaluator (from notebooks 5 and 6)
    ├── emet/                     # serving the open-weight models with vLLM on a GPU server
    ├── representaciones/         # materialised inputs A.json, B.json, C.json (+ snapshot_gt.json)
    ├── predicciones/             # model outputs of the 14 configurations, with telemetry
    ├── evaluaciones/             # scores of every configuration (semantic matching, thresholds 0.70–0.95)
    ├── embeddings_cache_openai.json.gz   # matcher embeddings of every term in the stored outputs
    ├── clave_muestra.csv         # key of the blind adjudication sample
    └── muestra_emparejador.xlsx  # adjudication sheet (sheet "anotado": expert verdicts)
```

## Getting started

Any computer with Python 3.11 or later:

```bash
git clone https://github.com/sros-UNED/farmatox-ablation.git
cd farmatox-ablation

python3 -m venv .venv                 # or: conda create -n farmatox-abl python=3.11
source .venv/bin/activate             # Windows: .venv\Scripts\activate
pip install -r ablacion_B1_B4/requirements-local.txt

cp .env.example .env                  # add your OpenAI key only if you need it (see below)
python ablacion_B1_B4/config.py       # prints the configuration and checks the paths
```

`ablacion_B1_B4/crear_entorno.sh` creates the same environment with conda,
and the variants with PyTorch (local SapBERT matcher) or for a GPU server.

## Reproducing the results

All commands below are run from `ablacion_B1_B4/`.

**1. From the stored scores (no API key, no GPU).** The model outputs and the
scores of the 14 configurations are included. One command regenerates the six
tables of the paper (results matrix, paired contrasts with bootstrap intervals
and Holm-corrected tests, threshold sensitivity, detection versus attribution,
and the blind adjudication) in `articulo/tablas85/`:

```bash
python reproducir.py
```

The results matrix at any single threshold is also available on its own
(tables in `matriz/`):

```bash
python agregar_matriz.py --modo u0.85     # operating threshold of the paper
python agregar_matriz.py --modo u0.70     # or any of 0.70, 0.75, 0.80, 0.90, 0.95
``` The dictionary baseline needs no model and can be
re-run from scratch:

```bash
python baselines.py --extractor lexico-inducido --condicion C
```

**2. Re-scoring the predictions (no API key).** The semantic matcher uses
OpenAI `text-embedding-3-small`. The embeddings of every term in the stored
outputs are included (`embeddings_cache_openai.json.gz`, 2,349 terms), so
re-scoring needs no key; `OPENAI_API_KEY` is only needed to score new outputs
with terms that are not in the cache, and the evaluator says which term is
missing if that happens:

```bash
python evaluar_celda.py --listar
python evaluar_celda.py --celda gpt-4o__C --umbral 0.85
python evaluar_celda.py --todas           # every configuration, semantic and exact matching
```

**3. Re-running the extractors.** GPT-4o needs `OPENAI_API_KEY`. The open-weight
models are served with vLLM on a GPU server (see `emet/README_EMET.md`), and
the server address goes in `VLLM_URL`.

```bash
python ejecutar_celda.py --extractor gpt-4o --condicion C
```

**4. Rebuilding the representations from scratch.** This needs two large
intermediate files produced by the pipeline notebooks. `secciones_con_consenso_OK.json`
is on Zenodo (`python descargar_datos.py --solo secciones`, from the repository
root); `medicamentos.pkl` is not distributed. With both in the data folder
(`salidas_pipeline/` by default, or the folder given by `FARMATOX_OUTPUTS`), run:

```bash
python preparar_snapshot.py
python representaciones.py --todas
```

The full guide, with every step and option, is in
[`ablacion_B1_B4/README.md`](ablacion_B1_B4/README.md); it also describes
the files of the blind adjudication of the matcher.

## Data (Zenodo)

The corpus data are archived on Zenodo, together with the gold standard:
**https://doi.org/10.5281/zenodo.25165131** (version 2.0; DOI of all versions
10.5281/zenodo.22256894). From the repository root,

```bash
python descargar_datos.py                 # snapshot, scaffold, 70B extraction and graph
python descargar_datos.py --solo 70b      # or one part: snapshot, secciones, 70b, grafo, gold
```

downloads them, checks their MD5 sums and places them in the data folder
(`salidas_pipeline/`, or `FARMATOX_OUTPUTS`) under the names the notebooks and
scripts expect:

| Part | File in the data folder | Content |
|---|---|---|
| `snapshot` | `resultado_medicamento_preprocesado_parquet` | CIMA corpus as downloaded in April 2026 (26,708 SmPCs); input of notebook 3 |
| `secciones` | `secciones_con_consenso_OK.json` | Discourse-aware scaffold of Section 4.8 of every SmPC; input of the extractor |
| `70b` | `salida_70b/` | Triplets extracted with Llama 3.3 70B from the 14,629 marketed SmPCs |
| `grafo` | `farmatox_grafo_tripletas.csv` | Triplets of the first version of the FarmaTox knowledge graph (see `grafo/`) |
| `gold` | `ground_truth_meddra_limpio.xlsx` | The gold standard (also at the repository root) |

The `README.md` of the Zenodo record describes every field, the provenance of
each file and the licence. With the data downloaded, `python estadisticas_corpus.py`
prints the corpus figures given in the paper (authorisation and marketing status,
active substances, Section 4.8 trees and the counts of the Llama 3.3 70B
extraction), each with the definition it uses.

## Configuration

Local settings are read from `.env` at the repository root (copy
`.env.example`). Nothing in the code depends on where the repository is cloned.

| Variable | Used for | Default |
|---|---|---|
| `OPENAI_API_KEY` | GPT-4o, and the matcher for terms not in the embeddings cache | — |
| `FARMATOX_OUTPUTS` | data folder shared by the notebooks and the ablation | `salidas_pipeline/` |
| `FICHAS_JSON`, `MEDICAMENTOS_PKL`, `GROUND_TRUTH_XLSX` | individual input files | inside the data folder / repository root |
| `VLLM_URL` | vLLM server for the open-weight models | `http://localhost:8000/v1` |

`.env` is ignored by git and must never be committed.

## Gold standard

`ground_truth_meddra_limpio.xlsx` contains 1,934 annotations from 26 Spanish
SmPCs. Each row is one ADR with its frequency and SOC:

| Column | Content |
|---|---|
| `CODIGO` | CIMA registration number of the medicine |
| `MEDICAMENTO` | Medicine name |
| `PACTIVO` | Active substance |
| `REACADV` | Adverse drug reaction (as written in the SmPC) |
| `FRECUENCIA` | Frequency category (four-level scale: very common, common, uncommon, not specified) |
| `SISTEMA` | MedDRA System Organ Class (Spanish nomenclature) |

The annotation was carried out by Pharmacy and Pulmonology residents under the
supervision of specialists of the Pharmacovigilance Unit of Hospital
Universitario La Paz (Madrid). It is also archived on Zenodo
(https://doi.org/10.5281/zenodo.25165131).

## Data sources and terminology

- SmPC texts were retrieved from CIMA, the medicines information service of the
  Spanish Agency of Medicines and Medical Devices (AEMPS), as a single snapshot
  in April 2026. The AEMPS legal notice authorises the reproduction of its
  contents provided that the source and the date of the last update are cited.
- SOC labels follow the MedDRA terminology. MedDRA® is a registered trademark of
  the International Council for Harmonisation (ICH); use of MedDRA is subject to
  the licence terms of the MedDRA MSSO.

## Licence

The code is released under the MIT licence (`LICENSE`). The data files in this
repository (the gold standard, the representations, the model outputs and the
scores) and the data archived on Zenodo are released under the Creative Commons
Attribution 4.0 International licence (CC BY 4.0); the SmPC content they derive
from is reproduced from CIMA (AEMPS), as described under *Data sources and
terminology*.

## Citation

If you use this code or corpus, please cite the paper above (full reference to
be added on publication).

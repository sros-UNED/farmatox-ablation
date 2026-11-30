# FarmaTox ablation: discourse-aware scaffolding for adverse drug reaction extraction from Spanish SmPCs

Code and annotated corpus for the study

> **Discourse-aware document scaffolding for extracting relations between adverse drug reactions, system organ classes and frequencies in Spanish summaries of product characteristics: does it still help large language models?**
> S. Ros, E. Villamañan, M. Diaconu, L. González-García, R. Álvarez-Sala, C. Carpio. *Manuscript under review.*

The study crosses three representations of Section 4.8 of Spanish Summaries of Product Characteristics (SmPCs, *fichas técnicas*) with five extraction systems, and scores the joint extraction of each adverse drug reaction (ADR) together with its MedDRA System Organ Class (SOC) and its frequency category.

| Condition | Input given to the extractor |
|---|---|
| **A** | Raw HTML of Section 4.8, as served by CIMA (AEMPS) |
| **B** | Flattened Markdown: markup, emphasis and table borders removed |
| **C** | Discourse-aware scaffolding: the section rebuilt as an explicit heading hierarchy (recursive tree) |

Extractors: an induced-lexicon dictionary baseline, Llama 3.1 8B, Mistral Nemo 12B, Llama 3.3 70B (FP8) and GPT-4o.

## Repository contents

```
.
├── ground_truth_meddra_limpio.xlsx   # annotated corpus (gold standard)
├── 1_ … 7_*.ipynb                    # pipeline notebooks: CIMA download → preprocessing → gold standard
├── cima/                             # CIMA API client used by the notebooks
├── requirements-pipeline.txt         # dependencies of the notebooks
└── ablacion_B1_B4/                   # ablation study
    ├── README.md                     # detailed guide (Spanish): environment, every step, all commands
    ├── config.py                     # paths, models, prompt, matcher settings
    ├── representaciones.py           # builds conditions A, B and C
    ├── ejecutar_celda.py             # runs one extractor on one condition
    ├── baselines.py                  # dictionary baseline (induced lexicon)
    ├── evaluar_celda.py              # scoring: semantic / exact matching, thresholds
    ├── agregar_matriz.py             # aggregates all cells into the results matrix
    ├── muestra_emparejador.py, segundo_emparejador.py   # blind adjudication sample of the matcher
    ├── curva_umbral.py, generar_robustez_umbral.py      # threshold sensitivity analysis
    ├── vendor/                       # FarmaTox extractor and evaluator modules
    ├── emet/                         # scripts to serve the open-weight models with vLLM
    ├── representaciones/             # materialised inputs: A.json, B.json, C.json (+ snapshot_gt.json)
    ├── predicciones/                 # model outputs for the 14 configurations (+ telemetry)
    ├── evaluaciones/                 # per-configuration scores: semantic matching at 0.85 and at six thresholds (0.70–0.95)
    ├── clave_muestra.csv             # key of the blind adjudication sample
    └── muestra_emparejador.xlsx      # adjudication sheet
```

## Annotated corpus

`ground_truth_meddra_limpio.xlsx` contains 1,934 annotations from 26 Spanish SmPCs. Each row is one ADR with its frequency and SOC:

| Column | Content |
|---|---|
| `CODIGO` | CIMA registration number of the medicine |
| `MEDICAMENTO` | Medicine name |
| `PACTIVO` | Active substance |
| `REACADV` | Adverse drug reaction (as written in the SmPC) |
| `FRECUENCIA` | Frequency category (four-level scale: very common, common, uncommon, not specified) |
| `SISTEMA` | MedDRA System Organ Class (Spanish nomenclature) |

The annotation was carried out by Pharmacy and Pulmonology residents under the supervision of specialists of the Pharmacovigilance Unit of Hospital Universitario La Paz (Madrid).

## Reproducing the results

The detailed, step-by-step guide is in [`ablacion_B1_B4/README.md`](ablacion_B1_B4/README.md). In short:

```bash
cd ablacion_B1_B4
bash crear_entorno.sh                 # conda environment (see the guide for local-torch / gpu variants)
python config.py                      # checks paths and credentials
python ejecutar_celda.py --extractor gpt-4o --condicion C
python evaluar_celda.py --todas       # semantic and exact matching for every cell
python agregar_matriz.py --modo semantico
```

Notes:

- **Credentials.** GPT-4o and the `text-embedding-3-small` matcher need an OpenAI key in a `.env` file at the repository root (`OPENAI_API_KEY=...`). It is not included and must never be committed.
- **Starting point.** The three representations are already materialised in `ablacion_B1_B4/representaciones/`, so the ablation can be reproduced from them. Rebuilding them from scratch requires two large intermediate files produced by the notebooks (`secciones_con_consenso_OK.json` and `medicamentos.pkl`), which are not distributed; their paths are set with the `FICHAS_JSON` and `MEDICAMENTOS_PKL` environment variables (see `config.py`).
- **Package name.** The notebooks import the CIMA client as `farmatox.cima`. Clone the repository into a folder named `farmatox`, or add its parent directory to `PYTHONPATH`.
- **Model outputs.** `predicciones/` and `evaluaciones/` contain the outputs of the 14 configurations reported in the paper (conditions A, B and C for the four language models; B and C for the dictionary baseline), so all scores can be recomputed without calling any model.

## Data sources and terminology

- SmPC texts were retrieved from CIMA, the medicines information service of the Spanish Agency of Medicines and Medical Devices (AEMPS), as a single snapshot in April 2026.
- SOC labels follow the MedDRA terminology. MedDRA® is a registered trademark of the International Council for Harmonisation (ICH); use of MedDRA is subject to the licence terms of the MedDRA MSSO.

## Citation

If you use this code or corpus, please cite the paper above (full reference to be added on publication).

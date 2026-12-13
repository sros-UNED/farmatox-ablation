# Pipeline notebooks

These notebooks build the FarmaTox corpus from CIMA, the medicines information
service of the Spanish Agency of Medicines and Medical Devices (AEMPS): they
download Section 4.8 of every SmPC, turn it into the discourse-aware scaffold
(heading tree plus active substances) and extract the ADR–SOC–frequency
triplets. The ablation study (`../ablacion_B1_B4/`) starts from their outputs.

Run them in order, with this folder as the working directory (Jupyter does
this by default when you open a notebook from here).

| Notebook | What it does | Main output (in the data folder) |
|---|---|---|
| `1_Leer_medicamentos.ipynb` | Downloads the AEMPS list of medicines and, for each one, Section 4.8 of its SmPC through the CIMA API | `resultado_medicamentos.csv` |
| `2_preprocesamiento.ipynb` | Cleans the HTML of Section 4.8 and builds the medicines table | `medicamentos.pkl` |
| `3_json_secciones_2.ipynb` | Detects the headings of Section 4.8 and builds the heading tree of each SmPC | `secciones_markdown.json`, `titulos_extraidos.txt` |
| `4_integracion_info_final.ipynb` | Attributes active substances to the sections of the tree (scispaCy, UMLS, RxNorm, Wikidata) | `secciones_con_consenso_OK.json` |
| `5_enriqueciendo_json_final.ipynb` | Extracts the triplets with a language model | `reacciones_extraidas_EVALUACION.json` |
| `6_evaluacion.ipynb` | Scores the extracted triplets against the gold standard | evaluation JSON and Excel |
| `7_preparar_ground_truth.ipynb` | Removes the excluded medicines from the annotated gold standard | `ground_truth_meddra_limpio_2.xlsx` |

Notes:

- **Data folder.** All notebooks read and write through `rutas.py`. By default
  the files go to `salidas_pipeline/` at the repository root (not versioned).
  To use another folder, set `FARMATOX_OUTPUTS` in the `.env` file at the
  repository root (see `../.env.example`).
- **Input name of notebook 2.** Notebook 2 reads the file written by notebook 1
  under the name `resultado_medicamentos_V1.csv`; rename it (or copy it) before
  running notebook 2.
- **Credentials.** Notebook 5 calls a language model API and notebook 6 the
  OpenAI embeddings API; the keys are read from the `.env` file. Notebook 1
  needs internet access to AEMPS and CIMA.
- **Dependencies.** `../requirements-pipeline.txt`. Notebook 4 installs the
  scispaCy models from its first cells; spaCy can use an NVIDIA GPU if
  `cupy-cuda12x` is installed.
- **Snapshot.** CIMA content changes as SmPCs are revised, so running
  notebook 1 today gives a different corpus from the April 2026 snapshot used
  in the paper. To work on that snapshot, download it from Zenodo
  (`python ../descargar_datos.py --solo snapshot`) and start from notebook 3;
  `--solo secciones` gives the output of notebook 4, to start from notebook 5.
- The extractor and evaluator code of notebooks 5 and 6 is reused, unchanged
  except for paths, by the ablation study (`../ablacion_B1_B4/vendor/`).

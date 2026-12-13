# Matriz de ablación B1 + B4 — FarmaTox

Código para el experimento que falta en el artículo: la **condición de control**
del andamiaje discursivo (B1) y los **baselines** (B4), ejecutados como una sola
matriz de dos ejes para que todas las celdas sean comparables entre sí.

Todo vive en este subdirectorio. El código del pipeline y del evaluador se
reutiliza desde `vendor/`, que contiene las celdas de los notebooks extraídas
literalmente; lo único que se ha cambiado en ellas son las rutas, que ahora son
relativas a la raíz del repositorio:

| `vendor/` | Origen |
|---|---|
| `farmatox_extractor.py` | celda 7 de `pipeline/5_enriqueciendo_json_final.ipynb` |
| `entry_point_original.py` | celda 9 del mismo notebook (referencia, no se ejecuta) |
| `farmatox_evaluador.py` | celda 3 de `pipeline/6_evaluacion.ipynb` |
| `entry_point_evaluador.py` | celda 6 del mismo notebook (referencia, no se ejecuta) |

---

## 1. La matriz

**Eje 1 — representación de entrada** (lo que responde B1):

| Cond. | Entrada al extractor | Jerarquía | Canonicalización |
|---|---|---|---|
| `A` | fragmento HTML de la sección 4.8 tal como lo devuelve la API de CIMA | no | no |
| `B` | texto plano linealizado, sin marcas de encabezado ni nivel | no | no |
| `Cp` | árbol jerárquico (C′) | sí | **no** |
| `C` | árbol jerárquico + principios activos RxNorm | sí | sí |

`A→B` mide cuánto se gana sólo con limpiar el HTML. `B→Cp` mide el aporte de la
macroestructura, que es **la tesis del artículo**. `Cp→C` mide el consenso
tripartito, con lo que B7 queda cubierto dentro de la misma matriz.

**Eje 2 — extractor** (lo que responde B4): `gpt-4o` (referencia, el que produjo
las cifras publicadas) y `llama-3-8b` (local, en el servidor con GPU). Anthropic
queda descartado por no haber licencia de API.

Además, **WHOLE vs SECTIONAL**: el pipeline conmuta de estrategia en 120 000
caracteres y esa conmutación nunca se ha evaluado. Se fuerzan las dos rutas por
separado sobre los documentos que superan el umbral.

---

## 2. Requisitos previos

### 2.0 Estructura de la carpeta

```
ablacion_B1_B4/
  config.py  representaciones.py  preparar_snapshot.py
  ejecutar_celda.py  baselines.py  evaluar_celda.py  agregar_matriz.py
  crear_entorno.sh  requirements-local.txt  requirements-gpu.txt
  NOTAS_HALLAZGOS.md          ← hallazgos de la puesta en marcha
  vendor/                     ← celdas de los notebooks, copiadas literalmente
  representaciones/           ← snapshot y condiciones A/B/Cp/C
  predicciones/               ← salida de cada celda + telemetría
  evaluaciones/               ← métricas por celda
  matriz/                     ← tabla, LaTeX, telemetría y figuras finales
  latex/                      ← manuscrito: .tex, .bib, clases, imágenes
  docs/                       ← memorándum de revisión, auditoría, diseño, PDF original
```

### 2.1 Entorno propio, sin tocar `farmatox`

**No instales nada en el entorno `farmatox`.** Ese entorno tiene spaCy y
scispaCy con versiones acopladas entre sí, y meterle `torch` o `transformers`
arrastra actualizaciones de `numpy` que pueden romper las extensiones compiladas
de spaCy. No hace falta correr ese riesgo: **ningún script de esta carpeta
importa spaCy ni scispaCy.** Comprobado sobre el árbol de importaciones:

| Script | Dependencias externas |
|---|---|
| `config.py` | ninguna |
| `preparar_snapshot.py`, `representaciones.py` | pandas |
| `agregar_matriz.py` | pandas, numpy, matplotlib |
| `evaluar_celda.py` (vía `vendor/`) | pandas, numpy, openpyxl, dotenv, sentence-transformers *o* openai |
| `ejecutar_celda.py` | openai; torch y transformers **sólo** en la celda `llama-3-8b` |
| `baselines.py` | pandas; transformers y sentence-transformers **sólo** en `bsc-zeroshot` |

La canonicalización de principios activos —el consenso tripartito con SciBERT,
UMLS y RxNorm— ocurre aguas arriba, en los notebooks 1 a 4, y la condición C ya
llega canonicalizada dentro del árbol. Por eso la matriz es independiente de
todo el andamiaje de spaCy.

Además, **en `vendor/` todas las dependencias pesadas se importan de forma
diferida**, dentro de las funciones que las usan: `sentence_transformers` en la
línea 428 del evaluador, `openai` en la 480, `torch` y `transformers` en las
171–172 del extractor. Eso permite que el entorno local no lleve torch.

### Tres modos

```bash
cd farmatox-ablation/ablacion_B1_B4

bash crear_entorno.sh                # 'farmatox-abl' SIN torch  ← recomendado
bash crear_entorno.sh local-torch    # 'farmatox-abl' + matcher SapBERT local
bash crear_entorno.sh gpu            # 'farmatox-abl-gpu' en emet
```

| Modo | Ejecuta | No ejecuta |
|---|---|---|
| `local` | snapshot, representaciones, celdas de `gpt-4o`, baselines léxicos, agregación | matcher SapBERT local, `llama-3-8b`, `bsc-zeroshot` |
| `local-torch` | lo anterior + `evaluar_celda.py` con SapBERT | `llama-3-8b` (necesita GPU) |
| `gpu` | todo | — |

El script se detiene si el entorno ya existe, en lugar de borrarlo; si viene de
un intento fallido, `conda env remove -n farmatox-abl` y repetir.

### Por qué el modo local no lleva torch

En un iMac Intel la cadena de compatibilidad es rígida y romperla es fácil.
PyTorch no publica ruedas `x86_64` para macOS por encima de **2.2.2**; ese torch
está compilado contra NumPy 1.x, así que con NumPy 2 falla al inicializar
(`Failed to initialize NumPy: _ARRAY_API not found`); y `transformers` moderno
exige `torch >= 2.5`, no lo encuentra, **desactiva PyTorch** y entonces
`sentence-transformers` 5.x muere con `NameError: name 'nn' is not defined`.

El modo `local-torch` resuelve esa cadena con versiones fijadas
(`requirements-local-torch.txt`: numpy 1.26.4, scipy 1.13.1, torch 2.2.2,
transformers 4.40.2, huggingface\_hub 0.23.5, sentence-transformers 2.7.0), y en
Apple Silicon omite los pines porque no hacen falta. Si pip propone mover
cualquiera de esas versiones, algo se ha desalineado: recrea el entorno en lugar
de dejarlo a medias.

**Alternativa sin torch en ninguna parte:** `MATCHER_BACKEND=openai` usa
`text-embedding-3-small` para el emparejamiento. Cambia el matcher respecto a la
corrida publicada, así que habría que justificarlo en el artículo, y si se hace
tiene que ser para **todas** las celdas, nunca a medias.

### 2.2 Credenciales

Se usa el fichero `.env` de la raíz del repositorio, del que se lee
`OPENAI_API_KEY`. No se versiona: se crea copiando la plantilla
(`cp .env.example .env`) y rellenando la clave.

### 2.3 Ficheros de entrada

Los generan los notebooks de `pipeline/` en la carpeta indicada por
`FARMATOX_OUTPUTS` en el `.env` (por defecto, `salidas_pipeline/` en la raíz
del repositorio), que es donde los busca `config.py`:

| Fichero | Tamaño | Para qué |
|---|---|---|
| `secciones_con_consenso_OK.json` | 318 MB | árbol de contenido por medicamento (salida del notebook 4) → condiciones C′ y C |
| `medicamentos.pkl` | 2,3 GB | DataFrame del notebook 2, 26 708 fichas × 11 columnas → condiciones A y B |
| `reacciones_extraidas_EVALUACION.json` | 920 KB | predicciones de la corrida publicada, para comprobaciones |

Si los mueves, se redefinen con `FARMATOX_OUTPUTS`, `FICHAS_JSON` o
`MEDICAMENTOS_PKL`. Comprueba que todo está en su sitio antes de empezar:

```bash
python config.py
```

Debe imprimir `OK` en `FICHAS_JSON`, `GROUND_TRUTH_XLSX` y `ENV_FILE`, y una
`huella_config`. **Apunta esa huella**: identifica la configuración con la que
se ejecuta la matriz, se graba en cada fichero de salida, y
`agregar_matriz.py` se niega a mezclar celdas con huellas distintas.

---

## 3. Ejecución, paso a paso

### Paso 0 — extraer el snapshot (una sola vez, un par de minutos)

```bash
python preparar_snapshot.py
```

Hace una única pasada sobre los 2,3 GB de `medicamentos.pkl` y guarda sólo lo
que hace falta de los 26 fármacos del ground truth en
`representaciones/snapshot_gt.json`: la columna `HTML` (el HTML original de la
sección 4.8), `MARK` (el mismo contenido en Markdown), los principios activos
de CIMA y los códigos ATC. A partir de aquí todo arranca en segundos.

De paso imprime el **número exacto de fichas del corpus** — el artículo dice
«approximately 27,000» y eso hay que sustituirlo por la cifra con fecha.

#### De dónde sale el HTML, y por qué importa

La primera versión de este código descargaba el HTML de la API de CIMA en el
momento de construir la condición A. **Eso estaba mal** y es un problema de
validez, no de comodidad: el árbol de la condición C se construyó con un
snapshot de abril de 2026, y las fichas técnicas se actualizan. Comparar el
HTML de hoy contra un árbol de hace meses habría confundido el efecto del
andamiaje con el cambio del documento — exactamente el tipo de confusión que un
revisor busca.

La fuente correcta es la columna `HTML` de `medicamentos.pkl`, que es el mismo
texto que se convirtió en árbol. Es lo que se usa por defecto, y además hace la
ablación reproducible sin red. La descarga en vivo sigue disponible con
`--fuente cima`, pero avisa por `stderr` cada vez.

Para dejarlo documentado en el artículo, hay una comprobación explícita:

```bash
python representaciones.py --comprobar-deriva
```

Mide el solape de vocabulario entre el texto del snapshot y el texto del árbol,
fármaco a fármaco. Una cobertura alta en los 26 confirma que A/B y C′/C operan
sobre el mismo documento; si algún fármaco sale bajo, ese fármaco no sirve para
la comparación y hay que excluirlo diciéndolo.

### Paso 1 — materializar las cuatro representaciones

```bash
python representaciones.py --todas
```

`A` toma el HTML del snapshot. `B` toma el Markdown del snapshot y le quita
todas las marcas de estructura: encabezados, énfasis, viñetas y bordes de
tabla. `C′` y `C` salen del árbol de `FICHAS_JSON`. Salida en
`representaciones/{A,B,Cp,C}.json`.

Conviene mirar la mediana y el máximo de caracteres que imprime: dice cuántos
documentos van a caer en la ruta SECTIONAL.

### Paso 2 — prueba en dos fármacos antes de lanzar nada

```bash
python ejecutar_celda.py --extractor gpt-4o --condicion C --solo 06960,39411
```

Son los dos fármacos más pequeños del ground truth (40 y 19 reacciones). Cuesta
unos céntimos y valida el circuito completo. Si esto funciona, el resto también.

### Paso 3 — las celdas de gpt-4o

```bash
for COND in A B Cp C; do
  python ejecutar_celda.py --extractor gpt-4o --condicion $COND --reanudar
done
```

`--reanudar` continúa una celda interrumpida en lugar de empezar de cero: el
guardado es incremental tras cada medicamento, así que se puede cortar con
Ctrl-C sin perder nada.

Coste estimado: del orden de **4 × 26 ≈ 104 llamadas**, más las adicionales de
los documentos que entren por la ruta SECTIONAL. Con `gpt-4o` a precios de
referencia, unos pocos dólares en total; el script imprime el coste acumulado al
terminar cada celda.

### Paso 4 — WHOLE vs SECTIONAL

```bash
python ejecutar_celda.py --extractor gpt-4o --condicion C --estrategia whole
python ejecutar_celda.py --extractor gpt-4o --condicion C --estrategia sectional
```

Estas dos celdas son las que responden a la caída de recall en documentos
largos (ρ = −0.52, p = 0.006 en la corrida publicada). Presta atención a la
columna `pct_truncado` de la telemetría: **si sale alta en los documentos
grandes, la causa es el techo de `MAX_TOKENS_RESP = 16000`**, no el modelo, y
entonces la limitación del artículo pasa a tener una explicación mecánica y una
solución.

### Paso 5 — la celda de Llama en el servidor con GPU

En `emet`, con el repositorio y el `FICHAS_JSON` accesibles:

```bash
cd .../farmatox/ablacion_B1_B4
pip install -r requirements.txt
export FICHAS_JSON=/ruta/a/secciones_con_consenso_OK.json

for COND in A B C; do
  python ejecutar_celda.py --extractor llama-3-8b --condicion $COND --reanudar
done
```

No consume API: corre en local. El script fija `do_sample=False` (el pipeline
original usaba `temperature=0.1` con muestreo, es decir era estocástico), de
modo que la comparación con `gpt-4o` a temperatura 0 es limpia.

Si prefieres no copiar nada al servidor, basta con traer
`representaciones/{A,B,C}.json` y devolver `predicciones/llama-3-8b__*.json`:
son los únicos ficheros que se intercambian.

### Paso 6 — evaluar todas las celdas con el matcher fijado

```bash
python evaluar_celda.py --listar        # ver qué celdas hay
python evaluar_celda.py --todas         # evalúa cada celda en semántico y exacto
```

Cada celda se evalúa **dos veces**: con el umbral semántico (0.72) y en modo
exacto (umbral 1.01, que desactiva el emparejamiento por embeddings y deja sólo
las coincidencias literales tras normalización). El artículo tiene que reportar
las dos: la segunda es la cota inferior.

> **Nota importante sobre un bug del evaluador original.** En
> `vendor/farmatox_evaluador.py`, `son_equivalentes()` recibe el umbral como
> valor por defecto del argumento, ligado en tiempo de definición a la variable
> de módulo `SIM_THRESHOLD`, y las tres llamadas que existen nunca se lo pasan.
> Por eso la opción `--umbral` del entry point original **no tiene ningún
> efecto**: reasignar `SIM_THRESHOLD` después del import no cambia el valor ya
> ligado. `evaluar_celda.py` lo resuelve exportando la variable de entorno antes
> del import, y además **verifica** que el umbral quedó ligado; si no, aborta.

### Paso 7 — agregar la matriz

```bash
python agregar_matriz.py --modo semantico
python agregar_matriz.py --modo exacto
```

Produce en `matriz/`:

- `matriz_ablacion_<modo>.csv` — tabla principal: F1 micro y macro por celda y
  campo, con **intervalos de confianza bootstrap a nivel de fármaco** (2 000
  remuestreos de los 26 documentos; la unidad de replicación correcta, porque
  las anotaciones de un mismo fármaco no son independientes), más `delta_vs_A`.
- `matriz_ablacion_<modo>.tex` — la misma tabla en LaTeX con `booktabs`, lista
  para el manuscrito.
- `telemetria.csv` — porcentaje de JSON inválido, porcentaje de respuestas
  truncadas, reacciones por documento, latencia y coste por celda. Es la
  segunda tabla del artículo y hoy no existe.
- `delta_f1_<modo>.png` — figura de F1 macro por campo, una barra por
  representación y un panel por extractor, con barras de error. **Es la figura
  que demuestra la tesis.**

---

## 4. Después: la parte de validación de B5

Una vez cerrada la matriz, la validación del matcher. Lo que hay que demostrar
no es que el 91,5 % sea exacto, sino que **el orden entre condiciones no cambia
al cambiar de matcher**.

Curva F1 frente al umbral:

```bash
for U in 0.70 0.75 0.80 0.85 0.90 0.95; do
  python evaluar_celda.py --celda gpt-4o__C --umbral $U
done
```

Robustez con el segundo modelo de embeddings:

```bash
for CELDA in $(python evaluar_celda.py --listar); do
  python evaluar_celda.py --celda $CELDA --modelo FremyCompany/BioLORD-2023-M
done
python agregar_matriz.py --modo semantico
```

Queda pendiente, y es trabajo de anotador, la validación manual de unos 300
pares aceptados y 300 rechazados para dar precisión y recall del propio
emparejador.

---

## 5. El contrato de comparabilidad

`config.py` es el único sitio donde se tocan parámetros. Si se cambia uno a
mitad de la matriz, las celdas dejan de ser comparables — y por eso
`agregar_matriz.py` aborta con un error que lista qué celdas tienen qué huella.
Lo que queda fijo:

- los mismos 26 fármacos y el mismo ground truth;
- el mismo `SYSTEM_PROMPT` y el mismo esquema de salida en todos los
  extractores (se importa de `vendor/`, no se reescribe);
- un único modelo de embeddings y un único umbral, con el modo exacto siempre
  al lado;
- temperatura 0 o determinismo equivalente en todos los extractores;
- bootstrap por fármaco con semilla fija (`20260929`).

---

## 6. Los baselines no generativos (`baselines.py`)

Tres extractores más para el eje 2, con la misma interfaz y el mismo formato de
salida, evaluables en `B`, `Cp` y `C`:

| Extractor | Vocabulario | Necesita |
|---|---|---|
| `lexico-inducido` | términos de reacción de los **otros 25** fármacos del GT, dejando uno fuera | nada — se puede correr ya |
| `lexico-gazetteer` | gazetteer externo (`--gazetteer`) | el fichero de términos |
| `bsc-zeroshot` | NER biomédico español + enlazado por embeddings | GPU y `--gazetteer` |

```bash
# No necesita nada externo: empieza por aquí
python baselines.py --extractor lexico-inducido --condicion C
python baselines.py --extractor lexico-inducido --condicion B

# Con gazetteer externo
python baselines.py --extractor lexico-gazetteer --condicion C \
    --gazetteer /ruta/symptemist_gazetteer.tsv
python baselines.py --extractor lexico-gazetteer --condicion B \
    --gazetteer /ruta/symptemist_gazetteer.tsv

# Encoder español en cero-shot (en emet)
python baselines.py --extractor bsc-zeroshot --condicion C \
    --gazetteer /ruta/symptemist_gazetteer.tsv \
    --modelo-ner PlanTL-GOB-ES/bsc-bio-ehr-es-pharmaconer
```

Se evalúan y se agregan igual que las demás celdas: `evaluar_celda.py --todas`
y `agregar_matriz.py`.

**En las tres, el SOC, la frecuencia y el principio activo no se predicen: se
heredan del contexto.** Y ahí está el experimento: en `C` la herencia usa la
jerarquía real del árbol (los antepasados del nodo); en `B` sólo cabe la
heurística ingenua de arrastrar el último encabezado visto en orden de lectura.
Si el andamiaje también mejora a un extractor no generativo, **la tesis del
artículo deja de ser «esto arregla un defecto de los LLM» y pasa a ser «la
estructura previa beneficia a cualquier extractor»**, que es más general y más
defendible.

`lexico-inducido` merece un comentario: no es un baseline de juguete. Mide
cuánta parte de la tarea se resuelve memorizando términos de reacción vistos en
otros fármacos, en validación cruzada dejando uno fuera para que no sea
circular. Si ese baseline se acerca al sistema completo en el campo ADR, el
mérito del pipeline está en la parte relacional (SOC, frecuencia, principio
activo) y no en la detección de menciones — que es justamente lo que el artículo
debería estar defendiendo.

### Gazetteers

- **SympTEMIST** (recomendado): gazetteer SNOMED de síntomas, signos y
  hallazgos en español, publicado en Zenodo por BSC-TEMU. Es abierto, y usarlo
  evita el problema de licencia que tiene distribuir material derivado de
  MedDRA en el repositorio de Zenodo del artículo. Formato TSV; el cargador
  reconoce las columnas `term`, `texto`, `span`, `name` o `nombre`.
- **MedDRA en español**: volcado `llt.asc` / `pt.asc` del MSSO (requiere
  suscripción). El cargador entiende el formato de campos separados por `$`.
- Cualquier fichero de texto con un término por línea.

### Lo que falta

El ajuste fino del encoder español sobre el propio ground truth con validación
cruzada dejando un fármaco fuera (26 pliegues). Tiene sentido hacerlo **después**
de ver los números en cero-shot: si el cero-shot ya queda claramente por encima
o por debajo, el papel del ajuste fino en el artículo cambia, y con 26
documentos hay que reportar la varianza entre pliegues con cuidado.

## Celda de modelo abierto en el servidor GPU

`emet/README_EMET.md` tiene el procedimiento completo. Resumen: el paquete se
construye con `bash preparar_paquete_emet.sh` (316 KB, sin `medicamentos.pkl`,
porque las entradas ya están congeladas en `representaciones/*.json`), en el
servidor solo se ejecuta la **extracción**, y las predicciones se traen al
portátil para evaluarlas con el mismo `evaluar_celda.py`.

El extractor a usar es `llama-3.1-8b`. `llama-3-8b` tiene 8.192 tokens de
contexto total y la condición A tiene una mediana de ~14.200 tokens de entrada:
no cabe ningún documento. Llama 3.1 sube a 131.072 y admite las cuatro
condiciones.

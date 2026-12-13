# Celda de modelo abierto en emet

> *emet* es el alias SSH del servidor con GPU del grupo, en el que se
> ejecutaron los modelos abiertos. En otra máquina, sustitúyelo por el de tu
> servidor; las órdenes son las mismas.

> **emet ya tiene su entorno montado y funcionando, en un contenedor de NVIDIA.
> NO se toca.** El paso 2 de este documento (crear conda env, instalar torch)
> queda ANULADO: existe solo para una máquina que empiece de cero. En emet se
> entra al contenedor como se entra siempre y lo único que se comprueba es que
> `transformers` esté disponible. Si falta, se instalan `transformers` y
> `accelerate` y nada más — **torch jamás**, que es lo que rompería la
> instalación.

Qué se hace aquí: **solo la extracción**. El modelo abierto lee las mismas
entradas que leyó `gpt-4o` y escribe sus reacciones en `predicciones/`. La
evaluación no se hace en emet, porque el emparejador semántico necesita la
clave de OpenAI y no tiene sentido llevarla al servidor; los ficheros de
predicción se traen al portátil y se evalúan allí con el mismo
`evaluar_celda.py` que ya usaste.

---

## 0 · Antes de nada: qué modelo cabe

Llama 3 tiene **8.192 tokens de contexto total** —entrada más salida—. Las
entradas de la ablación, medidas sobre las representaciones ya congeladas:

| Condición | Mediana | Máximo | ¿Cabe en 8.192? |
|---|---|---|---|
| A · HTML plano | ~14.200 tok | ~42.700 tok | **no, ni un documento** |
| B · Markdown plano | ~1.240 tok | ~8.500 tok | el mayor, no |
| C′ y C · árbol | ~2.420 tok | ~11.240 tok | los mayores, no |

Y eso contando únicamente la entrada: la salida de un fármaco como Imatinib
(243 anotaciones) ocupa unos 16.000 tokens por sí sola. Con Llama 3 la
condición A es **imposible** y las otras tres quedarían sistemáticamente
cortadas. No es un problema de ajuste: es el techo del modelo.

**Llama 3.1 8B Instruct** tiene 131.072 tokens y admite las cuatro condiciones.
Es el modelo abierto de referencia para esta ablación:

```
--extractor llama-3.1-8b      # meta-llama/Llama-3.1-8B-Instruct
```

`llama-3-8b` sigue disponible y, si la entrada no cabe, aborta con un mensaje
explícito en lugar de generar basura. Su límite de contexto es, en sí mismo, un
dato publicable: mide lo que cuesta no estructurar la entrada.

## 0 bis · La GPU de emet

`RTX PRO 6000 Blackwell`, **97.887 MiB** de memoria y ninguna otra en uso.
Llama 3.1 8B en bfloat16 son unos 16 GB de pesos y, con la caché de atención
de un documento largo, unos 22 GB: la tarjeta va holgada de sobra. Nada de
cuantización, nada de descarga a CPU. Se carga en bfloat16, que es lo que
conviene: una celda sin cuantizar no introduce un factor de confusión en la
comparación con `gpt-4o`.

Cuenta unas **3 o 4 horas** por las cuatro condiciones, generando de una en una.

---

## 1 · Subir el paquete

En el portátil:

```bash
cd farmatox-ablation/ablacion_B1_B4
bash preparar_paquete_emet.sh
scp ~/farmatox_abl_emet.tar.gz emet:~/
```

Son **316 KB**. No lleva `medicamentos.pkl` (2,3 GB) y no hace falta: las
entradas de las cuatro condiciones ya están congeladas en
`representaciones/*.json`. Eso no es un atajo, es el control del experimento —
emet procesa **exactamente** el mismo texto que procesó `gpt-4o`, byte a byte,
así que cualquier diferencia en los resultados es del modelo y no del documento.

En emet:

```bash
ssh emet
tar xzf farmatox_abl_emet.tar.gz -C ~/farmatox_abl --one-top-level
cd ~/farmatox_abl
```

Si `--one-top-level` no está disponible: `mkdir -p ~/farmatox_abl && tar xzf
farmatox_abl_emet.tar.gz -C ~/farmatox_abl`.

---

## 2 · Entorno — ANULADO en emet, ver el aviso de arriba

```bash
conda create -y -n farmatox-abl-gpu python=3.11
conda activate farmatox-abl-gpu
```

**Aquí está la trampa de esta tarjeta.** Blackwell es `sm_120`, y las ruedas de
CUDA 12.6 o anteriores no traen núcleos para `sm_120` por mucho que la versión
de PyTorch sea reciente. Si instalas la rueda equivocada, `torch.cuda.is_available()`
dice `True` —ve la tarjeta— y luego la generación muere con
`no kernel image is available for execution on the device`. Hace falta **cu128
o superior**; el driver 590 con CUDA 13.1 es compatible hacia atrás con ambas.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130
# si da problemas de dependencias:
# pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Y después el resto:

```bash
pip install -r emet/requirements-emet.txt
```

**La comprobación que vale** no es `is_available()`, es la lista de
arquitecturas compiladas:

```bash
python -c "
import torch
print(torch.__version__)
print(torch.cuda.get_arch_list())
print(torch.cuda.get_device_name(0))
print(torch.randn(8, device='cuda').sum().item())"
```

Tiene que aparecer **`sm_120`** en la lista y la última línea tiene que dar un
número. Si `sm_120` no está, no sigas: reinstala torch desde el otro índice.

Y **no instales `flash-attn`**: no compila para `sm_120` y no hace falta.
`transformers` usa la atención nativa de PyTorch, que en esta tarjeta va bien.

---

## 3 · Acceso al modelo

Los pesos de Llama están tras una licencia. Dos cosas, una vez:

1. Entra en <https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct> con tu
   cuenta y acepta las condiciones. La aprobación es automática pero puede
   tardar unos minutos.
2. Crea un token de lectura en <https://huggingface.co/settings/tokens> y
   regístralo en el servidor:

```bash
pip install -U "huggingface_hub[cli]"
hf auth login        # pega el token
```

Si el servidor no sale a internet, descarga el modelo en una máquina que sí
salga y copia la carpeta; luego apunta a ella:

```bash
export LLAMA_MODEL_ID=/ruta/local/Llama-3.1-8B-Instruct
```

Conviene fijar también dónde se guarda la descarga, que son 16 GB, para no
llenar el `$HOME`:

```bash
export HF_HOME=/scratch/$USER/hf      # o el disco de datos que use emet
```

---

## 4 · Prueba con un fármaco

Antes de lanzar las 104 llamadas, una sola, con el fármaco más grande del
corpus —el que más estresa la generación—:

```bash
python ejecutar_celda.py --extractor llama-3.1-8b --condicion C --solo 113845016
```

Qué tiene que salir bien:

- el modelo carga y dice en qué dispositivo está;
- `json_valido: true` en la telemetría;
- un número de reacciones del orden de las **243** anotadas.

Mira el primer registro:

```bash
python -c "
import json; d=json.load(open('predicciones/llama-3.1-8b__C__fb.json'))
r=d[0]['reacciones']; print(len(r),'reacciones'); print(json.dumps(r[:3],ensure_ascii=False,indent=1))"
```

Si el JSON sale mal formado de manera sistemática, dímelo con el registro: es
el fallo típico de un modelo de 8B y se corrige en el prompt, no reintentando.

---

## 5 · Corrida completa

```bash
mkdir -p logs
nohup bash emet/ejecutar_todo.sh llama-3.1-8b > logs/corrida.log 2>&1 &
tail -f logs/corrida.log
```

El `mkdir` va delante porque el redirector lo abre el intérprete de órdenes
antes de arrancar el guion.

Recorre `C`, `Cp`, `B` y `A` en ese orden —de la entrada más corta a la más
larga, para que si algo falla, falle pronto y barato—. Es **reanudable**: si se
corta la sesión, vuelve a lanzar lo mismo y sigue donde iba. En esta tarjeta,
unas 3 o 4 horas las cuatro condiciones.

El fallback por truncamiento está activo por defecto, así que las celdas salen
con sufijo `__fb` y los documentos cuya salida se corte se reprocesan partiendo
la entrada dentro de la misma corrida.

---

## 6 · Traer los resultados

En emet:

```bash
tar czf ~/resultados_llama31.tar.gz predicciones/llama-3.1-8b__*.json logs/
```

En el portátil:

```bash
cd farmatox-ablation/ablacion_B1_B4
scp emet:~/resultados_llama31.tar.gz .
tar xzf resultados_llama31.tar.gz
python evaluar_celda.py --todas
python agregar_matriz.py --modo semantico
python agregar_matriz.py --modo exacto
```

La matriz saldrá con las ocho celdas —cuatro de `gpt-4o` y cuatro de
`llama-3.1-8b`— porque el protocolo es idéntico y el modelo es precisamente el
eje que se compara.

---

## Por qué esta celda importa para el artículo

Con `gpt-4o` el andamiaje estructural **no** mejora la exactitud: el modelo
recupera la jerarquía por su cuenta. La pregunta que queda abierta, y que es la
que un revisor va a hacer, es si eso se sostiene en un modelo más pequeño o si
era una capacidad del modelo grande. Dos resultados posibles, los dos útiles:

- **Si en Llama 3.1 la condición C supera claramente a A y B**, el andamiaje
  deja de ser un argumento de eficiencia y vuelve a ser un argumento de
  exactitud, con una frase mucho más defendible que la del manuscrito actual:
  no es que los modelos no puedan inferir la estructura, es que hace falta un
  modelo grande para hacerlo, y el andamiaje es lo que permite usar uno
  pequeño, local y sin enviar datos a terceros.
- **Si el patrón se repite y da igual la representación**, el resultado nulo
  queda confirmado en dos familias de modelos y el artículo se sostiene sobre
  compresión, trazabilidad y coste, que es la reformulación que ya estábamos
  preparando.

Lo que no puede pasar es publicar sin esta celda, porque la objeción es
evidente y se responde con una corrida que en tu servidor es gratis.

---

## Anexo · Lo que permite tener 96 GB libres

Con esa memoria cabe un modelo abierto **grande**, y eso añade al artículo un
eje que ahora no tiene: el tamaño del modelo. La hipótesis del andamiaje predice
algo concreto y contrastable —que su beneficio crece cuanto menor es la
capacidad del modelo—, y con tres puntos (`gpt-4o`, 70B abierto, 8B abierto) esa
predicción se puede confirmar o refutar en lugar de argumentarse.

`llama-3.3-70b` está ya como alias en `config.py`. Dos salvedades antes de
lanzarlo:

- En bfloat16 son ~140 GB y **no cabe**. Habría que cuantizar a FP8, que esta
  tarjeta hace de forma nativa, y la cuantización es un factor de confusión que
  habría que declarar en el artículo.
- Con `transformers` generando de una en una, un 70B iría a unos 10 minutos por
  llamada: más de 20 horas por las cuatro condiciones. Para eso habría que
  servirlo con vLLM, que en Blackwell hay que compilar desde fuente.

Mi recomendación: primero `llama-3.1-8b`, que es limpio y sale esta noche. Si
el resultado es que la representación tampoco le importa a un 8B, el eje de
tamaño deja de ser necesario —el resultado nulo ya sería robusto en dos órdenes
de magnitud de capacidad—. Si el 8B sí se beneficia del árbol, entonces el 70B
pasa a ser la celda que cierra el argumento y merece el trabajo de vLLM.

---

## Cerrar el eje de capacidad: el modelo abierto grande

### Qué entra en 96 GB

| | Pesos | Caché KV (peor caso) | Total |
|---|---|---|---|
| Llama 3.3 70B en FP8 | 65,2 GiB | 17,9 GiB (cond. A) | **83,1 GiB** de 95,6 |
| | | 8,3 GiB (cond. C) | 73,5 GiB |

Cuenta de la caché: 80 capas × 8 cabezas KV × 128 de dimensión × 2 (K y V) × 2
bytes = **0,31 MiB por token**. En la condición A el peor caso son ~42.700
tokens de entrada más 16.000 de salida; aun así sobran 12 GiB.

En bfloat16 el 70B son ~140 GB y **no cabe**, así que hay que cuantizar. Y la
cuantización forma parte de la identidad del modelo, de modo que va en el alias
y por tanto en el nombre de la celda. Hay dos caminos y no son equivalentes.

### Lo que NO funciona, medido

El punto de control FP8 cargado con `transformers` a secas **no se ejecuta en
FP8**. `compressed-tensors` instala un gancho que descomprime el modelo entero
a bfloat16 en la primera pasada hacia delante:

```
compressed_tensors/.../model_compressor.py  ct_decompress_hook
  -> decompress_model -> dequantize -> dequant_value * scale
torch.OutOfMemoryError: ... this process has 94.84 GiB memory in use
```

Los 65 GiB se convierten en ~140 y la tarjeta se queda sin memoria en los 26
fármacos de las cuatro condiciones. No es memoria sobrante de otro proceso: es
el propio proceso. Por eso el alias `llama-3.3-70b` a secas ya no existe y
aborta con un mensaje que remite a las dos opciones reales.

### Camino 1 (recomendado): FP8 nativo servido con vLLM

```
--extractor llama-3.3-70b-fp8
```

vLLM ejecuta el formato en FP8 de verdad, y además agrupa peticiones, así que
va un orden de magnitud más rápido que `transformers` generando de una en una:
la corrida pasa de 6--10 horas a aproximadamente una. Vive en **su propio
entorno virtual**, con su propio torch, así que no toca la instalación de la
máquina.

```bash
rm -rf ~/vllm-env                      # si hay uno a medias, fuera
bash emet/crear_entorno_vllm.sh        # una vez
bash emet/servir_vllm.sh               # deja esto corriendo en su terminal
```

El entorno se crea con **Python 3.12 a propósito**, no con el 3.13 de la
máquina: es la versión con la que vLLM documenta la instalación y para la que
todas las dependencias de FlashInfer tienen rueda precompilada. Y FlashInfer se
instala con sus núcleos ya compilados (`flashinfer-cubin` y
`flashinfer-jit-cache`), de modo que no hay nada que construir en el servidor —
compilarlo en el momento exige `gcc`, `python3-dev`, `nvcc` y `ninja`, que es
de donde salen los fallos de instalación.

### Si FlashInfer no hay manera

```bash
SIN_FLASHINFER=1 bash emet/servir_vllm.sh
```

Y esto no es solo quitar una optimización: **`--kv-cache-dtype fp8` exige el
motor de atención de FlashInfer**, y combinado con el de reserva
(`FLASH_ATTN`) la cosa casca. Así que sin FlashInfer la caché va en 16 bits, el
doble de memoria por token, y entra menos contexto: el guion baja a 65.536
tokens y sube la utilización de memoria a 0,96. Sigue cubriendo el peor caso
(59.000), pero con menos margen. Las dos opciones van juntas en el guion
precisamente para que no se puedan mezclar a mano.

**No pidas el contexto nominal del modelo.** Los 131.072 tokens de Llama 3.3
exigen 40 GiB de caché de atención, y después de los pesos (67,72 GiB en FP8)
solo quedan 15,78 libres: el motor se niega a arrancar con

```
ValueError: To serve at least one request with the model's max seq len (131072),
40.0 GiB KV cache is needed, which is larger than the available KV cache
memory (15.78 GiB).
```

Y no hacen falta: el documento mayor de la ablación son ~43.000 tokens de
entrada más 16.000 de salida, unos 59.000. `servir_vllm.sh` pide 81.920 con la
caché en FP8 (0,156 MiB por token en lugar de 0,3125), que ocupan 12,5 GiB de
los 15,78 con margen. La caché en 8 bits hay que declararla en el artículo,
aunque su efecto sobre la atención es pequeño.

Y en **otra** terminal, con el entorno de la ablación:

```bash
conda activate base      # o el entorno donde corrió el 8B
curl -s http://localhost:8000/v1/models | head -c 200   # comprobacion
bash emet/ejecutar_todo.sh llama-3.3-70b-fp8
```

El código habla con el servidor por la API de OpenAI, que es el mismo protocolo
que ya usa para `gpt-4o`: no hay cliente nuevo, solo una URL base. Si el
servidor escucha en otro sitio, `VLLM_URL=http://host:puerto/v1`.

### Camino 2 (sin servidor): 4 bits con bitsandbytes

```
--extractor llama-3.3-70b-nf4
```

Cuantiza en el momento de la carga desde el punto de control sin cuantizar.
Unos 40 GiB residentes, muy holgado, y no hace falta levantar nada:

```bash
pip install --dry-run bitsandbytes     # comprueba que NO quiere tocar torch
pip install bitsandbytes
bash emet/ejecutar_todo.sh llama-3.3-70b-nf4
```

Dos pegas que hay que declarar en el artículo: la descarga es el modelo
completo (~140 GB, frente a los ~70 del FP8) y la pérdida de calidad de 4 bits
es mayor que la de FP8. Sigue siendo defendible para medir un eje de capacidad,
pero el FP8 es más limpio.

### Por qué el 70B de Llama y no otro

Porque para un **eje** lo que hace falta es que solo cambie una variable. Mismo
preentrenamiento, misma familia, mismo tokenizador y misma plantilla de chat que
el 8B que ya está medido: entre las dos celdas lo único que cambia es la
capacidad. Un modelo de otra familia mezclaría capacidad con datos de
entrenamiento y la comparación dejaría de ser un eje para convertirse en dos
puntos sueltos.

Alternativas si la licencia de Meta se atasca, todas en el rango de 96 GB, pero
con esa salvedad: Qwen3.5 122B-A10B (~72 GB), Qwen3-Next 80B-A3B (~50 GB).

### Los razonadores: por qué no son la respuesta a esta tarea

Están disponibles en el código (`gpt-oss-120b`, `qwen3-32b`) pero **no son
celdas de la matriz principal**, y conviene entender por qué antes de gastar una
noche de GPU.

1. **El presupuesto de salida es fijo y el razonamiento se lo come.** Imatinib
   necesita unos 16.000 tokens solo para escribir sus 243 reacciones. Cada token
   de pensamiento es un token de JSON que no se escribe. Con el mismo
   presupuesto que los demás modelos, un razonador truncaría más, no menos.
2. **Los fallos medidos no son fallos de razonamiento.** El modelo de 8B se
   desborda en texto plano y escribe un programa cuando ve el árbol. Son fallos
   de control de formato y de disciplina enumerativa, no de inferencia.
3. **La tarea no tiene una respuesta difícil, tiene muchas respuestas fáciles.**
   Un razonador está optimizado para problemas con un resultado único al que se
   llega por pasos. Esto es enumeración exhaustiva con atribución, que es otra
   cosa.

Dicho eso, hay una hipótesis que sí merece una celda: que el razonamiento
corrija precisamente el desborde, porque un modelo que planifica la enumeración
antes de escribirla podría no repetirse. Si se prueba, se prueba así:

```bash
# analisis aparte, con presupuesto propio y esfuerzo bajo, y DECLARADO como tal
ESFUERZO_RAZONAMIENTO=low MAX_TOKENS_GPT_OSS_120B=24000 \
  python ejecutar_celda.py --extractor gpt-oss-120b --condicion C --reanudar
```

La telemetría registra `chars_pensamiento` por documento, de modo que el
impuesto del razonamiento queda medido y no estimado. Y el presupuesto distinto
se declara en el artículo como análisis de sensibilidad: una celda con más
tokens de salida no compite en igualdad con las demás.

### Lo que cambió en el código

Nada que haya que tocar a mano. Tres piezas nuevas, todas por alias:

- `CARGA_POR_ALIAS` — los puntos de control ya cuantizados se cargan con
  `dtype="auto"`; forzar bfloat16 los descuantizaría y entonces no cabrían.
- `MARCAS_FIN_RAZONAMIENTO` — recorta el bloque de pensamiento antes de
  parsear. Hace falta tratarlo aparte del recorte genérico hasta el primer
  `[`, porque la cadena de razonamiento suele contener corchetes y el recorte
  genérico engancharía un fragmento del pensamiento en lugar del JSON.
- `ESFUERZO_RAZONAMIENTO` — viaja en la plantilla de chat de los modelos que lo
  admiten; los que no, lo ignoran.

### Lo que ejecutas

```bash
# en el contenedor; transformers al dia es aditivo, NO toca torch
# nada que instalar en el entorno de la maquina: vLLM va en el suyo

bash emet/ejecutar_todo.sh llama-3.3-70b-fp8
```

Son ~70 GB de descarga. Cuenta entre 6 y 10 horas las cuatro condiciones: un
denso de 70B genera del orden de 8 a 15 tokens por segundo con `transformers`
sin agrupar peticiones. Si tienes prisa, `--condicion C` sola es lo que cierra
el eje; A, B y C′ son el detalle.

Y empieza por un fármaco, que es gratis en tiempo comparado con lo que sigue:

```bash
python ejecutar_celda.py --extractor llama-3.3-70b-fp8 --condicion C --solo 113845016
```

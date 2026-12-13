# Dos corridas nuevas en emet: Mistral Nemo y la cata de vocabulario

> *emet* es el alias SSH del servidor con GPU del grupo, en el que se
> ejecutaron los modelos abiertos. En otra máquina, sustitúyelo por el de tu
> servidor; las órdenes son las mismas.

Las dos usan el mismo código que ya tienes. Lo único que hay que subir es el
paquete actualizado, porque trae `config.py` con el alias de Nemo y la variable
de la cata, `ejecutar_celda.py` con el parche del prompt, y dos guiones nuevos.

---

## 0 · Subir el paquete y descomprimirlo

Desde **tu portátil**:

```bash
scp ~/farmatox_abl_emet.tar.gz emet:~/
```

Desde **emet**:

```bash
tar xzf ~/farmatox_abl_emet.tar.gz -C ~/farmatox_abl
```

El `-C` es obligatorio: el paquete no lleva carpeta propia dentro y sin él te
llena el directorio personal.

No hay que tocar el entorno. `~/vllm-env` sigue valiendo tal cual.

---

## 1 · Mistral Nemo 12B — cierra el intervalo del umbral

Dos paneles de tmux, igual que con el 70B.

```bash
tmux new -s nemo
```

**Panel 1 — el servidor:**

```bash
cd ~/farmatox_abl
bash emet/servir_nemo.sh
```

Espera a `Uvicorn running`. Es más rápido que el 70B: son 24 GiB de pesos en
lugar de 67,7, y no hay que cuantizar la caché, así que **no interviene
FlashInfer** y te ahorras el problema de versiones de la otra vez.

Abre el segundo panel con **Ctrl-B** y luego **C**.

**Panel 2 — comprobar y lanzar:**

```bash
cd ~/farmatox_abl
curl -s http://localhost:8000/v1/models        # debe responder con el modelo
bash emet/ejecutar_todo.sh mistral-nemo-12b
```

Para desconectarte dejándolo vivo: **Ctrl-B** y luego **D**. Para volver:
`tmux attach -t nemo`.

Al acabar, **para el servidor con Ctrl-C en el panel 1** antes de seguir: la
cata necesita la GPU libre.

```bash
tar czf ~/resultados_nemo.tar.gz predicciones/mistral-nemo-12b__*.json logs/
```

---

## 2 · Cata de vocabulario — la objeción al análisis de errores

**No necesita servidor.** Y eso no es por comodidad: el 8B de la matriz corrió
en proceso con transformers y secuencialmente, así que la cata tiene que ir por
la misma ruta. Si la sirviéramos por vLLM estaríamos cambiando el prompt *y* la
ruta de inferencia a la vez, y dejaría de ser comparable con la celda base.

Con el servidor de Nemo ya parado:

```bash
cd ~/farmatox_abl
nohup bash emet/cata_vocabulario.sh > logs/cata.log 2>&1 &
tail -f logs/cata.log
```

Son dos celdas, A y C, veintiséis fármacos cada una. Va secuencial, así que
cuenta con un par de horas.

```bash
tar czf ~/cata_voc.tar.gz predicciones/llama-3.1-8b__*voc*.json logs/*voc*.log
```

---

## Qué comprobar en cada caso

**Nemo.** Que las cuatro condiciones acaban con 26 de 26. La línea de la
telemetría al final de cada condición lo dice. Si alguna sale con truncados,
es el mismo techo de 16.000 fichas de salida que los demás y no es un problema
del modelo.

**La cata.** Que los ficheros salen con el sufijo `__voc`
(`llama-3.1-8b__A__voc.json`) y que al arrancar imprime
`cata de vocabulario ACTIVA: 27 clases añadidas al prompt de sistema`. Si no
aparece esa línea, la variable no llegó y estarías repitiendo la celda base.

---

## Lo que NO hay que hacer

- No levantar los dos servidores a la vez. Se reparten la memoria y no hace
  falta: las celdas van en serie.
- No lanzar la cata con el servidor de Nemo encendido: compiten por la GPU.
- No ejecutar la cata sin `VOCABULARIO_SOC=1`. El guion la exporta él mismo,
  así que basta con usar el guion y no `ejecutar_celda.py` a pelo.
- No mezclar en la misma tabla las celdas `__voc` con las catorce base: tienen
  huella de configuración distinta y `agregar_matriz.py` se niega, que es justo
  lo que debe hacer. La cata se compara aparte, celda contra celda.

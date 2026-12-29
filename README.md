# TFM sobre recomendación
**ACLARACION**: Todos los comandos y ejecuciones se realizaron sobre la terminal de powershell.
## Preparacion del entorno Entorno
La version de python utilizada para este proyecto es la `3.11.9`, que se descarga en este [enlace](https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe). Para la ejecucion de Pyspark en local, fue necesario instalar la version de Java 21, que se encuentra en el siguiente [enlace](https://download.oracle.com/java/21/archive/jdk-21.0.12.1_windows-x64_bin.exe). 
### Librerias a instalar
```powershell
python -m pip install --upgrade pip
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
### Variables del sistema a definir
Asimismo, para el funcionamiento de Java, se debe crear una nueva variable de entorno del sistema llamada `JAVA_HOME` y añadir esta variable al `Path` del sistema:
```bash
# Creacion de la variable
JAVA_HOME=C:\Program Files\Java\jdk-21
# Añadir al Path
%JAVA_HOME%\bin
```
Además, para el funcionamiento de Pyspark, se deben definir las variables `SPARK_HOME`, `PYSPARK_DRIVER_PYTHON` y `PYSPARK_PYTHON` de la siguiente manera:

```powershell
New-Item -ItemType Junction `
    -Path "C:\TFM_Spark" `
    -Target "C:\Users\brais\Documents\Master\segundo_año\TFM\TFM\.venv\Lib\site-packages\pyspark"
```
```powershell
SPARK_HOME=C:\TFM_Spark
PYSPARK_PYTHON=C:\Users\brais\Documents\Master\segundo_año\TFM\TFM\.venv\Scripts\python.exe
PYSPARK_DRIVER_PYTHON=C:\Users\brais\Documents\Master\segundo_año\TFM\TFM\.venv\Scripts\python.exe
```
## Datos
Los datasets se descargan de [GroupLens](https://grouplens.org/datasets/movielens/) y se descomprimen en `data/raw/`:
- [MovieLens 100K](https://files.grouplens.org/datasets/movielens/ml-100k.zip) → `data/raw/ml-100k/`
- [MovieLens 1M](https://files.grouplens.org/datasets/movielens/ml-1m.zip) → `data/raw/ml-1m/`
- [MovieLens 10M](https://files.grouplens.org/datasets/movielens/ml-10m.zip) → `data/raw/ml-10M100K/`

## Librerias a instalar
- Por tema de compatibilidad, se va a usar python 3.11 en principio, ya que para Spark 3.5.x y la 4.x sirve y para Lenskit tambien
```bash
python -m pip install --upgrade pip
py -3.11 -m venv .venv && source .venv/Scripts/activate
pip install -r requirements.txt
```
## Ejecución del codigo
- El archivo run.py permite controlar la ejecución de los experimentos mediante diferentes argumentos o *flags*, evitando tener que modificar el código fuente cada vez que se quiera probar una configuración distinta. A continuación, se muestra un ejemplo de ejecución y una tabla con la descripción de cada argumento, los valores que admite y su valor por defecto.
## Argumentos de ejecución
El archivo `run.py` permite configurar y ejecutar los experimentos mediante los siguientes argumentos:

| Flag | Descripción | Valores admitidos | Valor por defecto |
|---|---|---|---|
| `--stage` | Fase del experimento que se desea ejecutar.  | `prep`, `als` | `prep`, `als` |
| `--datasets` | Conjuntos de datos sobre los que se realizarán los experimentos. Admite uno o varios datasets. | `ml-100k`, `ml-1m`, `ml-10m` | Todos |
| `--library` | Implementación de **ALS** que se utilizará. | `lenskit`, `pyspark` | `lenskit` |
| `--reps` | Número de repeticiones de cada configuración experimental. | Enteros mayores que 0 | `1` |
| `--warmup` | Número de ejecuciones de calentamiento de la fase de preparación de datos. | Enteros mayores o iguales que 0 | `1` |
| `--factors` | Número de factores latentes del modelo **ALS**. Corresponde a `embedding_size` en **LensKit** y `rank` en **PySpark**. | Uno o varios enteros positivos. Ejemplo: `20 50 100` | `50` |
| `--iterations` | Número de iteraciones del algoritmo **ALS**. Corresponde a `epochs` en **LensKit** y `maxIter` en **PySpark**. | Uno o varios enteros positivos. Ejemplo: `5 10 20` | `10` |
| `--regularization` | Valor del parámetro de regularización del modelo. Corresponde a `regularization` en **LensKit** y `regParam` en **PySpark**. | Uno o varios valores numéricos positivos. Ejemplo: `0.01 0.1 1.0` | `0.1` |
| `--damping` | Parámetro específico de **LensKit**, siempre que esté soportado por la versión utilizada. | Valor numérico | `5.0` |

**IMPORTANTE:** Los argumentos `--factors`, `--iterations` y `--regularization` permiten indicar varios valores para generar distintas configuraciones experimentales. Por ejemplo, utilizar tres valores para cada uno de estos parámetros genera \(3 \times 3 \times 3 = 27\) configuraciones. Si se establecen tres repeticiones mediante `--reps 3`, se realizarán 81 ejecuciones por dataset e implementación.

El argumento `--warmup` se aplica actualmente a la preparación de datos, no a los experimentos **ALS**. Asimismo, `--damping` es específico de **LensKit** y no debe considerarse un parámetro equivalente en **PySpark**.

### Ejemplo de ejecución
```bash
python run.py --stage als --datasets ml-100k --library pyspark --reps 1 --factors 20 --iterations 5 --regularization 0.1
```
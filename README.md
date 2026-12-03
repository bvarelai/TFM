# TFM sobre recomendación


## Entorno
La version de python utilizada para este proyecto es la `3.12.10`, que se puede descargar [aqui](https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe)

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
pip install matplotlib seaborn plotly
pip freeze > requirements.txt
python prepare_data.py ml-100k
```
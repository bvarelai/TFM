from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DATASET_DIRS = {
    "ml-100k": "ml-100k",
    "ml-1m": "ml-1m",
    "ml-10m": "ml-10m",
}

COLUMNS = ["user_id", "item_id", "rating", "timestamp"]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

RESULTS_DIR = BASE_DIR / "result"
RUNS_CSV = RESULTS_DIR / "results.csv"
ENV_JSON = RESULTS_DIR / "environment.json"

FIG_PREP_DIR = RESULTS_DIR / "figures" / "prep"
FIG_ALS_DIR = RESULTS_DIR / "figures" / "als"

ALL_DATASETS = ["ml-100k", "ml-1m", "ml-10m"]
ALL_LIBRARIES = ["lenskit", "pyspark"]
ALL_STAGES = ["prep", "als"]

LABELS = {"ml-100k": "MovieLens 100K", "ml-1m": "MovieLens 1M", "ml-10m": "MovieLens 10M"}
PACKAGES = ["pandas", "numpy", "scipy", "pyarrow", "pyspark", "lenskit", "xgboost", "psutil"]
K = 20
RELEVANT_THRESHOLD = 4.0  # solo para evaluar ranking, no para entrenar
MIN_USER_INTERACTIONS = 5
MIN_ITEM_INTERACTIONS = 1
TEST_RATIO = 0.2
VAL_RATIO = 0.1
DS_COLORS = {"ml-100k": "#4C72B0", "ml-1m": "#DD8452", "ml-10m": "#55A868"}
FIELDS = [
    # Identificación de la ejecución
    "run_id",
    "fecha",
    "equipo",
    "dataset",
    "implementacion",
    "modelo",
    "nucleos",
    "nucleos_disponibles",
    "calentamiento",
    "repeticion",

    # Fase y tiempos
    "fase",
    "segundos",

    # Tamaño de los datos
    "n_raw",
    "n_train",
    "n_val",
    "n_test",

    # Hiperparámetros ALS
    "factores",
    "iteraciones",
    "regularizacion",
    "damping",

    # Métricas de evaluación
    "rmse",
    "mae",
    "coverage",

    # Recursos
    "mem_pico_mb",
    "cpu_pct",
]

PHASES = ["load", "clean_filter", "split", "save"]
PHASE_LABELS = {
    "load": "Carga",
    "clean_filter": "Limpieza y filtrado",
    "split": "Partición",
    "save": "Guardado",
}
PHASE_COLORS = {
    "load": "#264653",
    "clean_filter": "#2a9d8f",
    "split": "#e9c46a",
    "save": "#e76f51",
}

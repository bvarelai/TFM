from pathlib import Path
import pandas as pd
import numpy as np
from src.tfm_als.config import RAW_DIR, COLUMNS, RAW_DATASET_DIRS

# --------------------------------------------------------------------------
# Carga
# --------------------------------------------------------------------------

def find_dataset_file(dataset: str, filename: str) -> Path:
    """
    Localiza un archivo del dataset aunque esté dentro
    de una o varias carpetas anidadas.
    """
    dataset_dir = RAW_DIR / RAW_DATASET_DIRS[dataset]

    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"No existe el directorio del dataset: {dataset_dir}"
        )

    matches = list(dataset_dir.rglob(filename))

    if not matches:
        raise FileNotFoundError(
            f"No se ha encontrado {filename} dentro de {dataset_dir}"
        )

    if len(matches) > 1:
        raise ValueError(
            f"Se han encontrado varios archivos {filename}: {matches}"
        )

    return matches[0]


def validate_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Comprueba la estructura y la validez básica de los datos
    originales de MovieLens.

    Si encuentra algún problema, lanza una excepción.
    """

    # 1. Comprobar que el DataFrame no está vacío
    if df.empty:
        raise ValueError("El dataset está vacío.")

    # 2. Comprobar las columnas y su orden
    if list(df.columns) != COLUMNS:
        raise ValueError(
            f"Columnas incorrectas. "
            f"Se esperaban {COLUMNS}, "
            f"pero se encontraron {list(df.columns)}."
        )

    # 3. Comprobar valores nulos
    null_counts = df.isnull().sum()

    if null_counts.any():
        raise ValueError(
            f"Se han encontrado valores nulos:\n{null_counts}"
        )

    # 4. Comprobar que las columnas son numéricas
    numeric_df = df.copy()

    for column in COLUMNS:
        numeric_df[column] = pd.to_numeric(
            numeric_df[column],
            errors="coerce"
        )

    # Detectar valores que no se pueden convertir a números
    if numeric_df.isnull().any().any():
        invalid_counts = numeric_df.isnull().sum()

        raise ValueError(
            f"Se han encontrado valores no numéricos:\n"
            f"{invalid_counts}"
        )

    # 5. Comprobar que no existen valores infinitos
    if not np.isfinite(numeric_df.to_numpy()).all():
        raise ValueError(
            "Se han encontrado valores infinitos o no finitos."
        )

    # 6. Los identificadores deben ser enteros positivos
    for column in ["user_id", "item_id"]:

        values = numeric_df[column]

        if (values <= 0).any():
            raise ValueError(
                f"La columna {column} contiene valores "
                "no positivos."
            )

        if not np.equal(values, np.floor(values)).all():
            raise ValueError(
                f"La columna {column} contiene "
                "identificadores no enteros."
            )

    # 7. Comprobar el rango de las valoraciones
    ratings = numeric_df["rating"]

    if ((ratings < 0.5) | (ratings > 5.0)).any():
        raise ValueError(
            "Se han encontrado ratings fuera del rango [0.5, 5.0]."
        )

    # 8. Comprobar que los ratings avanzan en intervalos de 0.5
    if not np.isclose(
        ratings * 2,
        np.round(ratings * 2)
    ).all():
        raise ValueError(
            "Se han encontrado ratings que no corresponden "
            "a incrementos de 0.5."
        )

    # 9. Los timestamps deben ser enteros no negativos
    timestamps = numeric_df["timestamp"]

    if (timestamps < 0).any():
        raise ValueError(
            "Se han encontrado timestamps negativos."
        )

    if not np.equal(
        timestamps,
        np.floor(timestamps)
    ).all():
        raise ValueError(
            "Se han encontrado timestamps no enteros."
        )

    return df

def load_and_standardize_data(dataset: str) -> pd.DataFrame:
    if dataset == "ml-100k":
        file_path = find_dataset_file(dataset, "u.data")
        df = pd.read_csv(
            file_path,
            sep="\t",
            names=COLUMNS
        )        
    elif dataset == "ml-1m":
        file_path = find_dataset_file(dataset, "ratings.dat")
        df = pd.read_csv(
            file_path,
            sep="::",
            engine="python",
            names=COLUMNS
        )
    elif dataset == "ml-10m": 
         file_path = find_dataset_file(dataset, "ratings.dat")
         df = pd.read_csv(
            file_path,
            sep="::",
            engine="python",
            names=COLUMNS
        )
    else:
        raise ValueError(f"Dataset no soportado: {dataset}")

    df = validate_raw_data(df)
    
    return df.astype(
        {
            "user_id": "int32",
            "item_id": "int32",
            "rating": "float32",
            "timestamp": "int64"
        }
    )


# --------------------------------------------------------------------------
# Limpieza y filtrado
# --------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    n_inicial = len(df)

    if (df["user_id"] <= 0).any():
        raise ValueError("Existen identificadores de usuario no válidos.")

    if (df["item_id"] <= 0).any():
        raise ValueError("Existen identificadores de ítem no válidos.")

    if (df["rating"] <= 0).any():
        raise ValueError("Existen valoraciones no positivas.")
        
    # Filas incompletas
    df = df.dropna()
    # Duplicados exactos
    df = df.drop_duplicates().copy()
    
    # Detectar valoraciones repetidas usuario-item
    duplicated = df.duplicated(subset=["user_id", "item_id"], keep=False)
    if duplicated.any():
        duplicated_rows = df.loc[
           duplicated,
           ["user_id", "item_id", "rating", "timestamp"]
        ]
        raise ValueError(
            f"Se han encontrado {len(duplicated_rows)} filas "
            "con pares usuario-ítem duplicados."
        )    
    print(f"[clean] filas eliminadas: {n_inicial - len(df)}")
    
    # Comprobar que no haya valores no numericos en las columnas numericas
    numeric_columns = ["user_id", "item_id", "rating", "timestamp"]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=numeric_columns)
    
    return df


def filter_min_interactions(df, min_user: int, min_item: int) -> pd.DataFrame:
    """
    Filtra usuarios e items con pocas interacciones.
    Se repite hasta que ambos criterios se cumplan a la vez, porque
    quitar items puede dejar a un usuario por debajo del minimo.
    """
    n_inicial = len(df)

    while True:
      n_antes = len(df)
      
      ## Contar items distintos por usuario
      user_counts = df.groupby("user_id")["item_id"].nunique()  
      valid_users = user_counts[user_counts >= min_user].index
      df = df[df["user_id"].isin(valid_users)]
    
      ## Contar usuarios distintos por item
      item_counts = df.groupby("item_id")["user_id"].nunique()
      valid_items = item_counts[item_counts >= min_item].index
      df = df[df["item_id"].isin(valid_items)]

      if len(df) == n_antes:
          break
    
    if df.empty:
        raise ValueError(
            "El filtrado ha eliminado todas las interacciones."
    )
    
    print(f"[filter] interacciones eliminadas: {n_inicial - len(df)}")
    return df.copy()

# --------------------------------------------------------------------------
# Estadisticas
# --------------------------------------------------------------------------
def get_dataset_stats(df: pd.DataFrame) -> dict:
    
    if df.empty:
        raise ValueError(
            "No se pueden calcular estadísticas de un dataset vacío."
    )

    """Devuelve las estadisticas como dict serializable a JSON."""
    num_users = int(df["user_id"].nunique())
    num_items = int(df["item_id"].nunique())
    num_interactions = int(len(df))

    per_user = df.groupby("user_id").size()
    per_item = df.groupby("item_id").size()

    return {
        "num_users": num_users,
        "num_items": num_items,
        "num_interactions": num_interactions,
        "sparsity": float(1 - num_interactions / (num_users * num_items)),
        "rating_mean": float(df["rating"].mean()),
        "rating_std": (
            float(df["rating"].std())
            if len(df) > 1
            else 0.0
        ),   
        "rating_distribution": {
            str(k): int(v)
            for k, v in df["rating"].value_counts().sort_index().items()
        },
        "interactions_per_user": {
            "min": int(per_user.min()),
            "median": float(per_user.median()),
            "mean": float(per_user.mean()),
            "max": int(per_user.max()),
        },
        "interactions_per_item": {
            "min": int(per_item.min()),
            "median": float(per_item.median()),
            "mean": float(per_item.mean()),
            "max": int(per_item.max()),
        },
        "timestamp_min": int(df["timestamp"].min()),
        "timestamp_max": int(df["timestamp"].max()),
        "memory_mb": float(df.memory_usage(deep=True).sum() / 1e6),
    }


def show_dataset_stats(df: pd.DataFrame) -> None:
    stats = get_dataset_stats(df)
    print(f"Numero de usuarios: {stats['num_users']}")
    print(f"Numero de peliculas: {stats['num_items']}")
    print(f"Numero de interacciones: {stats['num_interactions']}")
    print(f"Esparsidad: {stats['sparsity']:.4f}")
    print(f"Rating medio: {stats['rating_mean']:.3f} (std {stats['rating_std']:.3f})")
    print(f"Memoria: {stats['memory_mb']:.1f} MB")

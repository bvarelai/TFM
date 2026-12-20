import numpy as np
import pandas as pd

def split_data_temporal(df: pd.DataFrame, test_ratio: float = 0.2, val_ratio: float = 0.1):
    """
    Split temporal por usuario (vectorizado, sin bucle groupby).

    Para cada usuario, ordenado por timestamp:
      - las ultimas  test_ratio interacciones -> test
      - las siguientes val_ratio anteriores    -> val (para entrenar el ranker)
      - el resto                               -> train (para entrenar ALS)

    Cada usuario aporta como minimo 1 interaccion a test (y a val si
    val_ratio > 0). Es determinista: el desempate por item_id evita que
    los timestamps repetidos de MovieLens cambien el orden entre ejecuciones.
        

    Usuario con 10 valoraciones, ordenadas de más antigua a más reciente:

        [1][2][3][4][5][6][7] [8] [9][10]
        └──────  train ─────┘ └val┘└test┘
                (70 %)        (10%) (20%)

    """
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio debe estar entre 0 y 1.")

    if not 0 <= val_ratio < 1:
        raise ValueError("val_ratio debe estar entre 0 y 1.")

    if test_ratio + val_ratio >= 1:
        raise ValueError("La suma de test_ratio y val_ratio debe ser menor que 1.")

    if df.empty:
        raise ValueError("No se puede dividir un Dataframe vacío.")
    
    df = df.sort_values(["user_id", "timestamp", "item_id"]).reset_index(drop=True)

    grp = df.groupby("user_id")["item_id"]
    pos = grp.cumcount()
    n = grp.transform("size")

    n_test = np.maximum(1, np.floor(n * test_ratio)).astype(int)
    if val_ratio > 0:
        n_val = np.maximum(1, np.floor(n * val_ratio)).astype(int)
    else:
        n_val = pd.Series(0, index=df.index)

    is_test = pos >= (n - n_test)
    is_val = (pos >= (n - n_test - n_val)) & ~is_test

    train = df[~is_test & ~is_val].reset_index(drop=True)
    val = df[is_val].reset_index(drop=True)
    test = df[is_test].reset_index(drop=True)
    return train, val, test


def drop_items_not_in_train(train: pd.DataFrame, *others: pd.DataFrame, return_stats: bool = False):
    """
    Quita de val/test las interacciones con items que no estan en train
    (ALS no puede predecirlos). Misma politica para todas las implementaciones.
    Opcionalmente devuelve estadisticas de las eliminaciones.
    """
    known_items = set(train["item_id"])
    result = []
    stats = {}

    for i, part in enumerate(others):
        if i == 0:
            name = "val"
        elif i == 1:
            name = "test"
        else:
            name = f"partition_{i + 1}"
        
        mask = part["item_id"].isin(known_items)
        total = len(part)
        discarded = int((~mask).sum())
        remaining = int(mask.sum())

        percentage = (
            discarded / total * 100
            if total > 0 else 0.0
        )

        stats[name] = {
            "original_interactions": total,
            "discarded_interactions": discarded,
            "remaining_interactions": remaining,
            "discarded_percentage": percentage
        }

        result.append(
            part[mask].reset_index(drop=True)
        )

        print(
            f"[split] {name}: {discarded}/{total} "
            f"interacciones descartadas "
            f"({percentage:.2f} %)"
        )

    if return_stats:
        return result, stats
    
    return result

def check_temporal_order(earlier, later, earlier_name, later_name):
    if earlier.empty or later.empty:
        return

    last_earlier = (
        earlier.groupby("user_id")["timestamp"].max()
    )

    first_later = (
        later.groupby("user_id")["timestamp"].min()
    )

    # Usuarios presentes en ambas particiones
    common_users = last_earlier.index.intersection(
        first_later.index
    )

    if (
        last_earlier.loc[common_users]
        > first_later.loc[common_users]
    ).any():
        raise ValueError(
            f"Fuga temporal: hay interacciones de "
            f"{earlier_name} posteriores a {later_name}."
        )



def validate_split(train, val, test):
    """Comprueba que el split es valido; lanza ValueError si no."""
    train_users = set(train["user_id"])

    for name, part in (("val", val), ("test", test)):
        if len(part) == 0:
            continue

        # Todo usuario de val/test debe existir en train
        if not set(part["user_id"]).issubset(train_users):
            raise ValueError(f"{name} contiene usuarios que no estan en train.")

        # No puede haber pares (usuario, item) repetidos entre particiones
        overlap = train.merge(part, on=["user_id", "item_id"], how="inner")
        if len(overlap) > 0:
            raise ValueError(f"Hay pares usuario-item compartidos entre train y {name}.")

    if len(val) > 0 and len(test) > 0:
        if len(val.merge(test, on=["user_id", "item_id"], how="inner")) > 0:
            raise ValueError("Hay pares usuario-item compartidos entre val y test.")

    # Comprobar el orden temporal: no puede haber interacciones de train posteriores a val/test
    # la primera debe ser anterior o igual a la segunda.
    check_temporal_order(train, val, "train", "val")
    check_temporal_order(val, test, "val", "test")
    check_temporal_order(train, test, "train", "test")

def get_split_stats(train, val, test):
    stats = {}

    for name, part in (
        ("train", train),
        ("validation", val),
        ("test", test)
    ):
        if part.empty:
            stats[name] = {
                "num_users": 0,
                "num_items": 0,
                "num_interactions": 0,
                "sparsity": None,
                "rating_mean": None,
                "rating_std": None,
                "rating_distribution": {},
                "interactions_per_user": {},
                "interactions_per_item": {},
                "timestamp_min": None,
                "timestamp_max": None,
                "memory_mb": 0.0

            }
            continue

        per_user = part.groupby("user_id").size()
        per_item = part.groupby("item_id").size()
        
        num_users = part["user_id"].nunique()
        num_items = part["item_id"].nunique()
        num_interactions = len(part)

        stats[name] = {
            "num_users": int(num_users),
            "num_items": int(num_items),
            "num_interactions": int(num_interactions),

            "sparsity": float(
                1 - num_interactions / (num_users * num_items)
            ),

            "rating_mean": float(part["rating"].mean()),

            "rating_std": (
                float(part["rating"].std())
                if len(part) > 1 else 0.0
            ),
            
            "rating_distribution": {
                str(k): int(v)
                for k, v in part["rating"].value_counts()
                .sort_index().items()
            },

            "interactions_per_user": {
                "min": int(per_user.min()),
                "median": float(per_user.median()),
                "mean": float(per_user.mean()),
                "max": int(per_user.max())
            },

             "interactions_per_item": {
                "min": int(per_item.min()),
                "median": float(per_item.median()),
                "mean": float(per_item.mean()),
                "max": int(per_item.max())
            },

            "timestamp_min": int(part["timestamp"].min()),
            "timestamp_max": int(part["timestamp"].max()),

            "memory_mb": float(
                part.memory_usage(deep=True).sum() / 1e6
            )
        }
    return stats
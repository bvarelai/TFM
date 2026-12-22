import json
import time
import pandas as pd

from lenskit.data import from_interactions_df, ItemListCollection, UserIDKey
from lenskit.als import BiasedMFScorer
from lenskit.pipeline import predict_pipeline
from lenskit.batch import predict

from src.tfm_als.config import PROCESSED_DIR, RESULTS_DIR, RUNS_CSV, K, RELEVANT_THRESHOLD
from src.tfm_als.utils.bench_utils import append_rows, make_row, new_run_id
from src.tfm_als.evaluation.metrics import rating_metrics


def run_lenskit(
    dataset: str,
    embedding_size: int = 50,
    epochs: int = 10,
    regularization: float = 0.1,
    damping: float = 5.0,
    rep: int = 0
) -> pd.DataFrame:

    # 1. Cargar las particiones
    dataset_dir = PROCESSED_DIR / dataset

    load_start = time.perf_counter()

    train_df = pd.read_parquet(dataset_dir / "train.parquet")
    val_df = pd.read_parquet(dataset_dir / "val.parquet")
    test_df = pd.read_parquet(dataset_dir / "test.parquet")

    load_s = time.perf_counter() - load_start

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Al menos uno de los DataFrames está vacío.")

    # 2. Preparar los datos para LensKit
    prepare_start = time.perf_counter()

    train_interactions = train_df[
        ["user_id", "item_id", "rating"]
    ].copy()

    train_ds = from_interactions_df(
        train_interactions,
        user_col="user_id",
        item_col="item_id",
        rating_col="rating"
    )

    test_pairs = ItemListCollection.from_df(
        test_df[["user_id", "item_id", "rating"]].copy(),
        UserIDKey
    )

    prepare_s = time.perf_counter() - prepare_start

    # 3. Crear el modelo
    als = BiasedMFScorer(
        embedding_size=embedding_size,
        epochs=epochs,
        regularization=regularization,
        damping=damping
    )

    pipe = predict_pipeline(
        als,
        fallback=False
    )

    # 4. Entrenar
    fit_start = time.perf_counter()

    pipe.train(train_ds)

    fit_s = time.perf_counter() - fit_start


    # 5. Predecir
    predict_start = time.perf_counter()

    predictions = predict(pipe, test_pairs)

    predict_s = time.perf_counter() - predict_start

    preds_df = predictions.to_df()

    common = dict(
        run_id=run_id,
        dataset=dataset,
        implementacion="lenskit",
        modelo="ALS",
        calentamiento=0,
        repeticion=rep,
        n_train=len(train_df),
        n_test=len(test_df),
        factores=embedding_size,
        iteraciones=epochs,
        regularizacion=regularization,
        damping=damping,
    )

    rows = [
        make_row(**common, fase="prepare", segundos=prepare_s),
        make_row(**common, fase="fit", segundos=fit_s),
        make_row(**common, fase="predict", segundos=predict_s),
    ]
    
    # 7. Calcular métricas
    evaluate_start = time.perf_counter()

    metrics = rating_metrics(
        preds=preds_df,
        test=test_df
    )

    evaluate_s = time.perf_counter() - evaluate_start

    rmse = metrics["RMSE"]
    mae = metrics["MAE"]
    coverage = metrics["coverage"]

    
    # 8. Guardar predicciones
    run_id = new_run_id()
    config_id = (
        f"k{embedding_size}_ep{epochs}_"
        f"reg{regularization}_damp{damping}_rep{rep}"
    )

    output_dir = (
        RESULTS_DIR / dataset / "lenskit" / config_id
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    preds_df.to_parquet(
        output_dir / "preds.parquet",
        index=False
    )

    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=4)

    # 9a. Registrar resultados 
    
    # 7. Guardar resultados
    
    save_start = time.perf_counter()

    preds_df.to_parquet(
        output_dir / "preds.parquet",
        index=False
    )

    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=4)

    run_info = {
        "run_id": run_id,
        "dataset": dataset,
        "implementacion": "lenskit",
        "modelo": "ALS",
        "embedding_size": embedding_size,
        "epochs": epochs,
        "regularization": regularization,
        "damping": damping,
        "repeticion": rep,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
    }

    with open(
        output_dir / "run_info.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(run_info, f, indent=4)

    save_s = time.perf_counter() - save_start


    # 9b. Registrar resultados en el CSV central

    common = dict(
        run_id=run_id,
        dataset=dataset,
        implementacion="lenskit",
        modelo="ALS",
        calentamiento=0,
        repeticion=rep,

        n_train=len(train_df),
        n_val=len(val_df),
        n_test=len(test_df),

        factores=embedding_size,
        iteraciones=epochs,
        regularizacion=regularization,
        damping=damping,
    )

    total_s = (
        load_s
        + prepare_s
        + fit_s
        + predict_s
        + evaluate_s
        + save_s
    )

    rows = [
        make_row(
            **common,
            fase="load",
            segundos=round(load_s, 4)
        ),
        make_row(
            **common,
            fase="prepare",
            segundos=round(prepare_s, 4)
        ),
        make_row(
            **common,
            fase="fit",
            segundos=round(fit_s, 4)
        ),
        make_row(
            **common,
            fase="predict",
            segundos=round(predict_s, 4)
        ),
        make_row(
            **common,
            fase="evaluate",
            segundos=round(evaluate_s, 4)
        ),
        make_row(
            **common,
            fase="save",
            segundos=round(save_s, 4)
        ),
        make_row(
            **common,
            fase="total_modelo",
            segundos=round(total_s, 4),
            rmse=rmse,
            mae=mae,
            coverage=coverage
        ),
    ]

    append_rows(rows)

    # 10. Mostrar resumen
    # 8. Mostrar resumen
    print("\nEjecución LensKit finalizada")
    print(f"Dataset: {dataset}")
    print(f"Run ID: {run_id}")
    print(f"Configuración: {config_id}")
    print(f"Train: {len(train_df)}")
    print(f"Validation: {len(val_df)}")
    print(f"Test: {len(test_df)}")
    print(f"Cobertura: {coverage:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")

    print(f"Tiempo de carga: {load_s:.4f} s")
    print(f"Tiempo de preparación: {prepare_s:.4f} s")
    print(f"Tiempo de entrenamiento: {fit_s:.4f} s")
    print(f"Tiempo de predicción: {predict_s:.4f} s")
    print(f"Tiempo de evaluación: {evaluate_s:.4f} s")
    print(f"Tiempo de guardado: {save_s:.4f} s")
    print(f"Tiempo total: {total_s:.4f} s")

    print(f"Resultados: {output_dir}")

    return pd.DataFrame(rows)


if __name__ == "__main__":
    result = run_lenskit(
        dataset="ml-100k",
        embedding_size=50,
        epochs=10,
        regularization=0.1,
        damping=5.0,
        rep=0
    )

    print(result)

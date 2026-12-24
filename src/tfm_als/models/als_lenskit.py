import json
import time
import pandas as pd

from lenskit.data import from_interactions_df, ItemListCollection, UserIDKey
from lenskit.als import BiasedMFScorer
from lenskit.pipeline import predict_pipeline
from lenskit.batch import predict

from src.tfm_als.config import PROCESSED_DIR, RESULTS_DIR
from src.tfm_als.utils.bench_utils import append_rows, make_row, new_run_id
from src.tfm_als.evaluation.metrics import rating_metrics


def _run_lenskit(
    dataset: str,
    embedding_size: int = 50,
    epochs: int = 10,
    regularization: float = 0.1,
    damping: float = 5.0,
    rep: int = 0,
    final: bool = True,
    best_validation_rmse: float | None = None
) -> pd.DataFrame:

    # 1. Cargar las particiones
    dataset_dir = PROCESSED_DIR / dataset

    load_start = time.perf_counter()

    train_df = pd.read_parquet(dataset_dir / "train.parquet")
    val_df = pd.read_parquet(dataset_dir / "val.parquet")

    if final:
        test_df = pd.read_parquet(dataset_dir / "test.parquet")
    else :
        test_df = None
   
    load_s = time.perf_counter() - load_start

    run_id = new_run_id()
    
    if train_df.empty:
        raise ValueError("El conjunto train está vacío.")

    if val_df.empty:
        raise ValueError("El conjunto validation está vacío.")

    if final and test_df.empty:
        raise ValueError("El conjunto test está vacío.")

    # 2. Preparar los datos para LensKit
    prepare_start = time.perf_counter()

    if final:
        # Para la evaluación final aprovechamos train + validation.
        fit_df = pd.concat(
            [train_df, val_df],
            ignore_index=True,
        )
        evaluation_df = test_df
        evaluation_name = "test"  

    else:
        # Durante el tuning solo entrenamos con train.
        fit_df = train_df.copy()

        evaluation_df = val_df
        evaluation_name = "validation"

    
    train_interactions = fit_df[
        ["user_id", "item_id", "rating"]
    ].copy()

    train_ds = from_interactions_df(
        train_interactions,
        user_col="user_id",
        item_col="item_id",
        rating_col="rating"
    )

    evaluation_pairs = ItemListCollection.from_df(
        evaluation_df[
            ["user_id", "item_id", "rating"]
        ].copy(),
        UserIDKey,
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

    predictions = predict(
        pipe,
        evaluation_pairs,
    )

    predict_s = time.perf_counter() - predict_start

    preds_df = predictions.to_df()

    # 6. Calcular métricas
     
    evaluate_start = time.perf_counter()
    
    metrics = rating_metrics(
        preds=preds_df,
        test=evaluation_df
    )

    evaluate_s = time.perf_counter() - evaluate_start

    rmse = metrics["RMSE"]
    mae = metrics["MAE"]
    coverage = metrics["coverage"] 
     
    # 7. Preparar info ejecucion
    
    config_id = (
        f"k{embedding_size}_"
        f"ep{epochs}_"
        f"reg{regularization}_"
        f"damp{damping}_"
        f"rep{rep}"
    )

    if final:
        output_dir = (
            RESULTS_DIR
            / dataset
            / "lenskit"
            / "final"
            / "best_config"
            / run_id
        )
        stage = "final"

    else:
        output_dir = (
            RESULTS_DIR
            / dataset
            / "lenskit"
            / "tuning"
            / config_id
            / run_id
        )
        stage = "tuning"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
  
   # 8. Guardar predicciones y metricas

    save_start = time.perf_counter()
   
    preds_df.to_parquet(
        output_dir / "preds.parquet",
        index=False
    )

    metrics_filename = (
        "test_metrics.json"
        if final
        else "validation_metrics.json"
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
        "etapa": stage,
        "config_id": config_id,
        "embedding_size": embedding_size,
        "epochs": epochs,
        "regularization": regularization,
        "damping": damping,
        "repeticion": rep,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_train_fit": len(fit_df),
        "n_test": len(test_df) if final else None,
        "conjunto_evaluacion": evaluation_name,
        "best_validation_rmse": best_validation_rmse,
    }
   
    with open(
        output_dir / "run_info.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(run_info, f, indent=4)
   
    save_s = time.perf_counter() - save_start

    # 9. Registrar tiempos y metricas en el CSV principal
    common = dict(
        run_id=run_id,
        dataset=dataset,
        implementacion="lenskit",
        modelo="ALS",
        calentamiento=0,
        repeticion=rep,
        n_train=len(train_df),
        n_val=len(val_df),
        factores=embedding_size,
        iteraciones=epochs,
        regularizacion=regularization,
        damping=damping,
    )

    # n_test solo se registra en la evaluación final.
    if final:
        common["n_test"] = len(test_df)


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
            fase=f"predict_{evaluation_name}",
            segundos=round(predict_s, 4),
        ),
        make_row(
            **common,
            fase=f"evaluate_{evaluation_name}",
            segundos=round(evaluate_s, 4),
        ),
        make_row(
            **common,
            fase="save",
            segundos=round(save_s, 4),
        ),
        make_row(
            **common,
            fase="total_modelo",
            segundos=round(total_s, 4),
            rmse=rmse,
            mae=mae,
            coverage=coverage,
        ),
    ]
    append_rows(rows)

    #10. Mostrar Resumen

    print("\nEjecución LensKit finalizada")
    print(f"Etapa: {stage}")
    print(f"Dataset: {dataset}")
    print(f"Run ID: {run_id}")
    print(f"Configuración: {config_id}")

    print(f"Train original: {len(train_df)}")
    print(f"Validation: {len(val_df)}")
    print(f"Datos utilizados para entrenar: {len(fit_df)}")

    if final:
        print(f"Test: {len(test_df)}")

    print(f"Conjunto evaluado: {evaluation_name}")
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


# Funcion 1: Tuning    
def run_lenskit(
    dataset: str,
    embedding_size: int = 50,
    epochs: int = 10,
    regularization: float = 0.1,
    damping: float = 5.0,
    rep: int = 0,
) -> pd.DataFrame:
    """
    Ejecuta una configuración durante el tuning.

    Entrena con train y evalúa sobre validation.
    No utiliza el conjunto test.
    """

    return _run_lenskit(
        dataset=dataset,
        embedding_size=embedding_size,
        epochs=epochs,
        regularization=regularization,
        damping=damping,
        rep=rep,
        final=False,
    )


# Funcion 2: Evaluacion final

def evaluate_final_lenskit(
    dataset: str,
    embedding_size: int,
    epochs: int,
    regularization: float,
    damping: float = 5.0,
    best_validation_rmse: float | None = None,
) -> pd.DataFrame:
    """
    Evalúa la mejor configuración seleccionada durante el tuning.

    Reentrena con train + validation y evalúa sobre test.
    """

    return _run_lenskit(
        dataset=dataset,
        embedding_size=embedding_size,
        epochs=epochs,
        regularization=regularization,
        damping=damping,
        rep=0,
        final=True,
        best_validation_rmse=best_validation_rmse,
    )


# =============================================================
# EJECUCIÓN INDIVIDUAL DE PRUEBA
# =============================================================

if __name__ == "__main__":

    result = run_lenskit(
        dataset="ml-100k",
        embedding_size=50,
        epochs=10,
        regularization=0.1,
        damping=5.0,
        rep=0,
    )

    print(result)

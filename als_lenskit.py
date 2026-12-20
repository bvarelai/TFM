import time
import pandas as pd

from lenskit.data import from_interactions_df, ItemListCollection, UserIDKey
from lenskit.als import BiasedMFScorer
from lenskit.pipeline import predict_pipeline
from lenskit.batch import predict

from config import PROCESSED_DIR, RESULTS_DIR, RUNS_CSV, K, RELEVANT_THRESHOLD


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
    test_df = pd.read_parquet(dataset_dir / "test.parquet")

    load_s = time.perf_counter() - load_start

    if train_df.empty or test_df.empty:
        raise ValueError("Train o test están vacíos.")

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

    # 5. Preparar los pares usuario-item de test
    test_pairs = ItemListCollection.from_df(
        test_df[["user_id", "item_id", "rating"]].copy(),
        UserIDKey
    )

    # 6. Predecir
    predict_start = time.perf_counter()

    predictions = predict(pipe, test_pairs)

    predict_s = time.perf_counter() - predict_start

    preds_df = predictions.to_df()

    # 7. Calcular métricas
    rmse, mae, n_evaluated = calculate_metrics(
        test_df,
        preds_df
    )

    coverage = n_evaluated / len(test_df)

    # 8. Guardar predicciones
    run_id = (
        f"k{embedding_size}_ep{epochs}_"
        f"reg{regularization}_damp{damping}_rep{rep}"
    )

    output_dir = (
        RESULTS_DIR / dataset / "lenskit" / run_id
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    preds_df.to_parquet(
        output_dir / "preds.parquet",
        index=False
    )

    # 9. Registrar resultados en el CSV central
    result = pd.DataFrame([{
        "dataset": dataset,
        "library": "lenskit",
        "model": "als_explicit",
        "run_id": run_id,
        "embedding_size": embedding_size,
        "epochs": epochs,
        "regularization": regularization,
        "damping": damping,
        "rep": rep,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "n_evaluated": n_evaluated,
        "coverage": coverage,
        "load_s": load_s,
        "prepare_s": prepare_s,
        "fit_s": fit_s,
        "predict_s": predict_s,
        "rmse": rmse,
        "mae": mae
    }])

    RUNS_CSV.parent.mkdir(parents=True, exist_ok=True)

    result.to_csv(
        RUNS_CSV,
        mode="a",
        header=not RUNS_CSV.exists(),
        index=False
    )

    # 10. Mostrar resumen
    print("\nEjecución LensKit finalizada")
    print(f"Dataset: {dataset}")
    print(f"Configuración: {run_id}")
    print(f"Train: {len(train_df)}")
    print(f"Test: {len(test_df)}")
    print(f"Predicciones evaluadas: {n_evaluated}")
    print(f"Cobertura: {coverage:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"Tiempo de carga: {load_s:.4f} s")
    print(f"Tiempo de preparación: {prepare_s:.4f} s")
    print(f"Tiempo de entrenamiento: {fit_s:.4f} s")
    print(f"Tiempo de predicción: {predict_s:.4f} s")
    print(f"Resultados: {RUNS_CSV}")

    return result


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

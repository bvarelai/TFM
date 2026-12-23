import numpy as np
import pandas as pd


from src.tfm_als.config import PROCESSED_DIR, RESULTS_DIR, K, RELEVANT_THRESHOLD


def rating_metrics(preds: pd.DataFrame, test: pd.DataFrame) -> dict:
    """RMSE/MAE solo sobre pares puntuados; coverage = pares puntuados / pares del test."""

    required_test = {"user_id", "item_id", "rating"}
    required_preds = {"user_id", "item_id", "score"}

    if not required_test.issubset(test.columns):
        raise ValueError(
            f"Faltan columnas en test: "
            f"{required_test - set(test.columns)}"
        )

    if not required_preds.issubset(preds.columns):
        raise ValueError(
            f"Faltan columnas en predictions: "
            f"{required_preds - set(preds.columns)}"
        )

    if test.empty:
        raise ValueError("El conjunto test está vacío.")

    if preds.duplicated(["user_id", "item_id"]).any():
        raise ValueError(
            "Existen predicciones duplicadas para pares usuario-item."
        )
    
    m = test[["user_id", "item_id", "rating"]].merge(
        preds[["user_id", "item_id", "score"]],
        on=["user_id", "item_id"], how="left", validate="one_to_one") 
        
    scored = m["score"].notna()

    n_test = len(m)
    n_evaluated = int(scored.sum())

    coverage = n_evaluated / n_test

    if n_evaluated == 0:
        raise ValueError(
            "No existen predicciones válidas para evaluar."
        )

    err = (
        m.loc[scored, "rating"]
        - m.loc[scored, "score"]
    )

    rmse = float(np.sqrt((err ** 2).mean()))
    mae = float(err.abs().mean())

    return {
        "RMSE": rmse,
        "MAE": mae,
        "coverage": float(coverage),
        "n_test": n_test,
        "n_evaluated": n_evaluated
    }


def ranking_metrics(recs: pd.DataFrame, test_rel, k: int) -> dict:

    from lenskit.data import ItemListCollection, UserIDKey
    from lenskit.metrics import RunAnalysis, NDCG, RecipRank
    
    items = ItemListCollection.from_df(
        recs[["user_id", "item_id", "score", "rank"]], UserIDKey)
    ra = RunAnalysis()
    ra.add_metric(NDCG(k=k))
    ra.add_metric(RecipRank(k=k))
    return ra.measure(items, test_rel).list_summary()["mean"].to_dict()


def evaluate(dataset: str, k: int = K) -> pd.DataFrame:
    
    from lenskit.data import ItemListCollection, UserIDKey
    
    test = pd.read_parquet(PROCESSED_DIR / dataset / "test.parquet")
    test_rel = ItemListCollection.from_df(
        test[test["rating"] >= RELEVANT_THRESHOLD], UserIDKey)

    rows = []
    # results/<dataset>/<producer>/<run_id>/recs.parquet  (lenskit, spark, ranker...)
    for recs_path in sorted((RESULTS_DIR / dataset).glob("*/*/recs.parquet")):
        run_dir = recs_path.parent
        recs_all = pd.read_parquet(recs_path)
        preds_path = run_dir / "preds.parquet"
        preds_all = pd.read_parquet(preds_path) if preds_path.exists() else None

        for (lib, model), df in recs_all.groupby(["library", "model"]):
            row = {"dataset": dataset, "library": lib, "model": model,
                   "run_id": run_dir.name, **ranking_metrics(df, test_rel, k)}
            if preds_all is not None:
                p = preds_all[(preds_all["library"] == lib) & (preds_all["model"] == model)]
                if len(p):
                    row.update(rating_metrics(p, test))
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(evaluate("ml-100k"))
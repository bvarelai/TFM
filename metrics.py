import numpy as np
import pandas as pd

from lenskit.data import ItemListCollection, UserIDKey
from lenskit.metrics import RunAnalysis, NDCG, RecipRank

from config import PROCESSED_DIR, RESULTS_DIR, K, RELEVANT_THRESHOLD


def rating_metrics(preds: pd.DataFrame, test: pd.DataFrame) -> dict:
    """RMSE/MAE solo sobre pares puntuados; coverage = pares puntuados / pares del test."""
    m = test[["user_id", "item_id", "rating"]].merge(
        preds[["user_id", "item_id", "score"]],
        on=["user_id", "item_id"], how="left")
    scored = m["score"].notna()
    err = m.loc[scored, "rating"] - m.loc[scored, "score"]
    return {"RMSE": float(np.sqrt((err ** 2).mean())),
            "MAE": float(err.abs().mean()),
            "coverage": float(scored.mean())}


def ranking_metrics(recs: pd.DataFrame, test_rel, k: int) -> dict:
    items = ItemListCollection.from_df(
        recs[["user_id", "item_id", "score", "rank"]], UserIDKey)
    ra = RunAnalysis()
    ra.add_metric(NDCG(k=k))
    ra.add_metric(RecipRank(k=k))
    return ra.measure(items, test_rel).list_summary()["mean"].to_dict()


def evaluate(dataset: str, k: int = K) -> pd.DataFrame:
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
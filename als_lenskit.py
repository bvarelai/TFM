import time
import pandas as pd

from lenskit.data import from_interactions_df, ItemListCollection, UserIDKey
from lenskit.als import BiasedMFScorer
from lenskit.basic import PopScorer
from lenskit.basic.bias import BiasScorer
from lenskit.pipeline import topn_pipeline
from lenskit.batch import recommend, predict

from config import PROCESSED_DIR, RESULTS_DIR, K, RELEVANT_THRESHOLD


def build_models(embedding_size, epochs, regularization, damping) -> dict:
    return {
        "als_explicit": dict(
            library="lenskit", predicts=True,
            scorer=BiasedMFScorer(embedding_size=embedding_size, epochs=epochs,
                                  regularization=regularization, damping=damping)),
        "bias": dict(library="baseline", predicts=True,
                     scorer=BiasScorer(damping=damping)),
        "popularity": dict(library="baseline", predicts=False,
                           scorer=PopScorer()),
    }


def run_lenskit(dataset: str, embedding_size: int = 50, epochs: int = 10,
                regularization: float = 0.1, damping: float = 5.0,
                n_jobs: int = 1, rep: int = 0) -> pd.DataFrame:
    run_id = f"k{embedding_size}_ep{epochs}_reg{regularization}_j{n_jobs}_rep{rep}"
    train_df = pd.read_parquet(PROCESSED_DIR / dataset / "train.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / dataset / "test.parquet")

    # Preparación de datos (se mide aparte)
    t0 = time.perf_counter()
    
    #### Error que me daba al ejecutar este archivo
    ##### Vienen de relationships.py, dentro de la librería, no de tu código. LensKit intenta asignar NaT a una columna de timestamps que es int64, y pandas avisa de que en el futuro eso será un error. Hoy no afecta a los resultados.
     ###Mi hipótesis es que desaparecerá si no le pasas la columna timestamp, que ALS no usa. Es una inferencia a partir del traceback, no la he podido ejecutar. Además es una buena decisión por sí misma: reduce memoria, algo que importará en ml-10m. En als_lenskit.py

    ### Timestamp no la usa es el algoritmo. BiasedMFScorer, BiasScorer y PopScorer no tienen ningún parámetro temporal en su configuración
    ##train_ds = from_interactions_df(train_df)

    train_ds = from_interactions_df(train_df[["user_id", "item_id", "rating"]])

    prepare_s = time.perf_counter() - t0

    # El test solo decide a quién recomendar y qué pares predecir; no entrena
    test_rel = test_df[test_df["rating"] >= RELEVANT_THRESHOLD]
    users = list(ItemListCollection.from_df(test_rel, UserIDKey).keys())
    test_pairs = ItemListCollection.from_df(test_df, UserIDKey)

    recs_out, preds_out, timings = [], [], []
    models = build_models(embedding_size, epochs, regularization, damping)

    for name, m in models.items():
        pipe = topn_pipeline(m["scorer"], predicts_ratings=m["predicts"], n=K)

        t0 = time.perf_counter()
        pipe.train(train_ds)
        fit_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        recs = recommend(pipe, users, n_jobs=n_jobs)
        rec_s = time.perf_counter() - t0

        r = recs.to_df()
        r.insert(0, "model", name)
        r.insert(0, "library", m["library"])
        recs_out.append(r)

        if m["predicts"]:
            p = predict(pipe, test_pairs, n_jobs=n_jobs).to_df()
            p.insert(0, "model", name)
            p.insert(0, "library", m["library"])
            preds_out.append(p)

        timings.append(dict(
            dataset=dataset, library=m["library"], model=name, run_id=run_id,
            embedding_size=embedding_size, epochs=epochs,
            regularization=regularization, damping=damping,
            n_jobs=n_jobs, rep=rep, n_train=len(train_df),
            n_rec_users=len(users), prepare_s=prepare_s,
            fit_s=fit_s, recommend_s=rec_s))

    out = RESULTS_DIR / dataset / "lenskit" / run_id
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(recs_out, ignore_index=True).to_parquet(out / "recs.parquet")
    pd.concat(preds_out, ignore_index=True).to_parquet(out / "preds.parquet")
    timings_df = pd.DataFrame(timings)
    timings_df.to_csv(out / "timings.csv", index=False)
    return timings_df


if __name__ == "__main__":
    print(run_lenskit("ml-100k"))
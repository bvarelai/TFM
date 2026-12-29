import json
import time

import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.storagelevel import StorageLevel
from pyspark.ml.recommendation import ALS

from src.tfm_als.config import PROCESSED_DIR, RESULTS_DIR
from src.tfm_als.utils.bench_utils import (
    append_rows,
    make_row,
    new_run_id,
)
from src.tfm_als.evaluation.metrics import rating_metrics


def _run_spark(
    dataset: str,
    rank: int = 50,
    max_iter: int = 10,
    reg_param: float = 0.1,
    rep: int = 0,
    final: bool = False,
    best_validation_rmse: float | None = None,
    seed: int = 42
) -> pd.DataFrame:

    spark = None

    try:
        # 1. Crear SparkSession y cargar las particiones

        dataset_dir = PROCESSED_DIR / dataset

        load_start = time.perf_counter()

        spark = (
            SparkSession.builder
            .master("local[*]")
            .appName(f"TFM-ALS-{dataset}")
            .config("spark.sql.shuffle.partitions", "8")
            .getOrCreate()
        )

        spark.sparkContext.setLogLevel("ERROR")

        train_raw = spark.read.parquet(
            str(dataset_dir / "train.parquet")
        )

        val_raw = spark.read.parquet(
            str(dataset_dir / "val.parquet")
        )

        if final:
            test_raw = spark.read.parquet(
                str(dataset_dir / "test.parquet")
            )
        else:
            test_raw = None

        load_s = time.perf_counter() - load_start

        run_id = new_run_id()

        # 2. Preparar los datos para Spark ALS

        prepare_start = time.perf_counter()

        required_columns = {
            "user_id",
            "item_id",
            "rating",
        }

        for name, df in [
            ("train", train_raw),
            ("validation", val_raw),
        ]:
            missing = required_columns - set(df.columns)

            if missing:
                raise ValueError(
                    f"Faltan columnas en {name}: {missing}"
                )

        if final:
            missing = required_columns - set(test_raw.columns)

            if missing:
                raise ValueError(
                    f"Faltan columnas en test: {missing}"
                )

        def prepare_spark_df(df):
            """
            Selecciona las columnas necesarias y convierte
            los identificadores a IntegerType y rating a DoubleType.
            """

            return (
                df.select(
                    F.col("user_id").cast("int").alias("user_id"),
                    F.col("item_id").cast("int").alias("item_id"),
                    F.col("rating").cast("double").alias("rating"),
                )
            )

        train_df = prepare_spark_df(train_raw)
        val_df = prepare_spark_df(val_raw)

        if final:
            test_df = prepare_spark_df(test_raw)
        else:
            test_df = None

        if final:
            fit_df = train_df.unionByName(val_df)
            evaluation_df = test_df
            evaluation_name = "test"
        else:
            fit_df = train_df
            evaluation_df = val_df
            evaluation_name = "validation"

        # Cache y materialización explícita.
        # Esto evita que Spark repita la lectura y transformación
        # de los datos durante las distintas operaciones.
        fit_df = fit_df.persist(StorageLevel.MEMORY_AND_DISK)
        evaluation_df = evaluation_df.persist(
            StorageLevel.MEMORY_AND_DISK
        )

        n_train = train_df.count()
        n_val = val_df.count()
        n_train_fit = fit_df.count()
        n_evaluation = evaluation_df.count()

        if n_train == 0:
            raise ValueError("El conjunto train está vacío.")

        if n_val == 0:
            raise ValueError("El conjunto validation está vacío.")

        if final and n_evaluation == 0:
            raise ValueError("El conjunto test está vacío.")

        # Spark ALS requiere IDs enteros, no nulos y no negativos.
        invalid_ids = fit_df.filter(
            F.col("user_id").isNull()
            | F.col("item_id").isNull()
            | (F.col("user_id") < 0)
            | (F.col("item_id") < 0)
            | F.col("rating").isNull()
        ).limit(1).count()

        if invalid_ids:
            raise ValueError(
                "Se han encontrado identificadores inválidos "
                "o valoraciones nulas en los datos de entrenamiento."
            )

        invalid_eval = evaluation_df.filter(
            F.col("user_id").isNull()
            | F.col("item_id").isNull()
            | (F.col("user_id") < 0)
            | (F.col("item_id") < 0)
            | F.col("rating").isNull()
        ).limit(1).count()

        if invalid_eval:
            raise ValueError(
                f"Se han encontrado datos inválidos en {evaluation_name}."
            )

        prepare_s = time.perf_counter() - prepare_start

        # 3. Crear el modelo ALS

        als = ALS(
            userCol="user_id",
            itemCol="item_id",
            ratingCol="rating",
            rank=rank,
            maxIter=max_iter,
            regParam=reg_param,
            seed=seed,
            implicitPrefs=False,
            coldStartStrategy="drop",
        )

        # -----------------------------------------------------
        # 4. Entrenar
        # -----------------------------------------------------

        fit_start = time.perf_counter()

        model = als.fit(fit_df)

        fit_s = time.perf_counter() - fit_start

        # -----------------------------------------------------
        # 5. Predecir sobre validation o test
        # -----------------------------------------------------

        predict_start = time.perf_counter()

        predictions = model.transform(evaluation_df)

        # toPandas fuerza la ejecución de la transformación.
        # Spark elimina previamente las predicciones NaN
        # mediante coldStartStrategy="drop".
        preds_df = (
            predictions
            .select(
                "user_id",
                "item_id",
                F.col("prediction").alias("score"),
            )
            .toPandas()
        )

        predict_s = time.perf_counter() - predict_start

        # -----------------------------------------------------
        # 6. Calcular métricas
        # -----------------------------------------------------

        evaluate_start = time.perf_counter()

        evaluation_pd = evaluation_df.toPandas()

        metrics = rating_metrics(
            preds=preds_df,
            test=evaluation_pd,
        )

        evaluate_s = time.perf_counter() - evaluate_start

        rmse = metrics["RMSE"]
        mae = metrics["MAE"]
        coverage = metrics["coverage"]

        # -----------------------------------------------------
        # 7. Preparar información de la ejecución
        # -----------------------------------------------------

        config_id = (
            f"k{rank}_"
            f"iter{max_iter}_"
            f"reg{reg_param}_"
            f"seed{seed}_"
            f"rep{rep}"
        )

        if final:
            output_dir = (
                RESULTS_DIR
                / dataset
                / "pyspark"
                / "final"
                / "best_config"
                / run_id
            )
            stage = "final"
        else:
            output_dir = (
                RESULTS_DIR
                / dataset
                / "pyspark"
                / "tuning"
                / config_id
                / run_id
            )
            stage = "tuning"

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # -----------------------------------------------------
        # 8. Guardar predicciones y métricas
        # -----------------------------------------------------

        save_start = time.perf_counter()

        preds_df.to_parquet(
            output_dir / "preds.parquet",
            index=False,
        )

        metrics_filename = (
            "test_metrics.json"
            if final
            else "validation_metrics.json"
        )

        with open(
            output_dir / metrics_filename,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(metrics, f, indent=4)

        run_info = {
            "run_id": run_id,
            "dataset": dataset,
            "implementacion": "pyspark",
            "modelo": "ALS",
            "etapa": stage,
            "config_id": config_id,
            "rank": rank,
            "max_iter": max_iter,
            "reg_param": reg_param,
            "seed": seed,
            "repeticion": rep,
            "n_train": n_train,
            "n_val": n_val,
            "n_train_fit": n_train_fit,
            "n_test": n_evaluation if final else None,
            "conjunto_evaluacion": evaluation_name,
            "best_validation_rmse": best_validation_rmse,
            "spark_master": "local[*]",
        }

        with open(
            output_dir / "run_info.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(run_info, f, indent=4)

        save_s = time.perf_counter() - save_start

        # -----------------------------------------------------
        # 9. Registrar tiempos y métricas en el CSV central
        # -----------------------------------------------------

        common = dict(
            run_id=run_id,
            dataset=dataset,
            implementacion="pyspark",
            modelo="ALS",
            calentamiento=0,
            repeticion=rep,
            n_train=n_train,
            n_val=n_val,
            factores=rank,
            iteraciones=max_iter,
            regularizacion=reg_param,
        )

        if final:
            common["n_test"] = n_evaluation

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
                segundos=round(load_s, 4),
            ),
            make_row(
                **common,
                fase="prepare",
                segundos=round(prepare_s, 4),
            ),
            make_row(
                **common,
                fase="fit",
                segundos=round(fit_s, 4),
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

        # -----------------------------------------------------
        # 10. Mostrar resumen
        # -----------------------------------------------------

        print("\nEjecución PySpark ALS finalizada")
        print(f"Etapa: {stage}")
        print(f"Dataset: {dataset}")
        print(f"Run ID: {run_id}")
        print(f"Configuración: {config_id}")

        print(f"Train: {n_train}")
        print(f"Validation: {n_val}")
        print(f"Datos utilizados para entrenar: {n_train_fit}")

        if final:
            print(f"Test: {n_evaluation}")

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

    finally:
        if spark is not None:
            spark.stop()


# =============================================================
# FUNCIÓN 1: TUNING
# =============================================================

def run_spark(
    dataset: str,
    rank: int = 50,
    max_iter: int = 10,
    reg_param: float = 0.1,
    rep: int = 0,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Ejecuta una configuración durante el tuning.

    Entrena con train y evalúa sobre validation.
    No utiliza test.
    """

    return _run_spark(
        dataset=dataset,
        rank=rank,
        max_iter=max_iter,
        reg_param=reg_param,
        rep=rep,
        final=False,
        seed=seed,
    )


# =============================================================
# FUNCIÓN 2: EVALUACIÓN FINAL
# =============================================================

def evaluate_final_spark(
    dataset: str,
    rank: int,
    max_iter: int,
    reg_param: float,
    best_validation_rmse: float | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Reentrena con train + validation y evalúa sobre test.
    """

    return _run_spark(
        dataset=dataset,
        rank=rank,
        max_iter=max_iter,
        reg_param=reg_param,
        rep=0,
        final=True,
        best_validation_rmse=best_validation_rmse,
        seed=seed,
    )


# =============================================================
# EJECUCIÓN INDIVIDUAL DE PRUEBA
# =============================================================

if __name__ == "__main__":

    result = run_spark(
        dataset="ml-100k",
        rank=50,
        max_iter=10,
        reg_param=0.1,
        rep=0,
    )

    print(result)

        
    

import argparse
from itertools import product

from src.tfm_als.config import ALL_DATASETS, ALL_LIBRARIES, ALL_STAGES
from src.tfm_als.utils.bench_utils import (
    append_rows,
    new_run_id,
    save_environment,
)

from src.tfm_als.benchmarks.benchmark_prep import benchmark

def parse_args():
    parser = argparse.ArgumentParser(description="Ejecutor de experimentos del TFM.")
    parser.add_argument("--stage", nargs="+", choices=ALL_STAGES, default=ALL_STAGES, help="Etapa que se desea ejecutar.")
    parser.add_argument("--datasets", nargs="+", choices=ALL_DATASETS, default=ALL_DATASETS, help="Datasets que se utilizarán.")
    parser.add_argument("--library", choices=ALL_LIBRARIES, default="lenskit", help="Implementación ALS." )
    parser.add_argument("--reps", type=int, default=1, help="Número de repeticiones de cada configuración." )
    parser.add_argument("--warmup", type=int, default=1, help="Calentamientos del benchmark de preparación.")
    parser.add_argument("--factors", nargs="+", type=int, default=[50])
    parser.add_argument("--iterations", nargs="+", type=int, default=[10])
    parser.add_argument("--regularization", nargs="+", type=float, default=[0.1])
    parser.add_argument("--damping", type=float, default=5.0)
    args = parser.parse_args()

    if any(value <= 0 for value in args.factors):
        parser.error("--factors debe contener enteros positivos.")

    if any(value <= 0 for value in args.iterations):
        parser.error("--iterations debe contener enteros positivos.")

    if any(value <= 0 for value in args.regularization):
        parser.error("--regularization debe contener valores positivos.")

    if args.damping < 0:
        parser.error("--damping no puede ser negativo.")

    return args


def run_preparation(args):
    print("\n=== BENCHMARK DE PREPARACIÓN ===")

    run_id = new_run_id()

    for dataset in args.datasets:
        rows = benchmark(
            dataset=dataset,
            reps=args.reps,
            warmup=args.warmup,
            run_id=run_id
        )

        append_rows(rows)

    print("Benchmark de preparación finalizado.")


def run_als(args):
    print("\n=== BENCHMARK ALS ===")

    libraries = [args.library]
    
    # Materializar las configuraciones para poder reutilizarlas
    configurations = list(product(
            args.factors,
            args.iterations,
            args.regularization
    ))
    
    for dataset in args.datasets:
        for factors, iterations, regularization in configurations:

            for rep in range(args.reps):
                print(
                    f"\nDataset={dataset}, "
                    f"library={args.library}, "
                    f"factors={factors}, "
                    f"iterations={iterations}, "
                    f"regularization={regularization}, "
                    f"rep={rep}"
                )

                if args.library == "lenskit":

                    from src.tfm_als.models.als_lenskit import run_lenskit

                    run_lenskit(
                        dataset=dataset,
                        embedding_size=factors,
                        epochs=iterations,
                        regularization=regularization,
                        damping=args.damping,
                        rep=rep
                    )

                elif args.library == "pyspark":

                    from src.tfm_als.models.als_spark import run_spark

                    run_spark(
                        dataset=dataset,
                        rank=factors,
                        max_iter=iterations,
                        reg_param=regularization,
                        rep=rep
                    )            
        
    print("\nBenchmark ALS finalizado.")


def main():
    args = parse_args()

    save_environment()

    if "prep" in args.stage:
        run_preparation(args)

    if "als" in args.stage:
        run_als(args)

if __name__ == "__main__":
    main()

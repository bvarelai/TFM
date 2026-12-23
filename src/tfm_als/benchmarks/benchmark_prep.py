"""
Mide la fase de preparacion de datos repitiendo prepare_data.py.

Uso:
    python benchmark_prep.py ml-100k --reps 5 --warmup 1
    python benchmark_prep.py                      # los tres datasets

Cada repeticion se lanza en un proceso nuevo, de modo que:
  - no se arrastra memoria ni modulos cargados de la repeticion anterior
  - la memoria pico y la CPU se miden desde fuera con psutil
Los resultados se anaden a results/results.csv.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path
from src.tfm_als.config import ALL_DATASETS, BASE_DIR, PHASES

from src.tfm_als.utils.bench_utils import (
    append_rows,
    make_row,
    new_run_id,
    print_summary,
    run_monitored,
    save_environment,
)


def benchmark(dataset: str, reps: int, warmup: int, run_id: str) -> list[dict]:
    rows = []

    if reps < 0 :
        raise ValueError(f"reps debe ser >= 0, no {reps}")
    if warmup < 0:
        raise ValueError(f"warmup debe ser >= 0, no {warmup}")
    
    with tempfile.TemporaryDirectory() as tmp:
        timings_file = Path(tmp) / "timings.json"

        for i in range(warmup + reps):
            es_calentamiento = i < warmup
            repeticion = i if es_calentamiento else i - warmup
            etiqueta = "calentamiento" if es_calentamiento else f"rep {repeticion + 1}/{reps}"
            print(f"\n>>> {dataset}: {etiqueta}")

            result = run_monitored(
                [
                    sys.executable,
                    "-m",
                    "src.tfm_als.data.prepare_data",
                    dataset,
                    "--timings-out",
                    str(timings_file),
                ],
                cwd=BASE_DIR,
            )
            if result["returncode"] != 0:
                raise RuntimeError(
                    f"prepare_data.py fallo con codigo {result['returncode']}; "
                    "se detiene el benchmark."
                )

            if not timings_file.exists():
                raise RuntimeError(
                    f"prepare_data.py no genero el archivo {timings_file}; "
                    "se detiene el benchmark."
                )
        
            timings = json.loads(timings_file.read_text(encoding="utf-8"))

            required_timings = {
                f"{phase}_s"
                for phase in PHASES
            }

            missing = required_timings - timings.keys()

            if missing:
                raise RuntimeError(
                    f"Faltan tiempos de preparación: {sorted(missing)}"
                )
            
            common = dict(
                run_id=run_id,
                dataset=dataset,
                implementacion="prepare",
                modelo="none",
                calentamiento=int(es_calentamiento),
                repeticion=repeticion,
            )
            for phase in PHASES:
                rows.append(
                    make_row(**common, fase=phase, segundos=round(timings[f"{phase}_s"], 4))
                )
            rows.append(
                make_row(
                    **common,
                    fase="total_proceso",
                    segundos=round(result["segundos"], 4),
                    mem_pico_mb=round(result["mem_pico_mb"], 1),
                    cpu_pct=round(result["cpu_pct"], 1),
                )
            )

    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark de la preparacion de datos.")
    parser.add_argument( "--datasets", nargs="+", choices=ALL_DATASETS, default=ALL_DATASETS, help="datasets que se incluirán en el benchmark")   
    parser.add_argument("--reps", type=int, default=5, help="repeticiones medidas")
    parser.add_argument("--warmup", type=int, default=1, help="ejecuciones de calentamiento")
    args = parser.parse_args()
    
    save_environment()
    run_id = new_run_id()

    all_rows = []
    for ds in args.datasets:
        rows = benchmark(ds, args.reps, args.warmup, run_id)
        append_rows(rows)       # se guarda dataset a dataset por si algo falla despues
        all_rows.extend(rows)

    print_summary(all_rows)
    print(f"\nResultados anadidos a result/results.csv (run_id={run_id})")

    # El calentamiento es una ejecucion previa del proceso completo, no un calentamiento interno del mismo proceso.
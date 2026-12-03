"""
Utilidades comunes para medir tiempos y recursos.
Las usan benchmark_prep.py y, mas adelante, las implementaciones de ALS,
para que todas las filas de results/runs.csv tengan el mismo formato.
"""
import csv
import json
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path

import psutil

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RUNS_CSV = RESULTS_DIR / "runs.csv"
ENV_JSON = RESULTS_DIR / "environment.json"

FIELDS = [
    "run_id",
    "fecha",
    "equipo",
    "dataset",
    "implementacion",
    "nucleos",
    "nucleos_disponibles",
    "calentamiento",   # 1 = ejecucion de calentamiento (se guarda, pero se marca)
    "repeticion",
    "fase",
    "segundos",
    "mem_pico_mb",     # solo en la fila fase="total_proceso"
    "cpu_pct",         # solo en la fila fase="total_proceso"
]

PACKAGES = ["pandas", "numpy", "scipy", "pyarrow", "pyspark", "lenskit", "xgboost", "psutil"]


# --------------------------------------------------------------------------
# Identificacion y entorno
# --------------------------------------------------------------------------
def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def hostname() -> str:
    return platform.node()


def save_environment() -> dict:
    """Guarda versiones y hardware en results/environment.json (una entrada por equipo)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None

    info = {
        "python": platform.python_version(),
        "sistema": platform.platform(),
        "procesador": platform.processor(),
        "nucleos_fisicos": psutil.cpu_count(logical=False),
        "nucleos_logicos": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "paquetes": versions,
    }

    data = {}
    if ENV_JSON.exists():
        data = json.loads(ENV_JSON.read_text(encoding="utf-8"))
    data[hostname()] = info
    ENV_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return info


# --------------------------------------------------------------------------
# CSV
# --------------------------------------------------------------------------
def make_row(**kwargs) -> dict:
    row = {field: "" for field in FIELDS}
    row["fecha"] = datetime.now().isoformat(timespec="seconds")
    row["equipo"] = hostname()
    row["nucleos_disponibles"] = psutil.cpu_count(logical=True)
    row.update(kwargs)
    return row


def append_rows(rows: list[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not RUNS_CSV.exists()
    with open(RUNS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------
# Medicion de un proceso externo (tiempo, memoria pico, CPU)
# --------------------------------------------------------------------------
def _peak_mem_bytes(p: psutil.Process) -> int:
    mi = p.memory_info()
    peak = getattr(mi, "peak_wset", None)      # Windows: pico real del proceso
    if peak:
        return peak
    if sys.platform.startswith("linux"):       # Linux: VmHWM (pico de RSS)
        try:
            with open(f"/proc/{p.pid}/status", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
    return mi.rss


def run_monitored(cmd: list[str], cwd=None, interval: float = 0.05) -> dict:
    """
    Ejecuta cmd como subproceso y mide desde fuera:
      - segundos de reloj (incluye arranque del interprete e imports)
      - memoria pico (proceso + hijos; si hay hijos, es una cota superior)
      - CPU media = tiempo de CPU / tiempo de reloj * 100 (puede superar 100)
    """
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=cwd)
    ps = psutil.Process(proc.pid)

    mem_peak = 0
    cpu_seconds = 0.0

    while True:
        try:
            procs = [ps] + ps.children(recursive=True)
            mem = 0
            cpu = 0.0
            for p in procs:
                try:
                    mem += _peak_mem_bytes(p)
                    times = p.cpu_times()
                    cpu += times.user + times.system
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            mem_peak = max(mem_peak, mem)
            cpu_seconds = max(cpu_seconds, cpu)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        if proc.poll() is not None:
            break
        time.sleep(interval)

    wall = time.perf_counter() - t0
    return {
        "returncode": proc.returncode,
        "segundos": wall,
        "mem_pico_mb": mem_peak / 1e6,
        "cpu_pct": cpu_seconds / wall * 100 if wall > 0 else 0.0,
    }


# --------------------------------------------------------------------------
# Medicion dentro del proceso (para las fases de ALS)
# --------------------------------------------------------------------------
def medir(fn, n: int = 5, warmup: int = 1) -> dict:
    """Ejecuta fn() warmup+n veces y devuelve los tiempos de las n medidas."""
    for _ in range(warmup):
        fn()
    tiempos = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        tiempos.append(time.perf_counter() - t0)
    return {
        "tiempos": tiempos,
        "media": statistics.mean(tiempos),
        "desviacion": statistics.stdev(tiempos) if len(tiempos) > 1 else 0.0,
    }


# --------------------------------------------------------------------------
# Resumen por pantalla
# --------------------------------------------------------------------------
def print_summary(rows: list[dict]) -> None:
    groups: dict[tuple, list[float]] = {}
    for r in rows:
        if r["calentamiento"] == 1:
            continue
        key = (r["dataset"], r["fase"])
        groups.setdefault(key, []).append(float(r["segundos"]))

    print("\nResumen (sin calentamiento): media +- desviacion (s)")
    for (dataset, fase), vals in groups.items():
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        print(f"  {dataset:8s} {fase:15s} {statistics.mean(vals):8.2f} +- {sd:.2f}  (n={len(vals)})")
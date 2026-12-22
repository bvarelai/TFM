"""
Genera las figuras de la parte de preparacion de datos.

Entradas:
  data/processed/<dataset>/stats.json y *.parquet   (prepare_data.py)
  result/results.csv                                  (benchmark_prep.py)

Salidas (PDF vectorial para LaTeX + PNG de previsualizacion):
  result/figures/fig1_valoraciones.*        distribucion de valoraciones
  result/figures/fig2_cola_larga.*          interacciones por usuario e item
  result/figures/fig3_esquema_split.*       esquema del split temporal (no usa datos)
  result/figures/fig4_tiempo_fases.*        tiempo por fase de la preparacion
  result/figures/fig5_escalabilidad_prep.*  tiempo y memoria frente al volumen

Notas:
  - Los tiempos usan solo las repeticiones medidas (calentamiento == 0).
  - "Tiempo del pipeline" = suma de las cuatro fases; la memoria pico sale de la
    fila total_proceso, que incluye el interprete y los imports.
  - La figura 2 se calcula con train+val+test, es decir, el dataset menos las
    interacciones descartadas por items no vistos en train.

Uso:
    python plot_prep.py
    python plot_prep.py --equipo MI-PORTATIL
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator

from src.tfm_als.config import BASE_DIR, PROCESSED_DIR, RUNS_CSV, FIG_PREP_DIR, ALL_DATASETS, DS_COLORS, LABELS, PHASES, PHASE_LABELS, PHASE_COLORS, TEST_RATIO, VAL_RATIO, RELEVANT_THRESHOLD

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
    }
)

# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------
def save_fig(fig, name: str) -> None:
    FIG_PREP_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PREP_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG_PREP_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {name}")


def load_stats() -> dict:
    stats = {}
    for ds in ALL_DATASETS:
        path = PROCESSED_DIR / ds / "stats.json"
        if path.exists():
            stats[ds] = json.loads(path.read_text(encoding="utf-8"))
        else:
            print(f"[aviso] falta {path}; se omite {ds}")
    return stats


def load_interactions(ds: str) -> pd.DataFrame | None:
    parts = []
    for name in ("train", "val", "test"):
        path = PROCESSED_DIR / ds / f"{name}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path, columns=["user_id", "item_id"]))
    return pd.concat(parts, ignore_index=True) if parts else None


def load_runs(equipo: str | None) -> pd.DataFrame | None:
    if not RUNS_CSV.exists():
        print(f"[aviso] falta {RUNS_CSV}; se omiten las figuras 4 y 5")
        return None

    df = pd.read_csv(RUNS_CSV)
    df = df[df["implementacion"] == "prepare"]
    if df.empty:
        print("[aviso] runs.csv no tiene filas de preparación")
        return None

    equipos = df["equipo"].value_counts()
    if equipo is None:
        equipo = equipos.index[0]
        if len(equipos) > 1:
            print(f"[aviso] hay varios equipos en runs.csv; se usa '{equipo}'. "
                  "Usa --equipo para elegir otro.")
    df = df[(df["equipo"] == equipo) & (df["calentamiento"] == 0)]
    print(f"[runs] equipo='{equipo}', filas medidas={len(df)}")
    return df


def ccdf(counts: np.ndarray):
    """Fraccion de elementos con al menos x interacciones."""
    vals, freq = np.unique(counts, return_counts=True)
    surv = freq[::-1].cumsum()[::-1] / freq.sum()
    return vals, surv


# --------------------------------------------------------------------------
# Figura 1: distribucion de valoraciones
# --------------------------------------------------------------------------
def fig_rating_distribution(stats: dict) -> None:
    ratings = sorted({float(k) for s in stats.values() for k in s["processed"]["rating_distribution"]})
    x = np.arange(len(ratings))
    width = 0.8 / len(stats)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, (ds, s) in enumerate(stats.items()):
        dist = {float(k): v for k, v in s["processed"]["rating_distribution"].items()}
        total = sum(dist.values())
        y = [dist.get(r, 0) / total * 100 for r in ratings]
        offset = (i - (len(stats) - 1) / 2) * width
        ax.bar(x + offset, y, width, label=LABELS[ds], color=DS_COLORS[ds])

    idx = next((i for i, r in enumerate(ratings) if r >= RELEVANT_THRESHOLD), None)
    if idx is not None:
        ax.axvline(idx - 0.5, ls="--", color="gray")
        ax.text(
            idx - 0.45,
            ax.get_ylim()[1] * 0.97,
            f"relevante (≥ {RELEVANT_THRESHOLD:g})",
            va="top",
            color="gray",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{r:g}" for r in ratings])
    ax.set_xlabel("Valoración")
    ax.set_ylabel("Porcentaje de interacciones (%)")
    ax.legend()
    save_fig(fig, "fig1_valoraciones")


# --------------------------------------------------------------------------
# Figura 2: cola larga por usuario e item
# --------------------------------------------------------------------------
# Figura 2. Distribución de interacciones por usuario y película en las particiones evaluables (train, validation y test), después del filtrado de películas no presentes en entrenamiento.

def fig_long_tail(stats: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    drawn = False

    for ds in stats:
        df = load_interactions(ds)
        if df is None:
            print(f"[aviso] sin Parquet para {ds}; se omite en la figura 2")
            continue
        drawn = True
        per_user = df.groupby("user_id").size().to_numpy()
        per_item = df.groupby("item_id").size().to_numpy()
        for ax, counts in zip(axes, (per_user, per_item)):
            vals, surv = ccdf(counts)
            ax.plot(vals, surv, drawstyle="steps-post", label=LABELS[ds], color=DS_COLORS[ds])

    if not drawn:
        plt.close(fig)
        return

    for ax, title, xlabel in zip(
        axes,
        ("Usuarios", "Películas"),
        ("Nº de valoraciones por usuario", "Nº de valoraciones por película"),
    ):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Fracción con al menos x valoraciones")
    axes[0].legend()
    save_fig(fig, "fig2_cola_larga")


# --------------------------------------------------------------------------
# Figura 3: esquema del split temporal (ilustrativo, no usa datos)
# --------------------------------------------------------------------------
# Representación esquemática del particionado temporal de las interacciones de cada usuario. Las valoraciones más antiguas se asignan al conjunto de entrenamiento, mientras que las más recientes se reservan para validación y test.
def fig_split_schema() -> None:
    sizes = [5, 10, 20, 40]
    colors = {"train": "#4C72B0", "val": "#DD8452", "test": "#C44E52"}

    fig, ax = plt.subplots(figsize=(8, 2.9))
    for row, n in enumerate(sizes):
        n_test = max(1, int(np.floor(n * TEST_RATIO)))
        n_val = max(1, int(np.floor(n * VAL_RATIO))) if VAL_RATIO > 0 else 0
        for k in range(n):
            if k >= n - n_test:
                part = "test"
            elif k >= n - n_test - n_val:
                part = "val"
            else:
                part = "train"
            ax.add_patch(
                Rectangle((k / n, -row), 1 / n, 0.7, facecolor=colors[part],
                          edgecolor="white", linewidth=0.8)
            )

    ax.set_xlim(0, 1)
    ax.set_ylim(-len(sizes) + 0.4, 1.0)
    ax.set_yticks([-i + 0.35 for i in range(len(sizes))])
    ax.set_yticklabels([f"Usuario con {n} valoraciones" for n in sizes])
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("Valoraciones del usuario, de la más antigua a la más reciente  →")

    handles = [Rectangle((0, 0), 1, 1, color=colors[p]) for p in ("train", "val", "test")]
    ax.legend(handles, ["Entrenamiento (ALS)", "Validación (ranker)", "Test"],
              ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    save_fig(fig, "fig3_esquema_split")


# --------------------------------------------------------------------------
# Figura 4: tiempo por fase
# --------------------------------------------------------------------------
# Comprobar que la ejecucion registre todas las fases (load, clean_filter, split, save).
def fig_phase_times(runs: pd.DataFrame) -> None:
    phase_rows = runs[runs["fase"].isin(PHASES)]
    datasets = [d for d in ALL_DATASETS if d in set(phase_rows["dataset"])]
    if not datasets:
        return

    agg = phase_rows.groupby(["dataset", "fase"])["segundos"].agg(["mean", "std"]).fillna(0)

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [3, 2]}, constrained_layout=True
    )

    # (a) tiempo absoluto por fase, escala logaritmica
    x = np.arange(len(PHASES))
    width = 0.8 / len(datasets)
    for i, ds in enumerate(datasets):
        means = [agg.loc[(ds, p), "mean"] if (ds, p) in agg.index else np.nan for p in PHASES]
        stds = [agg.loc[(ds, p), "std"] if (ds, p) in agg.index else 0 for p in PHASES]
        offset = (i - (len(datasets) - 1) / 2) * width
        ax_a.bar(x + offset, means, width, yerr=stds, capsize=3,
                 label=LABELS[ds], color=DS_COLORS[ds])
    ax_a.set_yscale("log")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([PHASE_LABELS[p] for p in PHASES])
    ax_a.set_ylabel("Tiempo (s), media ± desv. típica")
    ax_a.set_title("(a) Tiempo absoluto por fase")
    ax_a.legend()

    # (b) reparto relativo del tiempo del pipeline
    left = np.zeros(len(datasets))
    for p in PHASES:
        vals = np.array([agg.loc[(ds, p), "mean"] if (ds, p) in agg.index else 0 for ds in datasets])
        totals = np.array([sum(agg.loc[(ds, q), "mean"] for q in PHASES if (ds, q) in agg.index)
                           for ds in datasets])
        frac = vals / totals * 100
        ax_b.barh([LABELS[d] for d in datasets], frac, left=left,
                  color=PHASE_COLORS[p], label=PHASE_LABELS[p])
        left += frac
    ax_b.set_xlim(0, 100)
    ax_b.invert_yaxis()   # el dataset mas pequeno arriba
    ax_b.set_xlabel("Porcentaje del tiempo del pipeline (%)")
    ax_b.set_title("(b) Reparto relativo")
    ax_b.grid(False)
    ax_b.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save_fig(fig, "fig4_tiempo_fases")


# --------------------------------------------------------------------------
# Figura 5: tiempo y memoria frente al volumen
# --------------------------------------------------------------------------
def fig_scaling(runs: pd.DataFrame, stats: dict) -> None:
    phase_rows = runs[runs["fase"].isin(PHASES)]
    totals = (
        phase_rows.groupby(["dataset", "run_id", "repeticion"])["segundos"].sum().reset_index()
    )
    # Memoria pico del proceso de preparación (incluye interprete e imports)
    mem_rows = runs[runs["fase"] == "total_proceso"]

    datasets = [d for d in ALL_DATASETS if d in stats and d in set(totals["dataset"])]
    if len(datasets) < 2:
        print("[aviso] se necesitan al menos 2 datasets con mediciones para la figura 5")
        return

    n_inter = np.array([stats[d]["processed"]["num_interactions"] for d in datasets], dtype=float)
    t_mean = np.array([totals[totals["dataset"] == d]["segundos"].mean() for d in datasets])
    t_std = np.array([totals[totals["dataset"] == d]["segundos"].std() for d in datasets])
    m_mean = np.array([mem_rows[mem_rows["dataset"] == d]["mem_pico_mb"].mean() for d in datasets])
    m_std = np.array([mem_rows[mem_rows["dataset"] == d]["mem_pico_mb"].std() for d in datasets])
    t_std, m_std = np.nan_to_num(t_std), np.nan_to_num(m_std)

    fig, (ax_t, ax_m) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, mean, std, ylabel, title, with_ref in (
        (ax_t, t_mean, t_std, "Tiempo del pipeline (s)", "(a) Tiempo", True),
        (ax_m, m_mean, m_std, "Memoria pico del proceso (MB)", "(b) Memoria", False),
    ):
        ax.errorbar(n_inter, mean, yerr=std, fmt="o-", capsize=4, color="#264653",
                    label="Medido")
        if with_ref:
            # Referencia lineal solo para el tiempo; la memoria tiene un consumo
            # base fijo (interprete, imports) y una recta de referencia confundiria.
            ax.plot(n_inter, mean[0] * n_inter / n_inter[0], "--", color="gray",
                    label="Crecimiento lineal (referencia)")
        for x, y, d in zip(n_inter, mean, datasets):
            ax.annotate(LABELS[d].replace("MovieLens ", ""), (x, y),
                        textcoords="offset points", xytext=(6, -12))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(n_inter)
        ax.set_xticklabels([f"{n:,.0f}".replace(",", ".") for n in n_inter])
        ax.xaxis.set_minor_locator(NullLocator())   # solo el eje X; el Y conserva sus marcas
        ax.set_xlabel("Nº de interacciones")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    ax_t.legend()
    save_fig(fig, "fig5_escalabilidad_prep")

    print("\nCrecimiento respecto al dataset más pequeño:")
    print(f"{'dataset':10s} {'interacc. x':>12s} {'tiempo x':>10s} {'memoria x':>10s}")
    for i, d in enumerate(datasets):
        print(f"{d:10s} {n_inter[i] / n_inter[0]:12.1f} {t_mean[i] / t_mean[0]:10.1f} "
              f"{m_mean[i] / m_mean[0]:10.1f}")


# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Figuras de la preparación de datos.")
    parser.add_argument("--equipo", default=None, help="equipo del que leer results.csv")
    args = parser.parse_args()

    stats = load_stats()
    if stats:
        fig_rating_distribution(stats)
        fig_long_tail(stats)
    fig_split_schema()

    runs = load_runs(args.equipo)
    if runs is not None:
        fig_phase_times(runs)
        if stats:
            fig_scaling(runs, stats)


if __name__ == "__main__":
    main()
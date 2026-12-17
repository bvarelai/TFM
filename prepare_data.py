import json
import argparse
import time
from pathlib import Path

from data import (
    clean_data,
    filter_min_interactions,
    get_dataset_stats,
    load_and_normalize_data,
)
from split import drop_items_not_in_train, get_split_stats, split_data_temporal, validate_split

from config import BASE_DIR, PROCESSED_DIR, ALL_DATASETS, MIN_USER_INTERACTIONS, MIN_ITEM_INTERACTIONS, TEST_RATIO, VAL_RATIO

def prepare(dataset: str):
    print(f"\n=== {dataset} ===")
    timings = {}
     
    t0 = time.perf_counter()
    df = load_and_normalize_data(dataset)
    print("load:", type(df))

    timings["load_s"] = time.perf_counter() - t0

    stats_raw = get_dataset_stats(df)
   
    t0 = time.perf_counter()
    df = clean_data(df)
    print("load:", type(df))

    df = filter_min_interactions(df, MIN_USER_INTERACTIONS, MIN_ITEM_INTERACTIONS)
    print("load:", type(df))

    timings["clean_filter_s"] = time.perf_counter() - t0

    stats_processed = get_dataset_stats(df)

    t0 = time.perf_counter()
    train, val, test = split_data_temporal(df, TEST_RATIO, VAL_RATIO)
    #val, test = drop_items_not_in_train(train, val, test)
    (val, test), cold_item_stats = drop_items_not_in_train(train, val, test, return_stats=True)
    cold_item_stats["test"] = cold_item_stats.pop("partition_1")
    validate_split(train, val, test)
    split_stats = get_split_stats(train, val, test)
    timings["split_s"] = time.perf_counter() - t0

    out_dir = PROCESSED_DIR / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    train.to_parquet(out_dir / "train.parquet", index=False)
    val.to_parquet(out_dir / "val.parquet", index=False)
    test.to_parquet(out_dir / "test.parquet", index=False)
    timings["save_s"] = time.perf_counter() - t0

   
    stats = {
        "dataset": dataset,
        "raw": stats_raw,
        "processed": stats_processed,
        "split": split_stats,
        "cold_items": cold_item_stats,
        "split_sizes": {
            "train": len(train),
            "val": len(val),
            "test": len(test)
        },
        "params": {
            "min_user": MIN_USER_INTERACTIONS,
            "min_item": MIN_ITEM_INTERACTIONS,
            "test_ratio": TEST_RATIO,
            "val_ratio": VAL_RATIO
        },
        "prep_timings": timings
    }

    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"train={len(train)} val={len(val)} test={len(test)}")
    print(f"tiempos: { {k: round(v, 2) for k, v in timings.items()} }") 
    return timings

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepara los datasets de MovieLens.")
    parser.add_argument("datasets", nargs="*", default=ALL_DATASETS)
    parser.add_argument(
        "--timings-out",
        type=Path,
        default=None,
        help="Fichero JSON donde escribir los tiempos (solo con un dataset).",
    )
    args = parser.parse_args()

    if args.timings_out is not None and len(args.datasets) != 1:
        parser.error("--timings-out requiere exactamente un dataset.")

    for ds in args.datasets:
        timings = prepare(ds)
        if args.timings_out is not None:
            args.timings_out.write_text(json.dumps(timings), encoding="utf-8")

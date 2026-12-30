"""Fast Deep Learning Model Test Script on the 12 Small Sample Datasets.

Runs LightweightBearingRULNet (bearing_rul_model.pt) across all 12 demo CSVs
in `sample_data/` (Conditions 1, 2, and 3) without downloading the 3.7 GB raw
FEMTO dataset.
"""

import os
from typing import List, Tuple

from app import parse_vibration_csv, predict_from_vibration

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(PROJECT_ROOT, "sample_data")

TEST_CASES: List[Tuple[str, str, str]] = [
    ("Bearing1_4_acc_00001.csv", "Cond 1 (1800 RPM, 4000 N)", "Start"),
    ("Bearing1_4_acc_00700.csv", "Cond 1 (1800 RPM, 4000 N)", "Mid"),
    ("Bearing1_4_acc_01400.csv", "Cond 1 (1800 RPM, 4000 N)", "Near Failure"),
    ("Bearing1_5_acc_00001.csv", "Cond 1 (1800 RPM, 4000 N)", "Start"),
    ("Bearing1_5_acc_02000.csv", "Cond 1 (1800 RPM, 4000 N)", "Late"),
    ("Bearing2_3_acc_00001.csv", "Cond 2 (1650 RPM, 4200 N)", "Start"),
    ("Bearing2_3_acc_01000.csv", "Cond 2 (1650 RPM, 4200 N)", "Mid"),
    ("Bearing2_3_acc_01900.csv", "Cond 2 (1650 RPM, 4200 N)", "Near Failure"),
    ("Bearing2_5_acc_00001.csv", "Cond 2 (1650 RPM, 4200 N)", "Start"),
    ("Bearing2_5_acc_02000.csv", "Cond 2 (1650 RPM, 4200 N)", "Late"),
    ("Bearing3_3_acc_00001.csv", "Cond 3 (1500 RPM, 5000 N)", "Start"),
    ("Bearing3_3_acc_00350.csv", "Cond 3 (1500 RPM, 5000 N)", "Late"),
]


def main() -> None:
    print("=" * 98)
    print("Deep Learning Model Evaluation on Small Sample Datasets (LightweightBearingRULNet)")
    print("=" * 98)
    print(
        f"{'Sample File':<28} | {'Condition':<25} | {'Stage':<12} | {'Pred RUL':>8} | {'H_RMS':>7} | {'Status'}"
    )
    print("-" * 98)

    latencies = []
    weights_loaded = False
    for fname, cond, stage in TEST_CASES:
        fpath = os.path.join(SAMPLE_DIR, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            vib = parse_vibration_csv(f.read())
        res = predict_from_vibration(vib)
        weights_loaded = res["weights_loaded"]
        latencies.append(res["latency_ms"])
        h_rms = res["health_indicators"][0]["horizontal"]
        print(
            f"{fname:<28} | {cond:<25} | {stage:<12} | {res['rul_percent']:>6.2f} % | {h_rms:>7.4f} | {res['status']}"
        )

    avg_ms = sum(latencies) / len(latencies)
    print("-" * 98)
    print(
        f"Tested {len(TEST_CASES)} samples | Trained weights loaded: {weights_loaded} | Avg inference latency: {avg_ms:.3f} ms"
    )


if __name__ == "__main__":
    main()

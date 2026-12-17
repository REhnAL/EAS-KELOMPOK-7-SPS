
"""
EAS SPS 2026/2027
Part 1 - Final Output Validation
"""

import json
import numpy as np
import pandas as pd

from eas_data import ROOT


FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
CACHE = ROOT / "data" / "cache"

checks = []


def check(name, condition):

    passed = bool(condition)

    checks.append(passed)

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")


def main():

    print("=" * 60)
    print("PART 1 - FINAL VALIDATION")
    print("=" * 60)

    # ======================================
    # 1. VALIDATE FIGURES
    # ======================================

    figures = [

        "part1_timestamp_jitter.png",
        "part1_warmup.png",

        "part1_welch_psd.png",
        "part1_cumulative_power.png",
        "part1_interference.png",
        "part1_welch_verification.png",

        "part1_fir_response.png",
        "part1_fir_impulse.png",
        "part1_decimation_comparison.png",
        "part1_aliasing_demo.png",

        "part1_sg_comparison.png",
        "part1_sg_noise.png",
        "part1_sg_synthetic.png",

        "part1_step_response.png",
        "part1_tau_comparison.png",
        "part1_cross_correlation.png",

        "part1_308_raw.png",
        "part1_308_dft.png",
        "part1_308_butterworth.png",
        "part1_308_decomposition.png",
        "part1_308_feature_comparison.png"
    ]

    print("\n[Figures]")

    for filename in figures:

        path = FIGURES / filename

        check(
            filename,
            path.is_file()
            and path.stat().st_size > 0
        )

    # ======================================
    # 2. VALIDATE RESULT FILES
    # ======================================

    print("\n[Result Files]")

    results = [

        "part1_metrics.json",
        "part1_step_events.csv",
        "part1_step_fits.csv",
        "part1_step_summary.csv",
        "part1_308_features.csv"
    ]

    for filename in results:

        path = RESULTS / filename

        check(
            filename,
            path.is_file()
            and path.stat().st_size > 0
        )

    # ======================================
    # 3. VALIDATE JSON SECTIONS
    # ======================================

    print("\n[JSON Metrics]")

    with open(
        RESULTS / "part1_metrics.json"
    ) as f:

        metrics = json.load(f)

    for i in range(1, 7):

        key = f"part1_{i}"

        check(
            f"Metrics section {key}",
            key in metrics
        )

    # ======================================
    # 4. VALIDATE CACHE FILES
    # ======================================

    print("\n[Cache Files]")

    for name in [

        "uci322_CO_clean_100hz.npz",
        "uci322_co_1hz.npz",
        "uci322_co_derivatives.npz"
    ]:

        check(
            name,
            (CACHE / name).is_file()
        )

    # ======================================
    # 5. VALIDATE 1 HZ DATA
    # ======================================

    print("\n[1 Hz Dataset]")

    with np.load(
        CACHE / "uci322_co_1hz.npz"
    ) as data:

        df = pd.DataFrame(
            data["values"],
            columns=data["columns"].tolist()
        )

        fs = int(data["fs"])

    time = df["time"].to_numpy()

    channels = [

        c for c in df.columns
        if c.startswith("S")
    ]

    G = df[channels].to_numpy()

    check("Sampling rate = 1 Hz", fs == 1)

    check(
        "Uniform timestamps",
        np.allclose(
            np.diff(time),
            1.0,
            atol=1e-8,
            rtol=0
        )
    )

    check("40888 samples", len(df) == 40888)

    check("15 sensors", len(channels) == 15)

    check("Faulty S2 excluded", "S2" not in channels)

    check(
        "Warm-up excluded",
        time[0] >= 1200
    )

    check(
        "All values finite",
        np.isfinite(
            df.to_numpy()
        ).all()
    )

    check(
        "All conductance positive",
        np.all(G > 0)
    )

    # ======================================
    # 6. VALIDATE DERIVATIVE CACHE
    # ======================================

    print("\n[Derivative Cache]")

    with np.load(
        CACHE / "uci322_co_derivatives.npz"
    ) as data:

        check(
            "Derivative timestamps match",
            np.array_equal(
                data["time"], time
            )
        )

        check(
            "Sensor order matches",
            data["channels"].tolist()
            == channels
        )

        check(
            "Log conductance matches",
            np.allclose(
                data["log_conductance"],
                np.log(G)
            )
        )

        for key in [

            "derivative_fd",
            "derivative_sg11",
            "derivative_sg21"
        ]:

            array = data[key]

            check(
                f"{key} shape",
                array.shape == G.shape
            )

            check(
                f"{key} finite",
                np.isfinite(array).all()
            )

    # ======================================
    # 7. VALIDATE CSV OUTPUTS
    # ======================================

    print("\n[CSV Tables]")

    events = pd.read_csv(
        RESULTS / "part1_step_events.csv"
    )

    fits = pd.read_csv(
        RESULTS / "part1_step_fits.csv"
    )

    summary = pd.read_csv(
        RESULTS / "part1_step_summary.csv"
    )

    features = pd.read_csv(
        RESULTS / "part1_308_features.csv"
    )

    check(
        "362 detected transitions",
        len(events) == 362
    )

    check(
        "4530 fitted responses",
        len(fits) == 4530
    )

    check(
        "15 sensor summaries",
        len(summary) == 15
    )

    check(
        "208 UCI 308 feature records",
        len(features) == 16 * 13
    )

    # ======================================
    # 8. FINAL SUMMARY
    # ======================================

    passed = sum(checks)
    total = len(checks)

    print("\n" + "=" * 60)
    print("FINAL VALIDATION RESULTS")
    print("=" * 60)

    print("Passed:", passed)
    print("Failed:", total - passed)
    print("Total:", total)

    if all(checks):

        print("\nPART 1 VALIDATION PASSED")
        print("READY FOR P1 SYSTEM IDENTIFICATION")

    else:

        print("\nVALIDATION FAILED")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

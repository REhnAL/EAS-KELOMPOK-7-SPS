
"""
EAS SPS 2026/2027
Part 2.5 - Failure Analysis and Final Validation

Post-hoc evaluation only.
No parameter optimization on test data.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from eas_data import ROOT
from eas_part2_2 import load_p1_data

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"

FOCUS = ["S7", "S9", "S10", "S13"]
BLOCK = 1000


def correlation(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if np.std(x) < 1e-12:
        return np.nan

    if np.std(y) < 1e-12:
        return np.nan

    return float(np.corrcoef(x, y)[0, 1])


def r2_score(y, prediction):

    y = np.asarray(y, dtype=float)
    prediction = np.asarray(
        prediction, dtype=float
    )

    sst = np.sum(
        (y - np.mean(y)) ** 2
    )

    if sst < 1e-12:
        return np.nan

    return float(
        1 - np.sum(
            (prediction - y) ** 2
        ) / sst
    )


def finite_or_none(value):

    return (
        float(value)
        if np.isfinite(value)
        else None
    )


def main():

    print("=" * 60)
    print("PART 2.5 - FAILURE ANALYSIS")
    print("=" * 60)

    # =====================================
    # 1. LOAD EXISTING RESULTS
    # =====================================

    metrics_path = (
        RESULTS / "part2_metrics.json"
    )

    with open(metrics_path) as f:
        metrics = json.load(f)

    predictions_path = (
        RESULTS
        / "part2_free_run_predictions.npz"
    )

    with np.load(predictions_path) as f:

        arrays = {
            key: f[key]
            for key in f.files
        }

    channels = arrays["channels"].tolist()

    data = load_p1_data(
        use_chamber=True,
        delay_s=0.0
    )

    if channels != data["channels"]:
        raise RuntimeError(
            "Sensor order mismatch"
        )

    all_time = data["time"]

    all_c = (
        data["concentrations"]
        .cpu()
        .numpy()
    )

    splits = {}

    for split in [
        "train", "validation", "test"
    ]:

        t = arrays[f"{split}_time"]

        indices = np.searchsorted(
            all_time, t
        )

        if not np.allclose(
            all_time[indices], t
        ):

            raise RuntimeError(
                "Timestamp mismatch"
            )

        measured = arrays[
            f"{split}_measured"
        ].astype(float)

        simulated = arrays[
            f"{split}_simulated"
        ].astype(float)

        valid = arrays[
            f"{split}_valid"
        ].astype(bool)

        splits[split] = {
            "time": t,
            "measured": measured,
            "simulated": simulated,
            "residual":
                simulated - measured,
            "valid": valid,
            "c": all_c[indices]
        }

    # =====================================
    # 2. GLOBAL RESIDUAL DIAGNOSTICS
    # =====================================

    records = []

    for i, channel in enumerate(channels):

        row = {"channel": channel}

        for split, d in splits.items():

            mask = d["valid"]

            y = d["measured"][mask, i]
            p = d["simulated"][mask, i]
            e = p - y

            variance = np.var(y)

            rmse = np.sqrt(
                np.mean(e ** 2)
            )

            row[f"{split}_r2"] = (
                r2_score(y, p)
            )

            row[f"{split}_rmse"] = rmse

            row[f"{split}_bias"] = (
                np.mean(e)
            )

            row[f"{split}_residual_std"] = (
                np.std(e)
            )

            row[f"{split}_mean_y"] = (
                np.mean(y)
            )

            row[f"{split}_std_y"] = (
                np.std(y)
            )

            row[f"{split}_correlation"] = (
                correlation(y, p)
            )

            row[f"{split}_nrmse"] = (
                rmse
                / max(np.sqrt(variance), 1e-12)
            )

            row[f"{split}_bias_fraction"] = (
                np.mean(e) ** 2
                / max(np.mean(e ** 2), 1e-12)
            )

            row[f"{split}_amplitude_ratio"] = (
                np.std(p)
                / max(np.std(y), 1e-12)
            )

            row[f"{split}_residual_time_corr"] = (
                correlation(
                    d["time"][mask], e
                )
            )

            row[f"{split}_residual_CO_corr"] = (
                correlation(
                    d["c"][mask, 0], e
                )
            )

            row[f"{split}_residual_C2H4_corr"] = (
                correlation(
                    d["c"][mask, 1], e
                )
            )

        row["mean_shift_train_test"] = (
            row["test_mean_y"]
            - row["train_mean_y"]
        )

        row["r2_generalization_gap"] = (
            row["train_r2"]
            - row["test_r2"]
        )

        records.append(row)

    diagnostics = pd.DataFrame(records)

    diagnostics.to_csv(
        RESULTS
        / "part2_failure_diagnostics.csv",
        index=False
    )

    print("\n[Failure Diagnostics]")

    columns = [
        "channel",
        "test_r2",
        "test_rmse",
        "test_bias",
        "test_bias_fraction",
        "test_correlation",
        "test_amplitude_ratio"
    ]

    print(
        diagnostics[columns]
        .round(5)
        .to_string(index=False)
    )

    # =====================================
    # 3. BLOCK-WISE PERFORMANCE
    # =====================================

    block_records = []

    for split, d in splits.items():

        n = len(d["time"])

        for start in range(0, n, BLOCK):

            end = min(start + BLOCK, n)

            local_valid = (
                d["valid"][start:end]
            )

            if local_valid.sum() < 30:
                continue

            for i, channel in enumerate(
                channels
            ):

                y = d["measured"][
                    start:end, i
                ][local_valid]

                p = d["simulated"][
                    start:end, i
                ][local_valid]

                e = p - y

                block_records.append({
                    "split": split,
                    "channel": channel,
                    "start_s":
                        float(d["time"][start]),
                    "end_s":
                        float(d["time"][end - 1]),
                    "r2": r2_score(y, p),
                    "rmse": np.sqrt(
                        np.mean(e ** 2)
                    ),
                    "bias": np.mean(e),
                    "measured_mean": np.mean(y),
                    "measured_std": np.std(y)
                })

    blocks = pd.DataFrame(block_records)

    blocks.to_csv(
        RESULTS
        / "part2_block_diagnostics.csv",
        index=False
    )

    # =====================================
    # 4. MATCHED-CONCENTRATION ANALYSIS
    # =====================================

    # Compare quasi-steady observations
    # in common concentration bins.
    #
    # This is a drift indicator only.
    # It does not prove sensor drift.

    def steady_table(d):

        c = d["c"].astype(float)

        # Concentration changes over 30 s.
        # First 30 observations excluded.

        stable = np.zeros(
            len(c), dtype=bool
        )

        change = np.abs(
            c[30:] - c[:-30]
        )

        stable[30:] = (
            (change[:, 0] <= 5.0)
            & (change[:, 1] <= 0.2)
        )

        mask = stable & d["valid"]

        table = pd.DataFrame(
            d["measured"][mask],
            columns=channels
        )

        table["CO_bin"] = (
            np.floor(
                c[mask, 0] / 50
            ).astype(int)
        )

        table["C2H4_bin"] = (
            np.floor(
                c[mask, 1] / 2
            ).astype(int)
        )

        group = table.groupby(
            ["CO_bin", "C2H4_bin"]
        )

        medians = group[channels].median()
        counts = group.size()

        return medians, counts

    train_med, train_count = (
        steady_table(splits["train"])
    )

    test_med, test_count = (
        steady_table(splits["test"])
    )

    common = train_med.index.intersection(
        test_med.index
    )

    matched_records = []

    for key in common:

        if (
            train_count.loc[key] < 20
            or test_count.loc[key] < 20
        ):
            continue

        for channel in channels:

            train_value = float(
                train_med.loc[key, channel]
            )

            test_value = float(
                test_med.loc[key, channel]
            )

            matched_records.append({
                "channel": channel,
                "CO_bin": int(key[0]),
                "C2H4_bin": int(key[1]),
                "train_count":
                    int(train_count.loc[key]),
                "test_count":
                    int(test_count.loc[key]),
                "train_median_y": train_value,
                "test_median_y": test_value,
                "conditional_shift":
                    test_value - train_value
            })

    matched = pd.DataFrame(
        matched_records,
        columns=[
            "channel",
            "CO_bin",
            "C2H4_bin",
            "train_count",
            "test_count",
            "train_median_y",
            "test_median_y",
            "conditional_shift"
        ]
    )

    matched.to_csv(
        RESULTS
        / "part2_matched_concentration.csv",
        index=False
    )

    drift_records = []

    for channel in channels:

        selected = matched[
            matched["channel"] == channel
        ]

        shifts = selected[
            "conditional_shift"
        ].to_numpy(dtype=float)

        drift_records.append({
            "channel": channel,
            "matched_bins": len(shifts),
            "median_conditional_shift":
                np.median(shifts)
                if len(shifts) else np.nan,
            "median_absolute_shift":
                np.median(np.abs(shifts))
                if len(shifts) else np.nan
        })

    drift = pd.DataFrame(drift_records)

    drift.to_csv(
        RESULTS
        / "part2_conditional_shift.csv",
        index=False
    )

    print("\n[Matched-Concentration Shift]")

    print(
        drift[
            drift["channel"].isin(FOCUS)
        ]
        .round(5)
        .to_string(index=False)
    )

    # =====================================
    # 5. FIGURE: FOCUS SENSOR RESIDUALS
    # =====================================

    d = splits["test"]

    fig, axes = plt.subplots(
        len(FOCUS), 2,
        figsize=(14, 11)
    )

    for row, channel in enumerate(FOCUS):

        i = channels.index(channel)

        # Fixed first test block.
        n = min(BLOCK, len(d["time"]))

        axes[row, 0].plot(
            d["time"][:n],
            d["measured"][:n, i],
            color="black",
            label="Measured"
        )

        axes[row, 0].plot(
            d["time"][:n],
            d["simulated"][:n, i],
            "--",
            label="Simulated"
        )

        axes[row, 0].set_title(
            f"{channel}: first test block"
        )

        axes[row, 0].set_ylabel("ln(G)")
        axes[row, 0].legend()

        block = blocks[
            (blocks["split"] == "test")
            & (blocks["channel"] == channel)
        ]

        axes[row, 1].plot(
            block["start_s"],
            block["bias"],
            "o-",
            label="Block mean residual"
        )

        axes[row, 1].axhline(
            0, color="black",
            linestyle=":"
        )

        axes[row, 1].set_title(
            f"{channel}: residual bias"
        )

        axes[row, 1].set_ylabel(
            "Simulated - Measured"
        )

        axes[row, 1].legend()

    for ax in axes.ravel():
        ax.grid(alpha=0.3)

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")

    plt.tight_layout()

    plt.savefig(
        FIGURES / "part2_failure_analysis.png",
        dpi=300
    )

    plt.close()

    # =====================================
    # 6. FIGURE: MEASURED VS PREDICTED
    # =====================================

    fig, axes = plt.subplots(
        2, 2, figsize=(11, 10)
    )

    mask = d["valid"]

    for ax, channel in zip(
        axes.ravel(), FOCUS
    ):

        i = channels.index(channel)

        y = d["measured"][mask, i]
        p = d["simulated"][mask, i]

        ax.scatter(
            y[::5], p[::5],
            s=4, alpha=0.25
        )

        lo = min(y.min(), p.min())
        hi = max(y.max(), p.max())

        ax.plot(
            [lo, hi], [lo, hi],
            "k--",
            label="Ideal prediction"
        )

        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)

        ax.set_xlabel("Measured ln(G)")
        ax.set_ylabel("Simulated ln(G)")

        ax.set_title(
            f"{channel} | "
            f"R2={r2_score(y, p):.3f}"
        )

        ax.grid(alpha=0.3)
        ax.legend()

    plt.tight_layout()

    plt.savefig(
        FIGURES / "part2_prediction_scatter.png",
        dpi=300
    )

    plt.close()

    # =====================================
    # 7. FIGURE: RESIDUAL VS GAS
    # =====================================

    fig, axes = plt.subplots(
        len(FOCUS), 2,
        figsize=(12, 12)
    )

    for row, channel in enumerate(FOCUS):

        i = channels.index(channel)

        e = d["residual"][mask, i]

        for gas, name in enumerate(
            ["CO", "C2H4"]
        ):

            ax = axes[row, gas]

            c = d["c"][mask, gas]

            ax.scatter(
                c[::5], e[::5],
                s=4, alpha=0.25
            )

            ax.axhline(
                0, color="black",
                linestyle="--"
            )

            ax.set_title(
                f"{channel} vs {name}"
            )

            ax.set_xlabel(
                f"{name} chamber (ppm)"
            )

            ax.set_ylabel("Residual")

            ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        FIGURES / "part2_residual_vs_gas.png",
        dpi=300
    )

    plt.close()

    # =====================================
    # 8. FIGURE: CONDITIONAL SHIFT
    # =====================================

    plt.figure(figsize=(11, 6))

    plt.bar(
        drift["channel"],
        drift["median_absolute_shift"]
    )

    plt.ylabel(
        "Median absolute conditional shift"
    )

    plt.xlabel("Sensor channel")

    plt.title(
        "Train-Test Shift at Similar "
        "Gas Concentrations"
    )

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "part2_conditional_shift.png",
        dpi=300
    )

    plt.close()

    # =====================================
    # 9. SAVE DIAGNOSTIC METRICS
    # =====================================

    failure_summary = {}

    for _, row in diagnostics.iterrows():

        channel = row["channel"]

        drift_row = drift[
            drift["channel"] == channel
        ].iloc[0]

        failure_summary[channel] = {

            key: finite_or_none(value)

            for key, value in row.items()

            if key != "channel"
        }

        failure_summary[channel].update({

            "matched_bins":
                int(drift_row["matched_bins"]),

            "median_conditional_shift":
                finite_or_none(
                    drift_row[
                        "median_conditional_shift"
                    ]
                ),

            "median_absolute_shift":
                finite_or_none(
                    drift_row[
                        "median_absolute_shift"
                    ]
                )
        })

    metrics["failure_analysis"] = {

        "focus_channels": FOCUS,

        "channels": failure_summary,

        "matched_CO_bin_ppm": 50,

        "matched_C2H4_bin_ppm": 2,

        "minimum_bin_samples": 20,

        "post_hoc_diagnostics_only": True,

        "test_used_for_optimization": False
    }

    metrics["selected_model_for_p2"] = {

        "checkpoint":
            "models/p1_asymmetric_chamber.pt",

        "selection_criterion":
            "free-run validation R2",

        "asymmetric": True,

        "use_chamber": True,

        "window_s": 120,

        "transport_delay_s": 0.0
    }

    with open(metrics_path, "w") as f:

        json.dump(
            metrics, f,
            indent=4,
            allow_nan=False
        )

    # =====================================
    # 10. FINAL VALIDATION
    # =====================================

    print("\n[Final P1 Validation]")

    checks = []

    def check(name, condition):

        status = bool(condition)

        checks.append(status)

        print(
            f'[{"PASS" if status else "FAIL"}]'
            f" {name}"
        )

    required_models = [
        "p1_asymmetric_chamber",
        "p1_symmetric_chamber",
        "p1_asymmetric_no_chamber",
        "p1_asymmetric_chamber_w60"
    ]

    for name in required_models:

        check(
            f"{name}.pt",
            (MODELS / f"{name}.pt").is_file()
        )

    for name in required_models:

        for suffix in [
            "_history.csv",
            "_parameters.csv",
            "_training.json"
        ]:

            filename = name + suffix

            check(
                filename,
                (RESULTS / filename).is_file()
            )

    required_results = [

        "part2_metrics.json",

        "part2_sensor_metrics.csv",

        "part2_tau_comparison.csv",

        "part2_free_run_predictions.npz",

        "part2_ablation_summary.csv",

        "part2_ablation_sensors.csv",

        "part2_failure_diagnostics.csv",

        "part2_block_diagnostics.csv",

        "part2_matched_concentration.csv",

        "part2_conditional_shift.csv"
    ]

    for name in required_results:

        check(
            name,
            (RESULTS / name).is_file()
        )

    required_figures = [

        "part2_overfit_test.png",

        "part2_r2_comparison.png",

        "part2_tau_comparison.png",

        "part2_test_1000s.png",

        "part2_ablation_r2.png",

        "part2_ablation_rmse.png",

        "part2_ablation_sensors.png",

        "part2_ablation_loss.png",

        "part2_failure_analysis.png",

        "part2_prediction_scatter.png",

        "part2_residual_vs_gas.png",

        "part2_conditional_shift.png"
    ]

    for name in required_figures:

        check(
            name,
            (FIGURES / name).is_file()
        )

    for name in required_models:

        filename = f"{name}_loss.png"

        check(
            filename,
            (FIGURES / filename).is_file()
        )

    required_keys = [

        "channels",
        "r2_train",
        "r2_test",
        "tau_up",
        "tau_down",
        "beta",
        "ablation"
    ]

    for key in required_keys:

        check(
            f"JSON key: {key}",
            key in metrics
        )

    for key in [

        "r2_train",
        "r2_test",
        "tau_up",
        "tau_down",
        "beta"
    ]:

        values = np.asarray(
            metrics[key], dtype=float
        )

        check(
            f"{key}: 15 finite values",
            len(values) == 15
            and np.isfinite(values).all()
        )

    check(
        "Positive tau up",
        np.all(
            np.asarray(metrics["tau_up"]) > 0
        )
    )

    check(
        "Positive tau down",
        np.all(
            np.asarray(metrics["tau_down"]) > 0
        )
    )

    for key in [
        "symmetric", "no_chamber", "W"
    ]:

        check(
            f"Ablation {key}",
            bool(
                metrics["ablation"].get(key)
            )
        )

    check(
        "Two window sizes",
        set(
            metrics["ablation"]["W"].keys()
        ) == {"60", "120"}
    )

    check(
        "Validation selected baseline",
        metrics["ablation_validation_best"]
        == "baseline"
    )

    check(
        "No test optimization",
        metrics[
            "test_used_for_optimization"
        ] is False
    )

    # =====================================
    # 11. FINAL SUMMARY
    # =====================================

    print("\n[Focus Sensor Summary]")

    focus_columns = [

        "channel",

        "test_r2",

        "test_bias",

        "test_bias_fraction",

        "test_correlation",

        "test_amplitude_ratio",

        "test_residual_time_corr",

        "test_residual_CO_corr",

        "test_residual_C2H4_corr"
    ]

    print(

        diagnostics[

            diagnostics["channel"].isin(FOCUS)

        ][focus_columns]

        .round(5)

        .to_string(index=False)
    )

    print("\n" + "=" * 60)
    print("P1 FINAL VALIDATION RESULTS")
    print("=" * 60)

    print("Passed:", sum(checks))
    print("Failed:", len(checks) - sum(checks))
    print("Total:", len(checks))

    print(
        "Selected model:",
        "p1_asymmetric_chamber.pt"
    )

    print(
        "Selection criterion:",
        "Validation R2"
    )

    print("Test optimization: NO")

    if not all(checks):

        print("P1 VALIDATION FAILED")
        raise SystemExit(1)

    print("\nPART 2.5 COMPLETED")
    print("PART 2 VALIDATION PASSED")
    print("READY FOR P2 INVERSE PROBLEM")


if __name__ == "__main__":
    main()


"""
EAS SPS 2026/2027
Part 1.5 - Step Response and Cross-Correlation

Custom least-squares grid search for FOPDT.
Custom normalized cross-correlation.
SciPy is used only for verification.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import correlate
from eas_data import ROOT


# ==========================================
# CONFIGURATION
# ==========================================

CACHE = (
    ROOT / "data" / "cache"
    / "uci322_co_1hz.npz"
)

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

PRE = 15
POST = 75
MIN_ISOLATION = 75

TAU_GRID = np.unique(
    np.r_[
        np.geomspace(1, 200, 100),
        12.0
    ]
)

DELAY_GRID = np.arange(0, 31)

MIN_R2 = 0.70

TRAIN_START = 1200
VALIDATION_START = 19440
TEST_START = 24000

# FIR centered support:
# 2 s from stage 1 + 20 s from stage 2.
GUARD = 22


# ==========================================
# 1. DETECT SET POINT CHANGES
# ==========================================

def detect_steps(concentrations):

    changes = np.diff(
        concentrations,
        axis=0
    )

    events = np.flatnonzero(
        np.any(
            np.abs(changes) > 1e-6,
            axis=1
        )
    ) + 1

    return events


def isolated_steps(events, n):

    selected = []

    for j, k in enumerate(events):

        previous = (
            events[j - 1]
            if j > 0 else 0
        )

        following = (
            events[j + 1]
            if j < len(events) - 1
            else n
        )

        if k < PRE + GUARD:
            continue

        if k + POST + GUARD > n:
            continue

        if k - previous < MIN_ISOLATION:
            continue

        if following - k < MIN_ISOLATION:
            continue

        selected.append(k)

    return np.asarray(
        selected, dtype=int
    )


# ==========================================
# 2. FIRST-ORDER PLUS DEAD TIME MODEL
# ==========================================

def step_model(t, baseline, amplitude,
               tau, delay):

    elapsed = np.maximum(
        t - delay, 0.0
    )

    return (
        baseline
        + amplitude
        * (
            1.0
            - np.exp(-elapsed / tau)
        )
    )


def build_basis():

    t = np.arange(
        -PRE, POST,
        dtype=np.float64
    )

    tau, delay = np.meshgrid(
        TAU_GRID,
        DELAY_GRID
    )

    tau = tau.ravel()
    delay = delay.ravel()

    elapsed = np.maximum(
        t[:, None] - delay[None, :],
        0.0
    )

    basis = (
        1.0
        - np.exp(
            -elapsed / tau[None, :]
        )
    )

    basis_mean = np.mean(
        basis, axis=0
    )

    centered = basis - basis_mean

    norm = np.sqrt(
        np.sum(
            centered ** 2,
            axis=0
        )
    )

    unit_basis = centered / norm

    return (
        t,
        tau,
        delay,
        basis_mean,
        norm,
        unit_basis
    )


# ==========================================
# 3. CUSTOM LEAST-SQUARES FITTING
# ==========================================

def fit_batch(signals, basis_data):

    (
        t,
        tau_grid,
        delay_grid,
        basis_mean,
        norm,
        unit_basis
    ) = basis_data

    signals = np.asarray(
        signals, dtype=np.float64
    )

    mean_y = np.mean(
        signals, axis=1
    )

    centered_y = (
        signals
        - mean_y[:, None]
    )

    sst = np.sum(
        centered_y ** 2,
        axis=1
    )

    projection = (
        centered_y @ unit_basis
    )

    best = np.argmax(
        projection ** 2,
        axis=1
    )

    row = np.arange(len(signals))

    amplitudes = (
        projection[row, best]
        / norm[best]
    )

    baselines = (
        mean_y
        - amplitudes
        * basis_mean[best]
    )

    r2 = (
        projection[row, best] ** 2
        / np.maximum(sst, 1e-30)
    )

    return {
        "tau": tau_grid[best],
        "delay": delay_grid[best],
        "amplitude": amplitudes,
        "baseline": baselines,
        "r2": np.clip(r2, 0, 1)
    }


# ==========================================
# 4. SYNTHETIC MODEL VALIDATION
# ==========================================

def synthetic_test(basis_data):

    t = basis_data[0]

    signal = step_model(
        t,
        baseline=8.0,
        amplitude=0.5,
        tau=12.0,
        delay=5.0
    )

    fit = fit_batch(
        signal[None, :],
        basis_data
    )

    result = {
        "true_tau": 12.0,
        "estimated_tau":
            float(fit["tau"][0]),
        "true_delay": 5.0,
        "estimated_delay":
            float(fit["delay"][0]),
        "r2":
            float(fit["r2"][0])
    }

    print("\n[Synthetic Fitting Test]")

    print(
        "True tau / Estimated tau:",
        12.0, result["estimated_tau"]
    )

    print(
        "True delay / Estimated delay:",
        5.0, result["estimated_delay"]
    )

    print("R2:", result["r2"])

    return result


# ==========================================
# 5. CUSTOM NORMALIZED CROSS-CORRELATION
# ==========================================

def cross_correlation(
    x, y,
    min_lag=-60,
    max_lag=120
):

    x = np.asarray(
        x, dtype=np.float64
    )

    y = np.asarray(
        y, dtype=np.float64
    )

    if len(x) != len(y):

        raise ValueError(
            "Signal lengths differ"
        )

    # Improve numerical conditioning.

    x = x - np.mean(x)
    y = y - np.mean(y)

    n = len(x)

    lags = np.arange(
        min_lag,
        max_lag + 1
    )

    values = []
    reference = []

    # SciPy reference only.

    raw_reference = correlate(
        y,
        x,
        mode="full",
        method="fft"
    )

    for lag in lags:

        if lag > 0:

            a = x[:-lag]
            b = y[lag:]

        elif lag < 0:

            a = x[-lag:]
            b = y[:lag]

        else:

            a = x
            b = y

        m = len(a)

        mean_a = np.mean(a)
        mean_b = np.mean(b)

        aa = a - mean_a
        bb = b - mean_b

        denominator = np.sqrt(
            np.sum(aa ** 2)
            * np.sum(bb ** 2)
        )

        if denominator < 1e-30:

            values.append(0.0)
            reference.append(0.0)
            continue

        # Custom correlation.

        value = (
            np.sum(aa * bb)
            / denominator
        )

        values.append(value)

        # Normalize SciPy correlation
        # with the same overlap statistics.

        ref = (
            raw_reference[n - 1 + lag]
            - m * mean_a * mean_b
        ) / denominator

        reference.append(ref)

    values = np.asarray(values)
    reference = np.asarray(reference)

    index = np.argmax(
        np.abs(values)
    )

    return {
        "lags": lags,
        "correlation": values,
        "peak_lag":
            int(lags[index]),
        "peak_correlation":
            float(values[index]),
        "scipy_max_error":
            float(
                np.max(
                    np.abs(
                        values - reference
                    )
                )
            )
    }


# ==========================================
# 6. SUMMARY FUNCTIONS
# ==========================================

def safe_median(values):

    values = np.asarray(values)

    if len(values) == 0:
        return None

    return float(np.median(values))


def summarize_fits(fits, channels):

    summary = {}

    for channel in channels:

        selected = fits[
            fits["channel"] == channel
        ]

        accepted = selected[
            selected["accepted"]
        ]

        up = accepted[
            accepted["direction"] == "up"
        ]

        down = accepted[
            accepted["direction"] == "down"
        ]

        summary[channel] = {

            "tau_up_median_s":
                safe_median(up["tau_s"]),

            "tau_down_median_s":
                safe_median(down["tau_s"]),

            "delay_median_s":
                safe_median(
                    accepted["delay_s"]
                ),

            "r2_median":
                safe_median(accepted["r2"]),

            "total_fits":
                int(len(selected)),

            "accepted_fits":
                int(len(accepted)),

            "accepted_up":
                int(len(up)),

            "accepted_down":
                int(len(down))
        }

    return summary


# ==========================================
# 7. MAIN EXPERIMENT
# ==========================================

def part1_5():

    print("=" * 60)
    print("PART 1.5 - STEP RESPONSE")
    print("=" * 60)

    with np.load(CACHE) as data:

        df = pd.DataFrame(
            data["values"],
            columns=data[
                "columns"
            ].tolist()
        )

        fs = int(data["fs"])

    if fs != 1:

        raise ValueError(
            "Expected 1 Hz cache"
        )

    time = df["time"].to_numpy()

    channels = [
        c for c in df.columns
        if c.startswith("S")
    ]

    concentrations = df[
        ["CO", "C2H4"]
    ].to_numpy()

    conductance = df[
        channels
    ].to_numpy()

    if np.any(
        ~np.isfinite(conductance)
        | (conductance <= 0)
    ):

        raise ValueError(
            "Invalid conductance"
        )

    y = np.log(conductance)

    # Detect all set point changes.

    events = detect_steps(
        concentrations
    )

    isolated = isolated_steps(
        events,
        len(time)
    )

    print("\n[Step Detection]")

    print(
        "Total set point changes:",
        len(events)
    )

    print(
        "Isolated transitions:",
        len(isolated)
    )

    if len(isolated) == 0:

        raise RuntimeError(
            "No isolated transitions"
        )

    event_table = pd.DataFrame({

        "index": events,

        "time_s": time[events],

        "delta_CO_ppm":
            concentrations[events, 0]
            - concentrations[events - 1, 0],

        "delta_C2H4_ppm":
            concentrations[events, 1]
            - concentrations[events - 1, 1],

        "isolated":
            np.isin(events, isolated)
    })

    event_table.to_csv(
        RESULTS / "part1_step_events.csv",
        index=False
    )

    # Build model grid.

    basis = build_basis()

    synthetic = synthetic_test(basis)

    # ======================================
    # 8. FIT ALL ISOLATED TRANSITIONS
    # ======================================

    records = []

    print("\n[Fitting Step Responses]")

    for k in isolated:

        segment = y[
            k - PRE:k + POST
        ].T

        fit = fit_batch(
            segment,
            basis
        )

        delta = (
            concentrations[k]
            - concentrations[k - 1]
        )

        if np.count_nonzero(
            np.abs(delta) > 1e-6
        ) == 2:

            gas_changed = "both"

        elif abs(delta[0]) > 1e-6:

            gas_changed = "CO"

        else:

            gas_changed = "C2H4"

        # Keep training-only estimates
        # separate from descriptive full-data
        # results for later PINN training.

        training_only = bool(

            time[k - PRE]
            >= TRAIN_START + GUARD

            and time[k + POST - 1]
            < VALIDATION_START - GUARD
        )

        for i, channel in enumerate(
            channels
        ):

            tau = float(
                fit["tau"][i]
            )

            delay = float(
                fit["delay"][i]
            )

            amplitude = float(
                fit["amplitude"][i]
            )

            baseline = float(
                fit["baseline"][i]
            )

            score = float(
                fit["r2"][i]
            )

            direction = (
                "up"
                if amplitude > 0
                else "down"
            )

            observed_change = abs(
                amplitude
                * (
                    1
                    - np.exp(
                        -max(
                            POST - 1 - delay,
                            0
                        ) / tau
                    )
                )
            )

            pre_noise = float(
                np.std(
                    segment[i, :PRE]
                )
            )

            # Quality flags.

            tau_boundary = bool(
                np.isclose(tau, TAU_GRID[0])
                or np.isclose(
                    tau, TAU_GRID[-1]
                )
            )

            delay_upper_boundary = bool(
                delay == DELAY_GRID[-1]
            )

            sufficient_change = bool(
                observed_change
                > max(
                    3 * pre_noise,
                    1e-5
                )
            )

            accepted = bool(
                score >= MIN_R2
                and sufficient_change
                and not tau_boundary
                and not delay_upper_boundary
            )

            records.append({

                "index": int(k),

                "time_s": float(time[k]),

                "channel": channel,

                "gas_changed": gas_changed,

                "direction": direction,

                "tau_s": tau,

                "delay_s": delay,

                "amplitude": amplitude,

                "baseline": baseline,

                "r2": score,

                "tau_boundary": tau_boundary,

                "delay_upper_boundary":
                    delay_upper_boundary,

                "sufficient_change":
                    sufficient_change,

                "accepted": accepted,

                "training_only":
                    training_only
            })

    fits = pd.DataFrame(records)

    fits.to_csv(
        RESULTS / "part1_step_fits.csv",
        index=False
    )

    full_summary = summarize_fits(
        fits,
        channels
    )

    training_fits = fits[
        fits["training_only"]
    ]

    training_summary = summarize_fits(
        training_fits,
        channels
    )

    # ======================================
    # 9. CROSS-CORRELATION
    # ======================================

    print("\n[Cross-Correlation]")

    train_mask = (
        (time >= TRAIN_START + GUARD)
        & (
            time
            < VALIDATION_START - GUARD
        )
    )

    correlation_metrics = {}

    correlation_curves = {}

    for i, channel in enumerate(
        channels
    ):

        correlation_metrics[channel] = {}

        for j, gas in enumerate(
            ["CO", "C2H4"]
        ):

            result = cross_correlation(
                concentrations[
                    train_mask, j
                ],
                y[train_mask, i]
            )

            correlation_metrics[
                channel
            ][gas] = {

                "lag_s":
                    result["peak_lag"],

                "peak_correlation":
                    result[
                        "peak_correlation"
                    ],

                "scipy_max_error":
                    result["scipy_max_error"]
            }

            correlation_curves[
                (channel, gas)
            ] = result

    # ======================================
    # 10. SUMMARY TABLE
    # ======================================

    table_rows = []

    for channel in channels:

        row = {
            "channel": channel,
            **full_summary[channel]
        }

        for gas in ["CO", "C2H4"]:

            row[f"lag_{gas}_s"] = (
                correlation_metrics[
                    channel
                ][gas]["lag_s"]
            )

            row[f"corr_{gas}"] = (
                correlation_metrics[
                    channel
                ][gas][
                    "peak_correlation"
                ]
            )

        table_rows.append(row)

    table = pd.DataFrame(table_rows)

    table.to_csv(
        RESULTS / "part1_step_summary.csv",
        index=False
    )

    print("\n[Sensor Parameter Summary]")

    display_columns = [

        "channel",

        "tau_up_median_s",

        "tau_down_median_s",

        "delay_median_s",

        "accepted_fits",

        "lag_CO_s",

        "lag_C2H4_s"
    ]

    print(
        table[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print(
        "\nTotal fitted responses:",
        len(fits)
    )

    print(
        "Accepted fits:",
        int(fits["accepted"].sum())
    )

    # ======================================
    # 11. EXAMPLE STEP RESPONSE
    # ======================================

    candidates = fits[
        (fits["channel"] == "S4")
        & fits["accepted"]
        & fits["training_only"]
    ]

    if candidates.empty:

        candidates = fits[
            fits["accepted"]
            & fits["training_only"]
        ]

    example = None

    if not candidates.empty:

        best = candidates.sort_values(
            "r2",
            ascending=False
        ).iloc[0]

        k = int(best["index"])

        channel = best["channel"]

        index = channels.index(channel)

        local_time = np.arange(
            -PRE, POST
        )

        measured = y[
            k - PRE:k + POST,
            index
        ]

        simulated = step_model(

            local_time,

            best["baseline"],

            best["amplitude"],

            best["tau_s"],

            best["delay_s"]
        )

        fig, axes = plt.subplots(
            3, 1,
            figsize=(10, 9),
            sharex=True
        )

        axes[0].step(

            local_time,

            concentrations[
                k - PRE:k + POST, 0
            ],

            where="post",

            label="CO"
        )

        axes[0].set_ylabel("CO (ppm)")

        axes[1].step(

            local_time,

            concentrations[
                k - PRE:k + POST, 1
            ],

            where="post",

            label="C2H4"
        )

        axes[1].set_ylabel("C2H4 (ppm)")

        axes[2].plot(

            local_time,

            measured,

            label="Measured"
        )

        axes[2].plot(

            local_time,

            simulated,

            "--",

            label="First-order model"
        )

        axes[2].axvline(

            best["delay_s"],

            color="red",

            linestyle=":",

            label="Estimated delay"
        )

        axes[2].set_ylabel("ln(G)")

        axes[2].set_xlabel(
            "Time from set point change (s)"
        )

        for ax in axes:

            ax.axvline(
                0,
                color="black",
                linestyle=":"
            )

            ax.grid(alpha=0.3)
            ax.legend()

        fig.suptitle(

            f'{channel} | '
            f'tau={best["tau_s"]:.2f}s | '
            f'delay={best["delay_s"]:.1f}s | '
            f'R2={best["r2"]:.3f}'
        )

        plt.tight_layout()

        plt.savefig(

            FIGURES
            / "part1_step_response.png",

            dpi=300
        )

        plt.close()

        example = {

            "channel": channel,

            "time_s":
                float(best["time_s"]),

            "tau_s":
                float(best["tau_s"]),

            "delay_s":
                float(best["delay_s"]),

            "r2":
                float(best["r2"])
        }

    else:

        print(
            "WARNING: No accepted training "
            "fit for example figure."
        )

    # ======================================
    # 12. TAU COMPARISON FIGURE
    # ======================================

    position = np.arange(
        len(channels)
    )

    def as_nan(value):

        return (
            np.nan
            if value is None
            else value
        )

    tau_up = [

        as_nan(
            full_summary[c][
                "tau_up_median_s"
            ]
        )

        for c in channels
    ]

    tau_down = [

        as_nan(
            full_summary[c][
                "tau_down_median_s"
            ]
        )

        for c in channels
    ]

    plt.figure(figsize=(12, 6))

    plt.bar(

        position - 0.18,

        tau_up,

        0.36,

        label="Tau up"
    )

    plt.bar(

        position + 0.18,

        tau_down,

        0.36,

        label="Tau down"
    )

    plt.axhline(

        12,

        linestyle="--",

        color="black",

        label="Chamber tau = 12 s"
    )

    plt.xticks(position, channels)

    plt.ylabel(
        "Median time constant (s)"
    )

    plt.xlabel("Sensor channel")

    plt.title(
        "Estimated Sensor Time Constants"
    )

    plt.legend()

    plt.grid(
        axis="y", alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(

        FIGURES
        / "part1_tau_comparison.png",

        dpi=300
    )

    plt.close()

    # ======================================
    # 13. CROSS-CORRELATION FIGURE
    # ======================================

    fig, axes = plt.subplots(

        3, 1,

        figsize=(10, 9),

        sharex=True
    )

    for ax, channel in zip(

        axes,

        ["S4", "S5", "S9"]
    ):

        for gas in ["CO", "C2H4"]:

            result = correlation_curves[
                (channel, gas)
            ]

            ax.plot(

                result["lags"],

                result["correlation"],

                label=gas
            )

            ax.scatter(

                result["peak_lag"],

                result[
                    "peak_correlation"
                ],

                s=30
            )

        ax.axvline(

            0,

            color="black",

            linestyle=":"
        )

        ax.set_title(channel)

        ax.set_ylabel("Correlation")

        ax.legend()

        ax.grid(alpha=0.3)

    axes[-1].set_xlabel(
        "Lag (s)"
    )

    fig.suptitle(
        "Set Point vs Sensor Cross-Correlation"
    )

    plt.tight_layout()

    plt.savefig(

        FIGURES
        / "part1_cross_correlation.png",

        dpi=300
    )

    plt.close()

    # ======================================
    # 14. SAVE METRICS
    # ======================================

    metrics = {

        "total_setpoint_changes":
            int(len(events)),

        "isolated_transitions":
            int(len(isolated)),

        "minimum_isolation_s":
            MIN_ISOLATION,

        "pre_transition_s": PRE,

        "post_transition_s": POST,

        "minimum_fit_r2": MIN_R2,

        "chamber_tau_s": 12.0,

        "total_fits":
            int(len(fits)),

        "accepted_fits":
            int(fits["accepted"].sum()),

        "synthetic_test": synthetic,

        "full_data_summary":
            full_summary,

        "training_only_summary":
            training_summary,

        "cross_correlation":
            correlation_metrics,

        "example_fit": example
    }

    path = (
        RESULTS
        / "part1_metrics.json"
    )

    if path.exists():

        with open(path) as f:
            existing = json.load(f)

    else:

        existing = {}

    existing["part1_5"] = metrics

    with open(path, "w") as f:

        json.dump(
            existing,
            f,
            indent=4,
            allow_nan=False
        )

    max_correlation_error = max(

        correlation_metrics[c][g][
            "scipy_max_error"
        ]

        for c in channels

        for g in ["CO", "C2H4"]
    )

    print("\n" + "=" * 60)
    print("STEP RESPONSE RESULTS")
    print("=" * 60)

    print(
        "Chamber theoretical tau: 12 s"
    )

    print(
        "Cross-correlation SciPy max error:",
        f"{max_correlation_error:.6e}"
    )

    print(
        "Accepted fits:",
        int(fits["accepted"].sum()),
        "/", len(fits)
    )

    print(
        "Saved: part1_step_events.csv"
    )

    print(
        "Saved: part1_step_fits.csv"
    )

    print(
        "Saved: part1_step_summary.csv"
    )

    print(
        "Updated part1_metrics.json"
    )

    print("\nPART 1.5 COMPLETED")


if __name__ == "__main__":

    part1_5()

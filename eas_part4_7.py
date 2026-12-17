"""
EAS SPS 2026/2027
Part 4.7 - Final P3 Validation

Checks reproducibility, numerical consistency,
physical constraints and required deliverables.
No retraining.
"""

import json
import numpy as np
import pandas as pd
import torch

from eas_data import ROOT

from eas_part4_2 import (
    FourierNet,
    load_p3_data,
    physics_residual
)

from eas_part4_4 import experiment_name

from eas_part4_5 import (
    butterworth_highpass,
    zero_phase_filter,
    dft_at_frequency,
    theoretical_response
)

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"
CACHE = ROOT / "data" / "cache"

TAU_MIN = 0.5
LAMBDA_PHYS = 0.1
SEED = 2026
STEPS = 3000
FS = 5.0
FB = 0.075

torch.set_num_threads(1)

checks = []
warnings = []


# ==========================================
# 1. VALIDATION HELPERS
# ==========================================

def check(name, condition):

    passed = bool(condition)

    checks.append({
        "check": name,
        "passed": passed
    })

    print(
        f"[{'PASS' if passed else 'FAIL'}] "
        f"{name}"
    )

    return passed


def warn(name, message):

    warnings.append({
        "warning": name,
        "message": message
    })

    print(f"[WARNING] {name}: {message}")


def read_json(path):

    with open(path) as f:
        return json.load(f)


def valid_file(path):

    return (
        path.is_file()
        and path.stat().st_size > 0
    )


def close(a, b, atol=1e-6, rtol=1e-5):

    return np.allclose(
        a, b,
        atol=atol,
        rtol=rtol
    )


def finite(x):

    return np.isfinite(
        np.asarray(x, dtype=float)
    ).all()


# ==========================================
# 2. CHECK REQUIRED DELIVERABLES
# ==========================================

def check_required_files():

    print("\n[Required Deliverables]")

    result_files = [
        "part4_preprocess_exp102.json",
        "part4_architecture_tests.json",
        "part4_smoke_summary.json",
        "part4_tau_sensitivity_smoke.json",
        "part4_tau_sensitivity_smoke.csv",
        "part4_selected_samples.csv",
        "part4_lambda_comparison.csv",
        "part4_tau_cv.csv",
        "part4_cross_class_summary.csv",
        "part4_cross_class_summary.json",
        "part4_tau_sensitivity_full.csv",
        "part4_tau_sensitivity_full_sensors.csv",
        "part4_tau_sensitivity_full.json",
        "part4_results.json"
    ]

    for name in result_files:

        check(
            f"results/{name}",
            valid_file(RESULTS / name)
        )

    figure_files = [
        "part4_fir_response_exp102.png",
        "part4_decimation_exp102.png",
        "part4_normalized_exp102.png",
        "part4_smoke_fit.png",
        "part4_smoke_loss.png",
        "part4_lambda_comparison.png",
        "part4_tau_cross_class.png",
        "part4_tau_cv.png",
        "part4_tau_mean_sd.png",
        "part4_cross_class_metrics.png",
        "part4_tau_sensitivity_full.png"
    ]

    for name in figure_files:

        check(
            f"figures/{name}",
            valid_file(FIGURES / name)
        )


# ==========================================
# 3. PREPROCESSING VALIDATION
# ==========================================

def validate_preprocessing(exp):

    path = CACHE / f"uci308_exp{exp}_5hz.npz"

    check(
        f"Exp {exp}: preprocessing cache",
        valid_file(path)
    )

    with np.load(path) as f:

        t = f["time"]
        y = f["signals"]
        filtered = f["signals_filtered"]
        baseline = f["baseline"]
        scale = f["scale"]
        fir = f["fir"]

        check(
            f"Exp {exp}: 1500 samples",
            len(t) == 1500
        )

        check(
            f"Exp {exp}: 16 sensors",
            y.shape == (16, 1500)
        )

        check(
            f"Exp {exp}: 5 Hz sampling",
            close(float(f["fs"]), FS)
            and close(
                np.diff(t),
                1/FS,
                atol=3e-5
            )
        )

        check(
            f"Exp {exp}: finite data",
            finite(y)
            and finite(filtered)
        )

        check(
            f"Exp {exp}: positive scales",
            np.all(scale > 0)
        )

        reconstructed = (
            y * scale.reshape(-1, 1)
            + baseline.reshape(-1, 1)
        )

        check(
            f"Exp {exp}: normalization reconstruction",
            close(
                reconstructed,
                filtered,
                atol=1e-6
            )
        )

        check(
            f"Exp {exp}: normalized peak amplitude",
            close(
                np.max(np.abs(y), axis=1),
                np.ones(16)
            )
        )

        check(
            f"Exp {exp}: FIR symmetry",
            close(fir, fir[::-1])
        )

        check(
            f"Exp {exp}: FIR unit DC gain",
            close(fir.sum(), 1.0)
        )

        # Anti-alias frequency response.

        freq = np.fft.rfftfreq(
            65536,
            d=1/25.0
        )

        response = np.abs(
            np.fft.rfft(fir, 65536)
        )

        stopband = response[freq >= 2.5]

        attenuation_db = (
            -20*np.log10(
                max(stopband.max(), 1e-15)
            )
        )

        check(
            f"Exp {exp}: anti-alias attenuation >= 40 dB",
            attenuation_db >= 40
        )


# ==========================================
# 4. ARCHITECTURE VALIDATION
# ==========================================

def validate_architecture():

    print("\n[Architecture Validation]")

    summary = read_json(
        RESULTS / "part4_architecture_tests.json"
    )

    check(
        "Autograd analytic test",
        summary["autograd_max_error"] < 1e-10
    )

    check(
        "Analytic ODE test",
        summary["analytic_ode_max_residual"] < 1e-10
    )

    model = FourierNet(
        duration=299.8,
        tau_min=TAU_MIN
    )

    t = torch.linspace(
        0, 299.8, 32
    ).reshape(-1, 1)

    with torch.no_grad():

        y, u = model(t)

    check(
        "FourierNet sensor output",
        tuple(y.shape) == (32, 16)
    )

    check(
        "FourierNet latent output",
        tuple(u.shape) == (32, 1)
    )

    check(
        "Architecture: nonnegative latent",
        bool(torch.all(u >= 0))
    )

    check(
        "Architecture: tau constraint",
        bool(torch.all(model.tau() >= TAU_MIN))
    )

    check(
        "Architecture: K1 scale constraint",
        model.K()[0].item() == 1.0
    )

    residual, _, _, derivative = (
        physics_residual(model, t)
    )

    check(
        "Architecture: residual dimensions",
        tuple(residual.shape) == (32, 16)
    )

    check(
        "Architecture: derivative dimensions",
        tuple(derivative.shape) == (32, 16)
    )

    check(
        "Architecture: finite residual",
        bool(torch.isfinite(residual).all())
    )


# ==========================================
# 5. RECOMPUTE FREQUENCY RESULTS
# ==========================================

def recompute_frequency(
    t, reference, latent, tau, K
):

    b, a = butterworth_highpass(
        3, 0.07, FS
    )

    mask = (
        (t >= 40.0)
        & (t < 170.0)
    )

    uh = zero_phase_filter(
        b, a, latent
    )

    U = dft_at_frequency(
        uh[mask],
        FS,
        FB
    )

    theory, phase = theoretical_response(
        tau, FB
    )

    measured_ratios = []

    for i in range(16):

        yh = zero_phase_filter(
            b, a, reference[:, i]
        )

        Y = dft_at_frequency(
            yh[mask],
            FS,
            FB
        )

        ratio = (
            abs(Y)/(K[i]*abs(U))
        )

        measured_ratios.append(ratio)

    return (
        np.asarray(measured_ratios),
        np.asarray(theory),
        float(abs(U))
    )


# ==========================================
# 6. VALIDATE INDIVIDUAL EXPERIMENT
# ==========================================

def validate_experiment(
    exp,
    tau_min,
    lambda_phys,
    mandatory=None
):

    name = experiment_name(
        exp,
        tau_min,
        lambda_phys
    )

    print(f"\n[Experiment: {name}]")

    training_path = (
        RESULTS / f"{name}_training.json"
    )

    frequency_path = (
        RESULTS / f"{name}_frequency.json"
    )

    prediction_path = (
        RESULTS / f"{name}_predictions.npz"
    )

    checkpoint_path = (
        MODELS / f"{name}.pt"
    )

    history_path = (
        RESULTS / f"{name}_history.csv"
    )

    parameter_path = (
        RESULTS / f"{name}_parameters.csv"
    )

    frequency_csv = (
        RESULTS / f"{name}_frequency.csv"
    )

    for path in [
        training_path,
        frequency_path,
        prediction_path,
        checkpoint_path,
        history_path,
        parameter_path,
        frequency_csv
    ]:

        check(
            f"{name}: {path.name}",
            valid_file(path)
        )

    training = read_json(training_path)
    frequency = read_json(frequency_path)

    history = pd.read_csv(history_path)

    with np.load(prediction_path) as f:

        t = f["time"]
        reference = f["reference"]
        prediction = f["prediction"]
        latent = f["latent"]
        tau = f["tau"]
        K = f["K"]
        residual = f["physics_residual"]
        derivative = f["dy_dt"]

    # Metadata and dimensions.

    check(
        f"{name}: correct experiment ID",
        training["exp"] == exp
    )

    check(
        f"{name}: correct seed",
        training["seed"] == SEED
    )

    check(
        f"{name}: correct training steps",
        training["steps"] == STEPS
        and len(history) == STEPS
    )

    check(
        f"{name}: correct lambda",
        close(
            training["lambda_phys"],
            lambda_phys
        )
    )

    check(
        f"{name}: correct tau minimum",
        close(training["tau_min_s"], tau_min)
    )

    check(
        f"{name}: sensor dimensions",
        reference.shape == (1500, 16)
        and prediction.shape == (1500, 16)
    )

    check(
        f"{name}: latent dimensions",
        latent.shape == (1500,)
    )

    check(
        f"{name}: parameter dimensions",
        tau.shape == (16,)
        and K.shape == (16,)
    )

    check(
        f"{name}: finite predictions",
        finite(prediction)
        and finite(latent)
        and finite(residual)
        and finite(derivative)
    )

    # Physical constraints.

    check(
        f"{name}: tau constraint",
        finite(tau)
        and np.all(tau >= tau_min)
    )

    check(
        f"{name}: positive gains",
        finite(K)
        and np.all(K > 0)
    )

    check(
        f"{name}: K1 = 1",
        K[0] == 1.0
    )

    check(
        f"{name}: nonnegative latent",
        np.all(latent >= 0)
    )

    check(
        f"{name}: tau consistency",
        close(tau, training["tau"])
        and close(tau, frequency["tau"])
    )

    check(
        f"{name}: K consistency",
        close(K, training["K"])
        and close(K, frequency["K"])
    )

    # Recompute fitting metrics.

    error = (
        prediction.astype(np.float64)
        - reference.astype(np.float64)
    )

    rmse = np.sqrt(
        np.mean(error**2, axis=0)
    )

    sse = np.sum(error**2, axis=0)

    reference64 = reference.astype(
        np.float64
    )

    sst = np.sum(
        (
            reference64
            - reference64.mean(axis=0)
        )**2,
        axis=0
    )

    r2 = 1-sse/sst

    check(
        f"{name}: RMSE reproducibility",
        close(
            rmse,
            training["rmse_normalized"]
        )
    )

    check(
        f"{name}: R2 reproducibility",
        close(r2, training["r2"])
    )

    check(
        f"{name}: physics MSE reproducibility",
        close(
            np.mean(residual**2),
            training["physics_mse_dense_grid"]
        )
    )

    # Verify saved physics residual.

    reconstructed_residual = (
        tau.reshape(1, -1)*derivative
        + prediction
        - K.reshape(1, -1)
        * latent.reshape(-1, 1)
    )

    check(
        f"{name}: ODE residual identity",
        close(
            reconstructed_residual,
            residual,
            atol=1e-5
        )
    )

    # Verify checkpoint inference.

    data = load_p3_data(exp)

    check(
        f"{name}: reference data consistency",
        close(
            data["y"].numpy(),
            reference
        )
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model = FourierNet(
        duration=data["duration"],
        tau_min=tau_min
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    with torch.no_grad():

        y_new, u_new = model(data["time"])

        tau_new = model.tau().numpy()
        K_new = model.K().numpy()

    check(
        f"{name}: checkpoint sensor prediction",
        close(
            y_new.numpy(),
            prediction,
            atol=1e-5
        )
    )

    check(
        f"{name}: checkpoint latent prediction",
        close(
            u_new.numpy().ravel(),
            latent,
            atol=1e-5
        )
    )

    check(
        f"{name}: checkpoint parameters",
        close(tau_new, tau)
        and close(K_new, K)
    )

    # Recompute DFT validation.

    measured_ratio, theory_ratio, amplitude = (
        recompute_frequency(
            t, reference,
            latent, tau, K
        )
    )

    check(
        f"{name}: measured ratio reproducibility",
        close(
            measured_ratio,
            frequency["ratio_measured"]
        )
    )

    check(
        f"{name}: theoretical ratio reproducibility",
        close(
            theory_ratio,
            frequency["ratio_theory"]
        )
    )

    check(
        f"{name}: latent amplitude reproducibility",
        close(
            amplitude,
            frequency["latent_amplitude_fb"],
            atol=1e-9
        )
    )

    relative_error = (
        100*np.abs(
            measured_ratio-theory_ratio
        )/theory_ratio
    )

    check(
        f"{name}: relative ratio error reproducibility",
        close(
            relative_error.mean(),
            frequency[
                "mean_relative_ratio_error_percent"
            ]
        )
    )

    check(
        f"{name}: spectral closure",
        frequency[
            "maximum_spectral_closure_error"
        ] < 1e-5
    )

    # Required final JSON consistency.

    if mandatory is not None:

        check(
            f"{name}: final JSON tau",
            close(mandatory["tau"], tau)
        )

        check(
            f"{name}: final JSON K",
            close(mandatory["K"], K)
        )

        check(
            f"{name}: final JSON frequency",
            close(mandatory["fb"], FB)
        )

        check(
            f"{name}: final JSON measured ratio",
            close(
                mandatory["ratio_measured"],
                measured_ratio
            )
        )

        check(
            f"{name}: final JSON theory ratio",
            close(
                mandatory["ratio_theory"],
                theory_ratio
            )
        )

    # Scientific warnings are deliberately
    # separated from implementation failures.

    if training["tau_tail_change_percent"] > 2:

        warn(
            f"{name}: tau convergence",
            (
                "Mean tau tail change = "
                f"{training['tau_tail_change_percent']:.3f}%"
            )
        )

    if frequency[
        "mean_relative_ratio_error_percent"
    ] > 20:

        warn(
            f"{name}: frequency consistency",
            (
                "Mean relative ratio error = "
                f"{relative_error.mean():.3f}%"
            )
        )

    if amplitude < 1e-4:

        warn(
            f"{name}: weak latent excitation",
            (
                f"Amplitude at fb = {amplitude:.6e}; "
                "ratio may be ill-conditioned"
            )
        )

    # Verify experiment figures.

    suffixes = [
        "sensor_fits",
        "latent_input",
        "parameters",
        "training",
        "physics_residual",
        "frequency_ratio",
        "frequency_phase",
        "frequency_spectrum",
        "highpass_signals",
        "spectral_diagnostics"
    ]

    for suffix in suffixes:

        path = FIGURES / f"{name}_{suffix}.png"

        check(
            f"{name}: figure {suffix}",
            valid_file(path)
        )

    return training, frequency


# ==========================================
# 7. CROSS-CLASS VALIDATION
# ==========================================

def validate_cross_class():

    print("\n[Cross-Class Validation]")

    final = read_json(
        RESULTS / "part4_results.json"
    )

    selected = pd.read_csv(
        RESULTS / "part4_selected_samples.csv"
    )

    summary = read_json(
        RESULTS / "part4_cross_class_summary.json"
    )

    check(
        "Exactly three selected samples",
        len(selected) == 3
        and len(final) == 3
    )

    check(
        "Distinct concentration classes",
        len(
            selected[
                ["ace_conc", "eth_conc"]
            ].drop_duplicates()
        ) == 3
    )

    check(
        "Distinct experiment IDs",
        selected["exp"].is_unique
    )

    check(
        "Final JSON sample labels",
        set(final.keys())
        == set(selected["sample_label"])
    )

    tau_matrix = []

    for _, row in selected.iterrows():

        exp = int(row["exp"])
        label = row["sample_label"]

        mandatory = final[label]

        check(
            f"{label}: final JSON schema",
            set(mandatory.keys()) == {
                "tau",
                "K",
                "fb",
                "ratio_measured",
                "ratio_theory"
            }
        )

        validate_preprocessing(exp)

        training, frequency = (
            validate_experiment(
                exp,
                TAU_MIN,
                LAMBDA_PHYS,
                mandatory=mandatory
            )
        )

        tau_matrix.append(
            np.asarray(
                training["tau"],
                dtype=np.float64
            )
        )

    tau_matrix = np.stack(
        tau_matrix,
        axis=0
    )

    check(
        "Cross-class tau matrix",
        tau_matrix.shape == (3, 16)
    )

    mean = tau_matrix.mean(axis=0)
    std = tau_matrix.std(axis=0, ddof=1)
    cv = 100*std/mean

    table = pd.read_csv(
        RESULTS / "part4_tau_cv.csv"
    )

    check(
        "CV table sensor count",
        len(table) == 16
    )

    check(
        "Tau mean reproducibility",
        close(mean, table["tau_mean_s"])
    )

    check(
        "Tau sample SD reproducibility",
        close(std, table["tau_std_s"])
    )

    check(
        "CV reproducibility",
        close(cv, table["cv_percent"])
    )

    check(
        "Mean CV reproducibility",
        close(
            cv.mean(),
            summary["mean_cv_percent"]
        )
    )

    check(
        "Median CV reproducibility",
        close(
            np.median(cv),
            summary["median_cv_percent"]
        )
    )

    check(
        "Maximum CV reproducibility",
        close(
            cv.max(),
            summary["maximum_cv_percent"]
        )
    )

    check(
        "Minimum CV reproducibility",
        close(
            cv.min(),
            summary["minimum_cv_percent"]
        )
    )

    check(
        "Highest CV sensor",
        summary["highest_cv_sensor"]
        == f"S{np.argmax(cv)+1}"
    )

    check(
        "Lowest CV sensor",
        summary["lowest_cv_sensor"]
        == f"S{np.argmin(cv)+1}"
    )

    print(
        "\nRecomputed mean CV:",
        cv.mean()
    )

    return summary


# ==========================================
# 8. LAMBDA SENSITIVITY VALIDATION
# ==========================================

def validate_lambda_comparison():

    print("\n[Lambda Comparison Validation]")

    table = pd.read_csv(
        RESULTS / "part4_lambda_comparison.csv"
    )

    check(
        "Three lambda configurations",
        len(table) == 3
        and close(
            sorted(table["lambda_phys"]),
            [0.01, 0.1, 1.0]
        )
    )

    check(
        "Exactly one selected lambda",
        table["selected"].sum() == 1
    )

    selected = table.loc[
        table["selected"],
        "lambda_phys"
    ].iloc[0]

    check(
        "Selected lambda = 0.1",
        close(selected, LAMBDA_PHYS)
    )

    for weight in [0.01, 0.1, 1.0]:

        name = experiment_name(
            102,
            TAU_MIN,
            weight
        )

        training = read_json(
            RESULTS / f"{name}_training.json"
        )

        frequency = read_json(
            RESULTS / f"{name}_frequency.json"
        )

        row = table.loc[
            np.isclose(
                table["lambda_phys"],
                weight
            )
        ].iloc[0]

        check(
            f"Lambda {weight}: RMSE consistency",
            close(
                row["mean_rmse"],
                training["mean_rmse_normalized"]
            )
        )

        check(
            f"Lambda {weight}: physics MSE consistency",
            close(
                row["physics_mse"],
                training["physics_mse_dense_grid"]
            )
        )

        check(
            f"Lambda {weight}: frequency consistency",
            close(
                row["ratio_error_percent"],
                frequency[
                    "mean_relative_ratio_error_percent"
                ]
            )
        )


# ==========================================
# 9. TAU SENSITIVITY VALIDATION
# ==========================================

def validate_tau_sensitivity():

    print("\n[Tau Sensitivity Validation]")

    table = pd.read_csv(
        RESULTS /
        "part4_tau_sensitivity_full.csv"
    )

    summary = read_json(
        RESULTS /
        "part4_tau_sensitivity_full.json"
    )

    matrix = np.asarray(
        summary["tau_matrix"],
        dtype=np.float64
    )

    limits = [0.1, 0.5, 2.0]

    check(
        "Three minimum tau configurations",
        len(table) == 3
        and close(
            sorted(table["tau_min_s"]),
            limits
        )
    )

    check(
        "Sensitivity tau matrix",
        matrix.shape == (3, 16)
    )

    check(
        "Sensitivity: finite parameters",
        finite(matrix)
    )

    for j, limit in enumerate(limits):

        name = experiment_name(
            102,
            limit,
            LAMBDA_PHYS
        )

        training = read_json(
            RESULTS / f"{name}_training.json"
        )

        frequency = read_json(
            RESULTS / f"{name}_frequency.json"
        )

        row = table.loc[
            np.isclose(
                table["tau_min_s"],
                limit
            )
        ].iloc[0]

        check(
            f"Tau min {limit}: physical constraint",
            np.all(matrix[j] >= limit)
        )

        check(
            f"Tau min {limit}: parameter consistency",
            close(
                matrix[j],
                training["tau"]
            )
        )

        check(
            f"Tau min {limit}: mean tau consistency",
            close(
                matrix[j].mean(),
                row["mean_tau_s"]
            )
        )

        check(
            f"Tau min {limit}: RMSE consistency",
            close(
                row["mean_rmse"],
                training["mean_rmse_normalized"]
            )
        )

        check(
            f"Tau min {limit}: frequency consistency",
            close(
                row["ratio_error_percent"],
                frequency[
                    "mean_relative_ratio_error_percent"
                ]
            )
        )

    sensor_table = pd.read_csv(
        RESULTS /
        "part4_tau_sensitivity_full_sensors.csv"
    )

    columns = [
        "tau_min_0p1_s",
        "tau_min_0p5_s",
        "tau_min_2p0_s"
    ]

    check(
        "Sensitivity sensor table consistency",
        close(
            sensor_table[columns].to_numpy().T,
            matrix
        )
    )


# ==========================================
# 10. FINAL VALIDATION
# ==========================================

def main():

    print("="*60)
    print("PART 4.7 - FINAL P3 VALIDATION")
    print("="*60)

    check_required_files()

    validate_architecture()

    cross_class = validate_cross_class()

    validate_lambda_comparison()

    validate_tau_sensitivity()

    total = len(checks)

    passed = sum(
        int(item["passed"])
        for item in checks
    )

    failed = total-passed

    status = (
        "PASS" if failed == 0
        else "FAIL"
    )

    validation = {
        "part": 4,
        "status": status,
        "total_checks": total,
        "passed_checks": passed,
        "failed_checks": failed,
        "scientific_warning_count": len(warnings),
        "checks": checks,
        "scientific_warnings": warnings,
        "selected_lambda": LAMBDA_PHYS,
        "selected_tau_min": TAU_MIN,
        "sample_count": 3,
        "sensor_count": 16,
        "mean_cv_percent": (
            cross_class["mean_cv_percent"]
        ),
        "retraining_performed": False,
        "evaluation_type": (
            "Implementation and reproducibility "
            "validation, not proof of physical "
            "model correctness"
        )
    }

    with open(
        RESULTS / "part4_final_validation.json",
        "w"
    ) as f:

        json.dump(
            validation,
            f,
            indent=4,
            allow_nan=False
        )

    print("\n"+"="*60)
    print("PART 4 FINAL VALIDATION RESULTS")
    print("="*60)

    print("Total checks:", total)
    print("Passed:", passed)
    print("Failed:", failed)

    print(
        "Scientific warnings:",
        len(warnings)
    )

    print(
        "Mean CV:",
        cross_class["mean_cv_percent"]
    )

    print("Selected lambda:", LAMBDA_PHYS)
    print("Selected tau minimum:", TAU_MIN)

    print(
        "Retraining performed: NO"
    )

    print("Implementation status:", status)

    print(
        "Saved: part4_final_validation.json"
    )

    if failed:

        print("\n[Failed Checks]")

        for item in checks:

            if not item["passed"]:
                print("-", item["check"])

        raise SystemExit(1)

    print(
        "\nPART 4 COMPLETED"
    )


if __name__ == "__main__":
    main()
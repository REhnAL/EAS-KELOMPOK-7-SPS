import argparse
import subprocess
import sys
import time

from pathlib import Path


ROOT = Path(__file__).resolve().parent


# ==========================================================
# EXPERIMENT PIPELINES
# ==========================================================

PIPELINES = {

    "1": [
        ("eas_data.py",),
        ("eas_signal.py",),
        ("eas_part1_2.py",),
        ("eas_part1_3.py",),
        ("eas_part1_4.py",),
        ("eas_part1_5.py",),
        ("eas_part1_6.py",),
        ("eas_part1_validate.py",),
    ],

    "2": [
        ("eas_physics.py",),

        (
            "eas_part2_2.py",
            "--smoke"
        ),

        (
            "eas_part2_2.py",
            "--steps", "1200"
        ),

        ("eas_part2_3.py",),
        ("eas_part2_4.py",),
        ("eas_part2_5.py",),
    ],

    "3": [
        ("eas_part3_1.py",),

        (
            "eas_part3_2.py",
            "--steps", "1200"
        ),

        ("eas_part3_3.py",),
        ("eas_part3_4.py",),
        ("eas_part3_5.py",),
        ("eas_part3_6.py",),
    ],

    "4": [
        (
            "eas_part4_1.py",
            "--exp", "102"
        ),

        ("eas_part4_2.py",),

        (
            "eas_part4_3.py",
            "--steps", "400",
            "--sensitivity"
        ),

        (
            "eas_part4_4.py",
            "--exp", "102",
            "--steps", "3000",
            "--tau-min", "0.5",
            "--lambda-phys", "0.01"
        ),

        (
            "eas_part4_5.py",
            "--exp", "102",
            "--tau-min", "0.5",
            "--lambda-phys", "0.01"
        ),

        (
            "eas_part4_4.py",
            "--exp", "102",
            "--steps", "3000",
            "--tau-min", "0.5",
            "--lambda-phys", "0.1"
        ),

        (
            "eas_part4_5.py",
            "--exp", "102",
            "--tau-min", "0.5",
            "--lambda-phys", "0.1"
        ),

        (
            "eas_part4_4.py",
            "--exp", "102",
            "--steps", "3000",
            "--tau-min", "0.5",
            "--lambda-phys", "1.0"
        ),

        (
            "eas_part4_5.py",
            "--exp", "102",
            "--tau-min", "0.5",
            "--lambda-phys", "1.0"
        ),

        ("eas_part4_6.py",),

        (
            "eas_part4_6.py",
            "--tau-sensitivity"
        ),

        ("eas_part4_7.py",),
    ],

    "bonus": [
        ("eas_bonus_1.py",),
        ("eas_bonus_2.py",),

        (
            "eas_bonus_3.py",
            "--gas", "1",
            "--steps", "400"
        ),

        (
            "eas_bonus_4.py",
            "--steps", "600",
            "--seeds", "2026", "2027", "2028"
        ),

        ("eas_bonus_5.py",),
        ("eas_bonus_6.py",),
    ],
}


# ==========================================================
# VALIDATION PIPELINES
# ==========================================================

VALIDATION_PIPELINES = {
    "1": [
        ("eas_part1_validate.py",)
    ],

    "2": [
        ("eas_part2_5.py",)
    ],

    "3": [
        ("eas_part3_6.py",)
    ],

    "4": [
        ("eas_part4_7.py",)
    ],

    "bonus": [
        ("eas_bonus_6.py",)
    ]
}


PART_NAMES = {
    "1": "SIGNAL PROCESSING",
    "2": "P1 SYSTEM IDENTIFICATION",
    "3": "P2 INVERSE PROBLEM",
    "4": "P3 CONTINUOUS-TIME PINN",
    "bonus": "SENSOR DRIFT COMPENSATION"
}


# ==========================================================
# RUN INDIVIDUAL SCRIPT
# ==========================================================

def run_script(arguments, dry_run=False):

    script = ROOT / arguments[0]

    if not script.is_file():

        raise FileNotFoundError(
            f"Required script not found: {script}"
        )

    if script.stat().st_size == 0:

        raise RuntimeError(
            f"Empty script: {script}"
        )

    command = [
        sys.executable,
        "-u",
        str(script),
        *arguments[1:]
    ]

    display_command = (
        "python " + " ".join(arguments)
    )

    if dry_run:

        print(
            f"[DRY RUN] {display_command}"
        )

        return

    print("\n" + "-" * 60)

    print(
        f"Running: {display_command}",
        flush=True
    )

    print("-" * 60)

    subprocess.run(
        command,
        cwd=ROOT,
        check=True
    )


# ==========================================================
# RUN SELECTED PART
# ==========================================================

def run_part(
    part,
    dry_run=False,
    validate_only=False,
    force_grid=False
):

    start = time.time()

    print("\n" + "=" * 60)

    print(
        f"PART {part.upper()} - {PART_NAMES[part]}"
    )

    print("=" * 60)

    if validate_only:

        scripts = VALIDATION_PIPELINES[part]

    else:

        scripts = PIPELINES[part]

    for index, arguments in enumerate(
        scripts,
        start=1
    ):

        arguments = tuple(arguments)

        if (
            force_grid
            and arguments[0] == "eas_part3_2.py"
        ):

            arguments += ("--force",)

        print(
            f"\n[{index}/{len(scripts)}]"
        )

        run_script(
            arguments,
            dry_run=dry_run
        )

    elapsed = time.time() - start

    if dry_run:

        print(
            f"\nPART {part.upper()} DRY RUN PASSED"
        )

    else:

        print(
            f"\nPART {part.upper()} COMPLETED"
        )

        print(
            f"Elapsed: {elapsed:.2f} seconds"
        )


# ==========================================================
# COMMAND LINE INTERFACE
# ==========================================================

def main(argv=None):

    parser = argparse.ArgumentParser(
        description=(
            "EAS SPS Physics-Informed Neural Network "
            "experiment runner"
        )
    )

    parser.add_argument(
        "--part",
        required=True,
        choices=[
            "1",
            "2",
            "3",
            "4",
            "bonus",
            "all"
        ],
        help="Select experiment part"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Check script availability and display "
            "commands without executing them"
        )
    )

    parser.add_argument(
        "--validate-only",
        action="store_true",
        help=(
            "Run final validation scripts "
            "without model training"
        )
    )

    parser.add_argument(
        "--force-grid",
        action="store_true",
        help=(
            "Force retraining of all Part 3 "
            "grid experiments"
        )
    )

    args = parser.parse_args(argv)

    print("=" * 60)
    print("EAS SPS - PINN EXPERIMENT RUNNER")
    print("Institut Teknologi Sepuluh Nopember")
    print("=" * 60)

    print("Project directory:", ROOT)
    print("Python:", sys.executable)
    print("Selected part:", args.part)
    print("Dry run:", args.dry_run)
    print("Validation only:", args.validate_only)
    print("Force grid retraining:", args.force_grid)

    if args.part == "all":

        parts = [
            "1",
            "2",
            "3",
            "4",
            "bonus"
        ]

    else:

        parts = [args.part]

    start = time.time()

    try:

        for part in parts:

            run_part(
                part,
                dry_run=args.dry_run,
                validate_only=args.validate_only,
                force_grid=args.force_grid
            )

    except subprocess.CalledProcessError as error:

        print("\nEXECUTION FAILED")

        print(
            "Return code:",
            error.returncode
        )

        print("Command:", error.cmd)

        raise SystemExit(error.returncode)

    except (
        FileNotFoundError,
        RuntimeError
    ) as error:

        print("\nERROR:", error)

        raise SystemExit(1)

    elapsed = time.time() - start

    print("\n" + "=" * 60)

    if args.dry_run:

        print("PIPELINE DRY RUN PASSED")
        print("Training performed: NO")

    elif args.validate_only:

        print("PROJECT VALIDATION COMPLETED")

    else:

        print("EXPERIMENT PIPELINE COMPLETED")

    print(
        f"Total elapsed: {elapsed:.2f} seconds"
    )

    print("=" * 60)


if __name__ == "__main__":
    main()
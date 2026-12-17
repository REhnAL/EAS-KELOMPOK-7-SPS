import sys

from eas_pinn import main


if __name__ == "__main__":

    main([
        "--part",
        "bonus",
        *sys.argv[1:]
    ])
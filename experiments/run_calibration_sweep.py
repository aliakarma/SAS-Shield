"""Deprecated entry point for the corrected calibration experiment.

The former observation-level sweep reused the same data to fit the score and calibrate
its quantile. It is intentionally unavailable. This command now delegates to the
frozen trajectory-level split-conformal runner.
"""

from run_revision_calibration import main


if __name__ == "__main__":
    main()

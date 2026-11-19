"""Compatibility entry point for the corrected frozen-plan analysis.

Historical results/analysis_v2.json is legacy evidence only. Corrected statistics
must be generated through run_frozen_analysis.py under results/precorrection_runs.
"""

from run_frozen_analysis import main


if __name__ == "__main__":
    main()


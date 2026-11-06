"""Compatibility entry point for the corrected frozen-plan analysis.

Historical results/analysis_v2.json is legacy evidence only. Corrected statistics
must be generated through run_revision_analysis.py under results/revision_v1.
"""

from run_revision_analysis import main


if __name__ == "__main__":
    main()


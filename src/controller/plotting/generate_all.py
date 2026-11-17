"""
Master script: regenerate all thesis figures in one command.
Run from any directory:  python3 /path/to/plotting/generate_all.py
"""

import sys
import os
import importlib
import traceback

# Ensure the plotting directory is on the path
PLOTTING_DIR = os.path.dirname(os.path.abspath(__file__))
if PLOTTING_DIR not in sys.path:
    sys.path.insert(0, PLOTTING_DIR)

SCRIPTS = [
    ("plot_training_curves",          "Training curves"),
    ("plot_velocity",                 "Forward velocity tracking"),
    ("plot_gait",                     "Gait contact raster and phase"),
    ("plot_forces",                   "Ground reaction forces"),
    ("plot_footholds",                "Foothold residuals"),
    ("plot_disturbance",              "Disturbance recovery"),
    ("plot_disturbance_correlation",        "Disturbance correlation: GRF, foothold, speed"),
    ("plot_forces_realized_vs_filtered",    "Realized vs. filtered GRF"),
    ("plot_ablations",                "Ablation comparisons"),
]


def main():
    ok, failed = 0, []
    for module_name, description in SCRIPTS:
        print(f"\n[{module_name}] {description}")
        try:
            mod = importlib.import_module(module_name)
            mod.run()
            ok += 1
        except Exception:
            traceback.print_exc()
            failed.append(module_name)

    print(f"\n{'='*50}")
    print(f"Done: {ok}/{len(SCRIPTS)} scripts succeeded.")
    if failed:
        print(f"Failed: {', '.join(failed)}")
    from config import FIGURES_DIR
    print(f"Figures written to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()

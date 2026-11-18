"""
Centralized configuration for thesis plot generation.
All paths are relative to the workspace root.
"""

import os
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[3]   # ula/ repo root
DATA_DIR = WORKSPACE / "data"

# Where generated figures go. Override with ULA_FIGURES_DIR; relative values
# are resolved against the repository root. The directory is gitignored and
# created by the plotting helpers when they write their first figure.
FIGURES_DIR = Path(os.environ.get("ULA_FIGURES_DIR", DATA_DIR / "figures")).expanduser()
if not FIGURES_DIR.is_absolute():
    FIGURES_DIR = WORKSPACE / FIGURES_DIR

# ── Evaluation rollout logs (100 Hz policy rate; rich per-step signals) ──────
# Clean locomotion run — commanded 3 m/s, no disturbance
LOG_CT_GAIT = DATA_DIR / "ct_gait" / "0_log.csv"
WBC_CT_GAIT = DATA_DIR / "ct_gait" / "0_wbc.csv"

# Disturbance run — commanded 1 m/s, periodic ≤50 N pushes applied
LOG_DISTURB = DATA_DIR / "disturb_50N" / "0_log.csv"
WBC_DISTURB = DATA_DIR / "disturb_50N" / "0_wbc.csv"

# ── Training progress CSVs (SB3 format) ───────────────────────────────────────
# Primary run: 815 updates, 13.35 M timesteps
TRAINING_MAIN = DATA_DIR / "tb_logs" / "20260222_125504" / "progress.csv"

# ── Ablation data ─────────────────────────────────────────────────────────────
# Parallel environment count effect (TensorBoard export: Wall time, Step, Value)
NUM_ENV_32_REW  = DATA_DIR / "num_env_effect" / "num_envs_32_ep_rew_mean_20251019_072732.csv"
NUM_ENV_128_REW = DATA_DIR / "num_env_effect" / "num_envs_128_ep_rew_mean_20251019_093209.csv"
NUM_ENV_32_LEN  = DATA_DIR / "num_env_effect" / "numenvs_32_ep_len_mean_20251019_072732.csv"
NUM_ENV_128_LEN = DATA_DIR / "num_env_effect" / "num_envs_128_ep_len_mean_20251019_093209.csv"

# n_steps effect (SB3 progress format)
N_STEPS_RUN1 = DATA_DIR / "n_steps_effect" / "20251021_165018" / "progress.csv"
N_STEPS_RUN2 = DATA_DIR / "n_steps_effect" / "20251021_190042" / "progress.csv"

# ── Robot / environment constants ─────────────────────────────────────────────
LEGS = ["FR", "FL", "HR", "HL"]           # leg order in wbc / log CSVs
POLICY_DT = 0.01                           # seconds per policy step (100 Hz)
LOW_LEVEL_DT = 0.002                       # seconds per low-level step (500 Hz)
HEALTHY_Z_MIN = 0.20
HEALTHY_Z_MAX = 0.75

# ── Action layout (24-dim) ────────────────────────────────────────────────────
# [0:3]   body velocity residuals (vx, vy, yaw_rate)
# [3:15]  per-leg GRF targets: FR[fx,fy,fz], FL[...], HR[...], HL[...]
# [15:23] per-leg swing foot residuals: FR[x,y], FL[x,y], HR[x,y], HL[x,y]
# [23]    gait phase increment

# ── Observation layout (46-dim) ───────────────────────────────────────────────
# [0]     cmd_vx
# [1:4]   vBody (body-frame linear velocity)
# [4:7]   omegaBody (body-frame angular velocity)
# [7:10]  rpy (roll, pitch, yaw)
# [10:22] joint positions  (4 legs × 3)
# [22:34] joint velocities (4 legs × 3)
# [34:38] contact state per leg (from gait scheduler)
# [38:41] FR foot position in body frame
# [41:44] FL foot position in body frame
# [44]    sin(2π·φ)  — mean swing phase
# [45]    cos(2π·φ)

# ── Plot style ────────────────────────────────────────────────────────────────
STYLE = {
    # The ablation figures are included at 0.75\textwidth in the thesis.
    # Designing them at that physical width avoids shrinking their labels.
    "figure.figsize": (4.4, 3.0),
    "font.family": "serif",
    "font.serif": ["Tinos", "Times New Roman", "Liberation Serif",
                   "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 9.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "lines.linewidth": 1.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}

# Color palette — accessible, consistent across all plots
C = {
    "fr": "#1f77b4",   # FR leg / commanded
    "fl": "#ff7f0e",   # FL leg
    "hr": "#2ca02c",   # HR leg
    "hl": "#d62728",   # HL leg
    "actual": "#1f77b4",
    "desired": "#d62728",
    "cmd": "#2ca02c",
    "alt": "#9467bd",
    "fill": "#aec7e8",
}

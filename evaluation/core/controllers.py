#!/usr/bin/env python3
"""
controllers.py — the controllers under test, and their metadata.

The study has three arms:

  kim    — MPC+WBIC          model-based baseline, host native binary, no model
  rudin  — end-to-end RL     PPO -> joint position targets, no WBIC
  ours   — hierarchical residual policy over the model-based locomotion stack

The on-disk results tag of `kim` is `wbic`: every sweep directory uses it, and
`j50.py` finds the baseline by that name. The tag is storage; the label is
presentation.

Model paths are CONTAINER-visible paths (host mount /app/...).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

# Legacy interactive fallback. Paper runs must pass --rl-model-ours explicitly:
# the current method has three training seeds and may select an earlier
# checkpoint by a declared rule, so no single registry path defines the arm.
DEFAULT_OURS_MODEL = (
    "/app/data/v1_ours_stage2/quadruped_ppo_model.zip")

# No default by design. The official Rudin recipe has three artifacts under
# /app/data/rudin_add_height/v1_seed{1,2,3}/model_500.pt; paper runs
# must select one explicitly and retain its training-seed identity.
DEFAULT_RUDIN_MODEL: Optional[str] = None


@dataclass
class Controller:
    key: str                    # "kim" | "rudin" | "ours"
    kind: str                   # "wbic" | "rl"
    tag: str                    # results dir tag: "wbic" | "rl_rudin" | "rl_ours"
    label: str                  # human label (also used by the plotter)
    model_path: Optional[str] = None


# Paper-facing labels: first author, or "Ours". Short enough for a legend, and
# a reader maps them straight onto the bibliography. The method description
# belongs in the table caption and evaluation/README.md, not the legend.
LABELS = {
    "kim": "Kim et al.",
    "rudin": "Rudin et al.",
    "ours": "Ours",
}

# msc-thesis figure wording: the thesis's own baseline/proposed terminology
# (see chapters/chapter5.tex, VISUAL_ASSET_PLAN.md) instead of the paper's
# method-named labels.
LABELS_THESIS = {
    "kim": "Baseline (WBIC+MPC)",
    "ours": "Proposed (RL-over-WBIC)",
}

# Command-line spellings of the native WBIC arm. `run.py` inspects the raw
# spec before resolving it, because whether WBIC is present decides simulator
# serialisation; `wbic` and `b` are recognised here but are not controller keys.
WBIC_SPELLINGS = frozenset({"kim", "wbic", "b"})


def is_wbic_spec(spec: str) -> bool:
    """True if any controller named in a comma-separated spec is WBIC."""
    return any(part.strip().lower() in WBIC_SPELLINGS
               for part in spec.split(",") if part.strip())


def resolve_controllers(spec: str,
                        rudin_model: Optional[str] = None,
                        ours_model: Optional[str] = None) -> List[Controller]:
    """Parse a 'kim,ours' spec into Controller objects (order preserved)."""
    out: List[Controller] = []
    for raw in [s.strip() for s in spec.split(",") if s.strip()]:
        key = raw.lower()
        if key == "kim":
            out.append(Controller("kim", "wbic", "wbic", LABELS["kim"]))
        elif key == "rudin":
            model = rudin_model or DEFAULT_RUDIN_MODEL
            if model is None:
                raise ValueError(
                    "controller 'rudin' has no single default because the paper "
                    "arm has three training seeds.\n  Pass --rl-model-rudin "
                    "/app/data/rudin_add_height/v1_seedN/model_500.pt "
                    "and preserve N in the run metadata; see "
                    "docs/ICRA_PAPER_REFERENCE.md.")
            out.append(Controller("rudin", "rl", "rl_rudin", LABELS["rudin"], model))
        elif key == "ours":
            out.append(Controller("ours", "rl", "rl_ours", LABELS["ours"],
                                  ours_model or DEFAULT_OURS_MODEL))
        else:
            raise ValueError(
                f"unknown controller {raw!r}; expected kim, rudin, or ours")
    return out

#!/usr/bin/env python3
"""
controllers.py — the controllers under test, and their metadata.

The study has THREE arms. Codenames used to track the order things were built
(`B`, `X`, `Y`, `Beta`, `Gamma...`) rather than what they are; the canonical
keys are now method-named, and the paper labels carry the citation:

  kim    — MPC+WBIC          model-based baseline, host native binary, no model
  rudin  — end-to-end RL     PPO -> joint position targets, no WBIC
  ours   — hierarchical residual policy over the model-based locomotion stack

under `analysis/icra_record/scripts/` in the old workspace keep reproducing.
The retired keys raise with a pointer to the archive rather than silently
loading a checkpoint that no longer matches the environment.

On-disk RESULTS TAGS are deliberately NOT renamed: `baselines/wbic_20260907/`
in that same analysis record and every existing sweep directory use `wbic`, and
`j50.py` locates the saved baseline by that name. The tag is storage; the label
is presentation. The analysis record itself is not in this repository: it lives
under the old workspace's `quadcontrol/evaluations/analysis` and is reached
through `ULA_EVAL_ANALYSIS` (see evaluation/README.md).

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


# Keys removed from service, with the reason shown to whoever asks for one.
# All of these predate Gamma1, which changed the shared observation and action
# dimensions (46->54, 24->25) for the whole envpool build, so
# VecNormalize.load() raises a shape mismatch on them today.
RETIRED = {
    "X": "260728_torque45_X_forceon",
    "Y": "260728_torque45_Y_forceoff",
    "Z": "260804_Z_fbw10_fz250",
    "Z2": "260804_Z2_fz70",
    "BETA": "beta",
    "BETA2": "beta2",
    "BETA3": "beta3",
    "GAMMA1": "gamma1",
}

_RETIRED_HELP = (
    "controller {key!r} is RETIRED and cannot be evaluated on this build.\n"
    "  Its checkpoint ({run}) predates Gamma1, which changed the shared\n"
    "  observation/action dims (46->54, 24->25); VecNormalize.load() will\n"
    "  raise a shape mismatch. The model is archived in the old workspace\n"
    "  at ~/quadruped_ws/envpool/data/_archive/ -- see that directory's\n"
    "  README.\n"
    "  Published numbers for it stand as historical record only and must not\n"
    "  appear in new figures. Current arms: kim, rudin, ours."
)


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

# Accepted spellings -> canonical key.
# The old codenames stay accepted because the archived record's generator
# scripts (analysis/icra_record/scripts/ in the old workspace) genuinely ran
# with them; rewriting those would falsify the record.
ALIASES = {
    "KIM": "kim",
    "RUDIN": "rudin",
    "OURS": "ours",
}

# Command-line spellings of the native WBIC arm. `run.py` inspects the raw
# spec before resolving it, because whether WBIC is present decides simulator
# serialisation; `b` is retired as a controller key but still names the WBIC
# arm in historical command lines.
WBIC_SPELLINGS = frozenset({"kim", "wbic", "b"})


def is_wbic_spec(spec: str) -> bool:
    """True if any controller named in a comma-separated spec is WBIC."""
    return any(part.strip().lower() in WBIC_SPELLINGS
               for part in spec.split(",") if part.strip())


def resolve_controllers(spec: str,
                        kim_model: Optional[str] = None,
                        rudin_model: Optional[str] = None,
                        ours_model: Optional[str] = None) -> List[Controller]:
    """Parse a 'kim,ours' spec into Controller objects (order preserved).

    Raises on retired keys with a pointer to the archive.
    """
    out: List[Controller] = []
    for raw in [s.strip() for s in spec.split(",") if s.strip()]:
        upper = raw.upper()
        if upper in RETIRED:
            raise ValueError(_RETIRED_HELP.format(key=raw, run=RETIRED[upper]))

        key = ALIASES.get(upper, raw.lower())

        if key == "kim":
            # tag stays "wbic": the saved baseline and every existing sweep
            # directory are named that, and j50.py finds them by it.
            out.append(Controller("kim", "wbic", "wbic", LABELS["kim"],
                                  kim_model))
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
                f"unknown controller {raw!r}; expected kim, rudin, or "
                "ours. Retired: " + ", ".join(sorted(RETIRED)))
    return out

#!/usr/bin/env python3
"""configscan.py — read quadcontrol's %include-flavoured TOML and the MJCF.

quadcontrol's config files are TOML except for `%include <file>` lines, which
the C++ loader (rtcore ConfigInput) splices in at that point. Later keys win
over earlier ones, so an include at the top acts as a base layer. This module
reproduces that resolution for tests and tooling; it asserts nothing.
"""

from __future__ import annotations

import ast
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional

Config = Dict[str, Dict[str, object]]


def _parse_value(text: str):
    text = text.strip()
    lowered = text.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _strip_comment(line: str) -> str:
    out, in_string = [], False
    for ch in line:
        if ch == '"':
            in_string = not in_string
        if ch == "#" and not in_string:
            break
        out.append(ch)
    return "".join(out)


def read_config(path: Path, search_dirs: Optional[List[Path]] = None) -> Config:
    """Flatten one config file (following %include) into {section: {key: value}}."""
    path = Path(path)
    dirs = [path.parent] + [Path(d) for d in (search_dirs or [])]
    config: Config = {}
    section = ""
    pending: List[str] = []

    for raw in path.read_text().splitlines():
        line = _strip_comment(raw).strip()
        if not line and not pending:
            continue

        if not pending and line.startswith("%include"):
            name = line.split(None, 1)[1].strip()
            for base in dirs:
                candidate = (base / name).resolve()
                if candidate.is_file():
                    for sec, keys in read_config(candidate, search_dirs).items():
                        config.setdefault(sec, {}).update(keys)
                    break
            else:
                raise FileNotFoundError(f"{path}: cannot resolve %include {name}")
            continue

        if not pending and line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            config.setdefault(section, {})
            continue

        pending.append(line)
        joined = " ".join(pending)
        if joined.count("[") != joined.count("]"):
            continue          # multi-line list still open
        pending = []
        if "=" not in joined:
            continue
        key, _, value = joined.partition("=")
        config.setdefault(section, {})[key.strip()] = _parse_value(value)

    return config


def mjcf_actuator_forceranges(path: Path) -> Dict[str, List[float]]:
    """{actuator joint name: [lo, hi]} for every motor that sets forcerange."""
    root = ET.parse(Path(path)).getroot()
    out: Dict[str, List[float]] = {}
    for motor in root.iter("motor"):
        joint = motor.get("joint")
        span = motor.get("forcerange")
        if joint and span:
            out[joint] = [float(v) for v in span.split()]
    return out


def mjcf_geom_frictions(path: Path) -> Dict[str, List[float]]:
    """{geom name: friction triplet} for every *named* geom that sets friction."""
    root = ET.parse(Path(path)).getroot()
    out: Dict[str, List[float]] = {}
    for geom in root.iter("geom"):
        name = geom.get("name")
        friction = geom.get("friction")
        if name and friction:
            out[name] = [float(v) for v in friction.split()]
    return out

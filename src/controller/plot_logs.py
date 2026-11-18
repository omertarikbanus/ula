#!/usr/bin/env python3
import argparse
import html
import os
import sys
import time
import webbrowser


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOG_PATH = os.path.join(SCRIPT_DIR, "data", "current", "logs.mat")
DEFAULT_OUT_PATH = os.path.join(SCRIPT_DIR, "data", "current", "plots.html")
BASE_FONT_SIZE = 10
TITLE_FONT_SIZE = 12
SUBTITLE_FONT_SIZE = 9
ROW_HEIGHT = 520
COLUMN_WIDTH = 900

if "MPLCONFIGDIR" not in os.environ:
    mpl_dir = os.path.join(SCRIPT_DIR, "data", "current", ".mplcache")
    os.makedirs(mpl_dir, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = mpl_dir

DEFAULT_FIELDS = [
    "MdlStateEstimator_p",
    "MdlWBIC_wbc_body_pos_cmd",
    "MdlWBIC_wbc_body_pos",
    "MdlWBIC_wbc_body_ori",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot rtrobot WriteML logs (logs.mat) from src/controller."
    )
    parser.add_argument(
        "-f",
        "--file",
        default=DEFAULT_LOG_PATH,
        help="Path to logs.mat (default: data/current/logs.mat).",
    )
    parser.add_argument(
        "--fields",
        default="",
        help="Comma-separated list of fields to plot.",
    )
    parser.add_argument(
        "--field",
        action="append",
        default=[],
        help="Field to plot (repeatable).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available fields and exit.",
    )
    parser.add_argument(
        "--config",
        default="",
        help="Path to a plot configuration TOML file.",
    )
    parser.add_argument(
        "--scenario",
        default="",
        help="Scenario name inside the config.",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT_PATH,
        help="Save plot to this file (default: data/current/plots.html).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not open a window (useful for headless runs).",
    )
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Write all plots into a single HTML file.",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the output HTML in a browser.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Continuously regenerate plots while the log file updates.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Seconds between live updates (default: 1.0).",
    )
    return parser.parse_args()


def _load_config(path: str):
    if not path:
        return {}
    if not os.path.exists(path):
        raise SystemExit(f"Config not found: {path}")
    try:
        import tomllib
    except Exception as exc:  # pylint: disable=broad-except
        print("Python 3.11+ is required for TOML configs.", file=sys.stderr)
        raise SystemExit(2) from exc
    with open(path, "rb") as handle:
        return tomllib.load(handle)


class AsciiLogData:
    def __init__(self, time, fields):
        self.time = time
        self._fields = fields
        self._fieldnames = ["time"] + list(fields.keys())
        self._is_ascii = True

    def __getattr__(self, name):
        if name in self._fields:
            return self._fields[name]
        raise AttributeError(name)


def _load_ascii(path: str):
    import re
    import numpy as np

    names = []
    sizes = []
    data_lines = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                if line.startswith("#time"):
                    continue
                match = re.match(r"#([^(]+)\((\d+)\)", line)
                if match:
                    names.append(match.group(1))
                    sizes.append(int(match.group(2)))
                continue
            data_lines.append(line)

    if not names:
        raise SystemExit("No variables found in ASCII log header.")

    num_vars = len(names)
    if len(data_lines) % num_vars != 0:
        raise SystemExit(
            f"ASCII log has {len(data_lines)} data lines, not divisible by {num_vars}."
        )

    num_samples = len(data_lines) // num_vars
    fields = {name: [] for name in names}
    times = []

    for idx in range(num_samples):
        base = idx * num_vars
        first_vals = [float(v) for v in data_lines[base].split()]
        first_size = sizes[0]
        if len(first_vals) < 1 + first_size:
            raise SystemExit(
                f"Line {base} has {len(first_vals)} values, expected {1 + first_size}."
            )
        times.append(first_vals[0])
        fields[names[0]].append(first_vals[1 : 1 + first_size])
        for off in range(1, num_vars):
            vals = [float(v) for v in data_lines[base + off].split()]
            size = sizes[off]
            if len(vals) < size:
                raise SystemExit(
                    f"Line {base + off} has {len(vals)} values, expected {size}."
                )
            fields[names[off]].append(vals[:size])

    for name, rows in fields.items():
        arr = np.asarray(rows, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        fields[name] = arr

    return AsciiLogData(np.asarray(times, dtype=float), fields)


def _load_mat(path: str):
    try:
        import numpy as np
        from scipy.io import loadmat
    except Exception as exc:  # pylint: disable=broad-except
        print("This script requires numpy + scipy to read MATLAB logs.", file=sys.stderr)
        print("Install with: pip install numpy scipy", file=sys.stderr)
        raise SystemExit(2) from exc

    if not os.path.exists(path):
        raise SystemExit(f"File not found: {path}")

    mat = loadmat(path, struct_as_record=False, squeeze_me=True)
    if "data" not in mat:
        raise SystemExit("No 'data' struct found in .mat file.")
    return mat["data"]


def _load_log(path: str):
    with open(path, "rb") as handle:
        start = handle.read(16)
    if start.startswith(b"#"):
        return _load_ascii(path)
    return _load_mat(path)


def _ensure_plotly():
    try:
        import plotly  # noqa: F401
    except Exception as exc:  # pylint: disable=broad-except
        print("This script requires plotly for plotting.", file=sys.stderr)
        print("Install with: pip install plotly", file=sys.stderr)
        raise SystemExit(2) from exc


def _first_struct(data):
    import numpy as np

    if isinstance(data, np.ndarray):
        if data.size == 0:
            raise SystemExit("No samples found in data.")
        return data.flat[0]
    return data


def _field_names(data):
    first = _first_struct(data)
    if hasattr(first, "_fieldnames"):
        return list(first._fieldnames)
    if hasattr(first, "dtype") and first.dtype.names:
        return list(first.dtype.names)
    raise SystemExit("Unable to determine field names in data struct.")


def _get_samples(data, name):
    import numpy as np

    if hasattr(data, "_is_ascii"):
        return [getattr(data, name)]
    if isinstance(data, np.ndarray):
        return [getattr(s, name) for s in data.flat]
    return [getattr(data, name)]


def _stack_field(data, name):
    import numpy as np

    if hasattr(data, "_is_ascii"):
        arr = getattr(data, name)
        if arr.ndim == 1:
            return arr.reshape(-1, 1)
        return arr

    samples = _get_samples(data, name)
    flat = [np.atleast_1d(np.asarray(s)).reshape(-1) for s in samples]
    size = max(a.size for a in flat)
    if any(a.size != size for a in flat):
        raise SystemExit(f"Field {name} has varying sizes across samples.")
    return np.vstack(flat)


def _list_fields(data):
    import numpy as np

    names = _field_names(data)
    print("Available fields:")
    for name in names:
        try:
            sample = _get_samples(data, name)[0]
            size = np.atleast_1d(np.asarray(sample)).size
        except Exception:
            size = "?"
        print(f"  {name} (size {size})")


def _get_time(data, names):
    import numpy as np

    if "time" in names:
        return _stack_field(data, "time").reshape(-1)
    if isinstance(data, np.ndarray):
        n_samples = data.size
    else:
        n_samples = 1
    return np.arange(n_samples, dtype=float)


def _expand_group(group, names):
    import re

    fields = []
    if "fields" in group:
        fields.extend(group["fields"])
    if "match" in group and group["match"]:
        regex = re.compile(group["match"])
        fields.extend([n for n in names if regex.search(n)])
    if "exclude" in group and group["exclude"]:
        regex = re.compile(group["exclude"])
        fields = [n for n in fields if not regex.search(n)]
    filtered = [n for n in dict.fromkeys(fields) if n in names]
    return filtered


def _safe_name(name: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")


def _is_q_field(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in ("jpos", "jvel", "jacc", "qpos", "qvel", "qacc"))


def _layout_for_field(name: str, size: int):
    if size == 12 and _is_q_field(name):
        return 3, 4, True, "q"
    if size == 4:
        return 2, 2, True, "vec4"
    if size == 3:
        return 3, 1, True, "vec3"
    return 1, 1, False, "flat"


def _component_index(layout: str, row: int, col: int) -> int:
    if layout == "q":
        return col * 3 + row
    if layout == "vec4":
        return row * 2 + col
    return row


def _component_label(layout: str, idx: int) -> str:
    if layout in ("vec3", "vec4"):
        labels = ["x", "y", "z"] if layout == "vec3" else ["w", "x", "y", "z"]
        if idx < len(labels):
            return labels[idx]
    if layout == "q":
        leg = idx // 3
        joint = idx % 3
        return f"leg {leg} joint {joint}"
    return f"idx {idx}"


def _out_path(base: str, name: str, multi: bool) -> str:
    if not base:
        return ""
    if "{name}" in base:
        path = base.format(name=_safe_name(name))
    elif not multi:
        path = base
    else:
        root, ext = os.path.splitext(base)
        if not ext:
            ext = ".png"
        path = f"{root}_{_safe_name(name)}{ext}"
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    return path


def _save_fig(fig, path: str) -> str:
    if not path:
        return ""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".html", ".htm"):
        fig.write_html(path, include_plotlyjs="cdn")
        return path
    try:
        fig.write_image(path)
        return path
    except Exception as exc:  # pylint: disable=broad-except
        html_path = os.path.splitext(path)[0] + ".html"
        fig.write_html(html_path, include_plotlyjs="cdn")
        print(
            f"Plotly image export failed ({exc}); wrote {html_path} instead.",
            file=sys.stderr,
        )
        print("Install kaleido for PNG/PDF export: pip install kaleido", file=sys.stderr)
        return html_path


def _build_group_specs(fields, data):
    layouts = []
    max_cols = 1
    total_rows = 0
    for field in fields:
        vals = _stack_field(data, field)
        size = vals.shape[1]
        nrows, ncols, split, layout = _layout_for_field(field, size)
        if not split:
            nrows, ncols = 1, 1
        layouts.append((field, size, nrows, ncols, layout, split))
        max_cols = max(max_cols, ncols)
        total_rows += nrows

    specs = []
    titles = []
    for field, size, nrows, ncols, layout, split in layouts:
        for row in range(nrows):
            row_spec = []
            for col in range(max_cols):
                if col < ncols:
                    row_spec.append({})
                    idx = _component_index(layout, row, col)
                    if split and idx < size:
                        titles.append(f"{field} { _component_label(layout, idx) }")
                    elif not split and row == 0 and col == 0:
                        titles.append(field)
                    else:
                        titles.append("")
                else:
                    row_spec.append(None)
                    titles.append("")
            specs.append(row_spec)
    return layouts, specs, titles, total_rows, max_cols


def _write_combined_html(figures, path: str, refresh_seconds: float = 0.0) -> str:
    import plotly.io as pio

    if not path:
        return ""
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    blocks = []
    for idx, (title, fig) in enumerate(figures):
        include_js = "cdn" if idx == 0 else False
        div = pio.to_html(fig, include_plotlyjs=include_js, full_html=False)
        safe_title = html.escape(title)
        blocks.append(f"<h2>{safe_title}</h2>\n{div}")

    refresh_tag = ""
    if refresh_seconds and refresh_seconds > 0:
        refresh_tag = f'<meta http-equiv="refresh" content="{refresh_seconds:.1f}">'

    doc = (
        "<!doctype html>\n<html><head><meta charset=\"utf-8\">"
        f"{refresh_tag}<title>quadcontrol plots</title></head><body>\n"
        + "\n<hr/>\n".join(blocks)
        + "\n</body></html>\n"
    )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(doc)
    return path


def _safe_vertical_spacing(rows: int, default: float = 0.02) -> float:
    if rows <= 1:
        return default
    max_spacing = 1.0 / (rows - 1) - 0.0001
    return max(0.001, min(default, max_spacing))


def _plot_group(time, data, fields, title, out_path):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    layouts, specs, titles, total_rows, max_cols = _build_group_specs(fields, data)
    height = max(420, ROW_HEIGHT * total_rows)
    width = max(1100, COLUMN_WIDTH * max_cols)
    fig = make_subplots(
        rows=total_rows,
        cols=max_cols,
        specs=specs,
        subplot_titles=titles,
        shared_xaxes=True,
        vertical_spacing=_safe_vertical_spacing(total_rows),
    )

    row_offset = 0
    for field, size, nrows, ncols, layout, split in layouts:
        vals = _stack_field(data, field)
        if split:
            for row in range(nrows):
                for col in range(ncols):
                    idx = _component_index(layout, row, col)
                    if idx >= size:
                        continue
                    fig.add_trace(
                        go.Scatter(
                            x=time,
                            y=vals[:, idx],
                            name=f"{field} { _component_label(layout, idx) }",
                            showlegend=False,
                        ),
                        row=row_offset + row + 1,
                        col=col + 1,
                    )
        else:
            for idx in range(size):
                label = field if size == 1 else f"{field}[{idx}]"
                fig.add_trace(
                    go.Scatter(x=time, y=vals[:, idx], name=label),
                    row=row_offset + 1,
                    col=1,
                )
        row_offset += nrows

    for col in range(1, max_cols + 1):
        fig.update_xaxes(title_text="time [s]", row=total_rows, col=col)

    fig.update_layout(
        title=dict(text=title, font=dict(size=TITLE_FONT_SIZE)),
        height=height,
        width=width,
        font=dict(size=BASE_FONT_SIZE),
    )
    fig.update_annotations(font_size=SUBTITLE_FONT_SIZE)
    saved = _save_fig(fig, out_path)
    return fig, saved


def _plot_overlay(time, data, fields, title, out_path):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    base_vals = _stack_field(data, fields[0])
    size = base_vals.shape[1]
    nrows, ncols, split, layout = _layout_for_field(fields[0], size)

    if not split:
        fig = make_subplots(rows=1, cols=1)
        for field in fields:
            vals = _stack_field(data, field)
            for idx in range(vals.shape[1]):
                label = field if vals.shape[1] == 1 else f"{field}[{idx}]"
                fig.add_trace(go.Scatter(x=time, y=vals[:, idx], name=label), row=1, col=1)
        fig.update_layout(
            title=dict(text=title, font=dict(size=TITLE_FONT_SIZE)),
            height=420,
            width=1100,
            font=dict(size=BASE_FONT_SIZE),
        )
        fig.update_xaxes(title_text="time [s]", row=1, col=1)
    else:
        height = max(420, ROW_HEIGHT * nrows)
        width = max(1100, COLUMN_WIDTH * ncols)
        titles = []
        specs = []
        for row in range(nrows):
            row_spec = []
            for col in range(ncols):
                idx = _component_index(layout, row, col)
                if idx >= size:
                    row_spec.append(None)
                    titles.append("")
                else:
                    row_spec.append({})
                    titles.append(_component_label(layout, idx))
            specs.append(row_spec)

        fig = make_subplots(
            rows=nrows,
            cols=ncols,
            specs=specs,
            subplot_titles=titles,
            shared_xaxes=True,
            vertical_spacing=_safe_vertical_spacing(nrows),
        )
        for field in fields:
            vals = _stack_field(data, field)
            for row in range(nrows):
                for col in range(ncols):
                    idx = _component_index(layout, row, col)
                    if idx >= size:
                        continue
                    showlegend = row == 0 and col == 0
                    fig.add_trace(
                        go.Scatter(x=time, y=vals[:, idx], name=field, showlegend=showlegend),
                        row=row + 1,
                        col=col + 1,
                    )
        for col in range(1, ncols + 1):
            fig.update_xaxes(title_text="time [s]", row=nrows, col=col)
        fig.update_layout(
            title=dict(text=title, font=dict(size=TITLE_FONT_SIZE)),
            height=height,
            width=width,
            font=dict(size=BASE_FONT_SIZE),
        )
        fig.update_annotations(font_size=SUBTITLE_FONT_SIZE)
    saved = _save_fig(fig, out_path)
    return fig, saved


def _run_once(args, open_output: bool, refresh_seconds: float) -> int:
    data = _load_log(args.file)
    names = _field_names(data)

    if args.list:
        _list_fields(data)
        return 0

    _ensure_plotly()
    time_axis = _get_time(data, names)

    if not args.config:
        default_cfg = os.path.join(SCRIPT_DIR, "plot_logs.toml")
        if os.path.exists(default_cfg):
            args.config = default_cfg
    config = _load_config(args.config) if args.config else {}
    scenarios = config.get("scenario", {})
    scenario_name = args.scenario
    if not scenario_name and scenarios:
        scenario_name = next(iter(scenarios.keys()))
    scenario = scenarios.get(scenario_name, {}) if scenario_name else {}

    fields = []
    if args.fields:
        fields.extend([f.strip() for f in args.fields.split(",") if f.strip()])
    if args.field:
        fields.extend(args.field)

    figures = []
    combined_figures = []
    saved_paths = []
    if scenario:
        groups = scenario.get("groups", [])
        overlays = scenario.get("overlays", [])

        for group in groups:
            group_fields = _expand_group(group, names)
            if not group_fields:
                continue
            title = group.get("title", "Group")
            out_path = "" if args.combined else _out_path(args.out, title, True)
            fig, saved = _plot_group(time_axis, data, group_fields, title, out_path)
            figures.append(fig)
            combined_figures.append((title, fig))
            if saved:
                saved_paths.append(saved)

        for overlay in overlays:
            overlay_fields = _expand_group(overlay, names)
            if not overlay_fields:
                continue
            title = overlay.get("title", "Overlay")
            out_path = "" if args.combined else _out_path(args.out, title, True)
            fig, saved = _plot_overlay(time_axis, data, overlay_fields, title, out_path)
            figures.append(fig)
            combined_figures.append((title, fig))
            if saved:
                saved_paths.append(saved)

    if not scenario and not fields:
        fields = [f for f in DEFAULT_FIELDS if f in names]
        if not fields:
            print("No default fields found in logs.", file=sys.stderr)
            print("Use --list to see available fields.", file=sys.stderr)
            return 1

    missing = [f for f in fields if f not in names]
    if missing:
        print(f"Missing fields: {', '.join(missing)}", file=sys.stderr)
        print("Use --list to see available fields.", file=sys.stderr)
        return 1

    if fields:
        title = "Fields"
        out_path = "" if args.combined else _out_path(args.out, title, len(fields) > 1)
        fig, saved = _plot_group(time_axis, data, fields, title, out_path)
        figures.append(fig)
        combined_figures.append((title, fig))
        if saved:
            saved_paths.append(saved)

    if args.combined:
        combined_path = args.out or DEFAULT_OUT_PATH
        saved = _write_combined_html(
            combined_figures, combined_path, refresh_seconds=refresh_seconds
        )
        if saved:
            print(f"Wrote {saved}")
            if open_output:
                webbrowser.open(f"file://{os.path.abspath(saved)}")
        return 0

    if saved_paths:
        for path in saved_paths:
            print(f"Wrote {path}")
        if open_output:
            webbrowser.open(f"file://{os.path.abspath(saved_paths[0])}")
            if len(saved_paths) > 1:
                print("Opened first plot only; use --combined to open a single file.")
    if not args.no_show:
        for fig in figures:
            fig.show()

    return 0


def main() -> int:
    args = _parse_args()
    if args.live and not args.combined:
        print("Live mode enables --combined for a single auto-refreshing page.")
        args.combined = True

    if not args.live:
        return _run_once(args, open_output=args.open, refresh_seconds=0.0)

    open_done = False
    last_mtime = None
    warned_missing = False
    refresh_seconds = max(0.5, args.interval)
    while True:
        if not os.path.exists(args.file):
            if not warned_missing:
                print(f"Waiting for log file: {args.file}")
                warned_missing = True
            time.sleep(args.interval)
            continue
        warned_missing = False
        mtime = os.path.getmtime(args.file)
        if last_mtime is None or mtime != last_mtime:
            _run_once(
                args,
                open_output=args.open and not open_done,
                refresh_seconds=refresh_seconds,
            )
            open_done = open_done or args.open
            last_mtime = mtime
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())

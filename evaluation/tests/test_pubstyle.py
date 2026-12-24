import re

from evaluation.core import pubstyle as S

_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def test_controller_style_hexes_are_well_formed():
    for key, (label, color, marker, dash) in S.CONTROLLER_STYLE.items():
        assert _HEX_RE.match(color), f"{key}: {color!r} is not #rrggbb"
        assert label and marker and dash


def test_controller_style_resolves_by_key_and_by_tag():
    by_key = S.controller_style("ours")
    by_tag = S.controller_style("rl_ours")
    assert by_key == by_tag


def test_sequential_ramp_is_monotone_light_to_dark():
    # Sequential magnitude ramps must be monotone in lightness (color-formula.md);
    # a rough luminance proxy is enough to catch an accidentally-shuffled ramp.
    def luminance(hexcolor):
        r, g, b = (int(hexcolor[i:i + 2], 16) for i in (1, 3, 5))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    lums = [luminance(h) for h in S.SEQUENTIAL_BLUE_STEPS]
    assert lums == sorted(lums, reverse=True)


def test_apply_style_embeds_truetype_fonts_in_vector_output():
    import matplotlib

    S.apply_style()
    assert matplotlib.rcParams["pdf.fonttype"] == 42
    assert matplotlib.rcParams["ps.fonttype"] == 42


def test_savefig_writes_every_requested_format(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    S.savefig(fig, tmp_path / "fig", formats=("pdf", "png"))

    assert (tmp_path / "fig.pdf").is_file()
    assert (tmp_path / "fig.png").is_file()
    assert plt.fignum_exists(fig.number) is False

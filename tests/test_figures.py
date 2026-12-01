import numpy as np
import pandas as pd
import pytest

from hmarket.analysis import figures


def _frame():
    rng = np.random.default_rng(0)
    rows = [{"x": x, "h": h, "seed": s, "m": rng.normal()}
            for x in ("s0", "s25", "s100", "s50") for h in ("a", "b") for s in range(3)]
    return pd.DataFrame(rows)


def test_bar_and_line_write_files(tmp_path):
    df = _frame()
    for fn in (figures.bar_by, figures.line_by):
        out = fn(df, "x", "h", "m", tmp_path / f"{fn.__name__}.pdf")
        assert out.exists() and out.stat().st_size > 0
        with pytest.raises(KeyError, match="nope"):
            fn(df, "x", "h", "nope", tmp_path / "bad.pdf")


def test_numeric_level_order():
    assert figures.order_levels(["s100", "s0", "s50", "s25"]) == ["s0", "s25", "s50", "s100"]
    assert figures.order_levels(["b", "a", "b"]) == ["b", "a"]


def test_star_metric_plots_buyer_types_only(tmp_path, monkeypatch):
    rows = [{"t:share": sh, "seed": s, "surplus_lever": s + 1.0, "surplus_skeptic": s * 2.0,
             "mean_purchase_surplus": 9.0} for sh in ("s0", "s50") for s in range(3)]
    p = tmp_path / "m.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    seen = {}
    real = figures.line_by

    def spy(df, x, hue, metric, out, ylabel=None):
        seen["series"] = set(df[hue])
        return real(df, x, hue, metric, out, ylabel)

    monkeypatch.setattr(figures, "line_by", spy)
    figures.main(["--metrics", str(p), "--x", "t:share", "--metric", "surplus_*",
                  "--out", str(tmp_path / "o.pdf")])
    assert seen["series"] == {"lever", "skeptic"}

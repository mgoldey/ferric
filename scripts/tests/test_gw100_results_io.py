"""results_io: NaN rows parse; concurrent writers lose no rows."""

import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gw100"))
import results_io


def _row(mol, exp, g="1.0", last="1.0"):
    cols = ["1.0", "2.0", "3.0", g, "5.0", "6.0", "7.0", last]
    return f"{mol}  {exp}  " + "  ".join(cols)


def test_row_parses_nan_variants():
    for exp in ("12.62", "NaN", "nan"):
        for last in ("1.5", "NaN", "nan"):
            m = results_io.ROW.match(_row("CCuN", exp, last=last))
            assert m, (exp, last)
            assert m.group("exp") == exp and m.group("G0W0pbe") == last
    assert not results_io.ROW.match("MAE 1 2 3")


def _writer(args):
    path, i = args
    for k in range(10):
        mol = f"m{i}_{k}"
        results_io.locked_update(
            path, lambda d, mol=mol: d["molecules"].__setitem__(mol, {"x": 1}) or True
        )


def test_concurrent_writers_lose_no_rows(tmp_path):
    p = tmp_path / "results_x.json"
    p.write_text(json.dumps({"molecules": {}, "failed": []}))
    with mp.get_context("fork").Pool(6) as pool:
        pool.map(_writer, [(p, i) for i in range(6)])
    d = json.loads(p.read_text())
    assert len(d["molecules"]) == 60
    assert not list(tmp_path.glob("*.tmp.*"))


def test_missing_file_default_and_error(tmp_path):
    p = tmp_path / "results_y.json"
    try:
        results_io.locked_update(p, lambda d: True)
        raise AssertionError("expected FileNotFoundError")
    except FileNotFoundError:
        pass
    results_io.locked_update(p, lambda d: d.update(a=1) or True, default={})
    assert json.loads(p.read_text()) == {"a": 1}

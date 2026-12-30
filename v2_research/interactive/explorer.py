"""Pack predictions from the two studies into one portable HTML document."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parent / "results"
C = HERE.parents[1] / "comparison"
RESULTS = C / "results"


def pack():
    series = {}
    params = json.loads((R / "parameters.json").read_text(encoding="utf-8"))
    original = pd.read_csv(RESULTS / "v1_parameters.csv")
    passive = pd.read_csv(RESULTS / "passive_parameters.csv")
    single = pd.read_csv(R / "single.csv").query("feedback == 1")
    paper = pd.read_csv(C / "paper_values.csv").query("question == 3 and material == 'Si'")
    for mat in ("SiC", "Si"):
        data = pd.read_csv(R / f"{mat}_spectra.csv")
        selected = data.used == 1
        axis = data.loc[selected, "wavenumber_cm"].to_numpy()
        series.setdefault("nu", data.wavenumber_cm.to_list())
        np.testing.assert_array_equal(data.wavenumber_cm, series["nu"])
        ref = pd.read_csv(RESULTS / f"{mat}_predictions.csv")
        np.testing.assert_array_equal(axis, ref.wavenumber_cm)
        series[mat] = {}
        for angle in (10, 15):
            def point(table, protocol):
                return table.loc[(table.material == mat) & (table.angle == angle) &
                                 (table.protocol == protocol), "d"].item()

            ds = dict(two=params[mat]["two"]["d"], multi=params[mat]["multi"]["d"],
                      v1=point(original, "matched"), v1_native=point(original, "native"),
                      passive=point(passive, "matched"),
                      v2_single=single.loc[(single.material == mat) & (single.angle == angle),
                                           "d_um"].item())
            if mat == "Si":
                ds["paper"] = paper.loc[paper.angle == str(angle), "d_um"].item()
            lines = {"obs": data[f"obs_{angle}"]}
            for w in (0, 100, 180):
                if w:
                    cv = pd.read_csv(R / f"{mat}_cv{w}.csv")
                    np.testing.assert_array_equal(cv.wavenumber_cm, axis)
                    lines[f"fold{w}"] = cv.fold.set_axis(data.index[selected])
                for key in ds:
                    if key in ("multi", "two"):
                        vec = cv[f"{key}{angle}"] if w else data.loc[selected, f"{key}_fit_{angle}"]
                    elif w and key in ("paper", "v1_native"):
                        continue
                    else:
                        vec = ref[f"{key}_{w}_{angle}"]
                    assert len(vec) == len(axis) and vec.notna().all()
                    lines[f"{key}_{w}"] = vec.set_axis(data.index[selected])
            packed = {k: json.loads(v.to_json(orient="values", double_precision=9))
                      for k, v in pd.DataFrame(lines).items()}
            series[mat][str(angle)] = dict(thickness=ds, lines=packed)
    return series


if __name__ == "__main__":
    body = (HERE / "explorer.tpl").read_text(encoding="utf-8")
    data = json.dumps(pack(), separators=(",", ":"), allow_nan=False)
    for filename in ("style.css", "chart.js"):
        body = body.replace("__" + filename + "__", (HERE / filename).read_text(encoding="utf-8"))
    (HERE / "explore.html").write_text(body.replace("__DATA__", data), encoding="utf-8")
    print("Built", HERE / "explore.html")

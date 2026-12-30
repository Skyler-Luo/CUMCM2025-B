"""Typeset the supplied-data report. Keep the numeric narrative in sync with the data."""
from pathlib import Path
import base64
import html
import re
import subprocess
import sys

import matplotlib as mpl
from matplotlib.mathtext import math_to_image
import io
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
mpl.rcParams.update({"mathtext.fontset": "stix", "svg.fonttype": "path", "svg.hashsalt": "ftir"})
tags = {
    "raw": "实测", "two": "双光束", "multi": "多光束", "fit": "联合拟合", "res": "实测减拟合"
}


def equation(line):
    n, latex = line[1:].split(" ", 1)
    stream = io.BytesIO()
    math_to_image("$" + latex + "$", stream, prop=mpl.font_manager.FontProperties(size=15),
                  format="svg", color="#162f44")
    data = stream.getvalue()
    width = float(re.search(rb'width="([0-9.]+)pt"', data)[1])
    url = "data:image/svg+xml;base64," + base64.b64encode(data).decode()
    num = "" if n == "-" else f"<small>({n})</small>"
    return f'<div class="eq"><img width="{width * 1.30:.0f}" alt="{html.escape(latex)}" src="{url}">{num}</div>'


def markup(body):
    rendered = []
    tab = False
    for line in body.splitlines() + [""]:
        if not line.startswith("|") and tab:
            rendered.append("</table>")
            tab = False
        if not line.strip():
            continue
        if line.startswith("|"):
            cells = line[1:].split("|")
            tag = "td" if tab else "th"
            if not tab:
                rendered.append('<table class="compact">')
                tab = True
            row_cls = ""
            if cells[0].startswith("*"):
                row_cls = ' class="key"'
                cells[0] = cells[0][1:]
            rendered.append(f"<tr{row_cls}>" + "".join(
                f"<{tag}>{t}</{tag}>" for t in cells) + "</tr>")
        elif line.startswith("="):
            rendered.append(equation(line))
        elif line.startswith("!"):
            img, legend, caption = line[1:].split("|")
            content = '<figure>'
            if legend:
                content += '<div class="legend">' + "".join(
                    f'<span><i class="{k}"></i>{tags[k]}</span>' for k in legend.split()) + '</div>'
            content += f'<img src="../../figures/{img}.png" alt="{caption}"><figcaption>{caption}</figcaption></figure>'
            rendered.append(content)
        elif line.startswith("### "):
            rendered.append(f"<h3>{line[4:]}</h3>")
        elif line.startswith("## "):
            rendered.append(f"<h2>{line[3:]}</h2>")
        elif line.startswith("# "):
            rendered.append(f"<h1>{line[2:]}</h1>")
        elif line[0] in "@>:":
            cls = {"@": "lead", ">": "notice", ":": "note"}[line[0]]
            rendered.append(f'<p class="{cls}">{line[1:]}</p>')
        elif line.startswith(("<div", "</div", "<p>")):
            rendered.append(line)
        else:
            rendered.append(f"<p>{line}</p>")
    return "\n".join(rendered)


def generate():
    stats = pd.read_csv(ROOT / "results" / "joint.csv")
    assert list(stats.loc[stats.angle == "joint", "d_um"].round(4)) == [7.3801, 7.3802, 3.4346, 3.4067], \
        "This report is a snapshot for the supplied xlsx files. Recheck numbers before printing."
    contents = (HERE / "content.txt").read_text(encoding="utf-8").strip().split("%% ")[1:]
    doc = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>碳化硅与硅外延层厚度反演 | 2025 年全国大学生数学建模竞赛 B 题</title><link href="style.css" rel="stylesheet"><body>']
    for n, page in enumerate(contents, 1):
        title, body = page.split("\n", 1)
        cls = "dense" if title.endswith("*") else ""
        doc.append(f'<article class="{cls}"><header><b>2025  /  CUMCM   B</b><span>{title.rstrip("*")}</span></header>')
        doc.append("<main>" + markup(body) + "</main>")
        doc.append(f'<footer><span>红外干涉测厚　 /　双角度联合反演</span><b>{n:02d}　/　{len(contents):02d}</b></footer></article>')
    doc.append("</body></html>")
    (HERE / "index.html").write_text("\n".join(doc), encoding="utf-8")


if __name__ == "__main__":
    generate()
    if "--html-only" not in sys.argv:
        subprocess.run(["node", str(HERE / "print.cjs")], check=True)

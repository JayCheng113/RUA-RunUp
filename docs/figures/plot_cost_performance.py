"""Build the published LIBERO figure from its source table using Python 3.10+."""

import argparse
import csv
import math
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASSETS = ROOT / ".github/assets"
HEADER = """<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="555" viewBox="0 0 1280 555" role="img" aria-labelledby="chart-title chart-desc">
<title id="chart-title">Training cost and LIBERO success across 17 models</title>
<desc id="chart-desc">RunUp-4B reached 87.15% on LIBERO in 10.69 A100 GPU-hours. The left plot compares eight models with reported training costs on a logarithmic scale. The right panel shows nine models without comparable training budgets.</desc>
<style>
text {font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums;fill:#506780;font-size:18px}
.pf-key text { font-weight:500;font-size:19px }
.pf-grid {stroke:#d4e0e9;stroke-width:1;fill:none}
.pf-grid-x {stroke:#f1f6fa;stroke-dasharray:4 4}
.pf-title {font-size:20px;font-weight:650;fill:#1a2b42}
.pf-model,.pf-value {paint-order:stroke;stroke:white;stroke-width:2px;stroke-linejoin:round;fill:#1a2b42;font-weight:620;font-size:19px}
.pf-value {font-weight:450;font-size:18px;fill:#3e5368}
.pf-ours .pf-model {font-weight:700;font-size:22px;fill:#1a5597}
.pf-ours .pf-value {font-weight:620;fill:#1a5597}
.pf-mark circle {stroke:white;stroke-width:1.8;fill:#506780}
.pf-ours circle {fill:#1a5597;stroke-width:2.2}
.pf-run circle {stroke:#193765;fill:white;stroke-width:2.4}
.pf-rule {stroke:#b0bbc6;fill:none;stroke-width:1.2}
.pf-ours .pf-rule {stroke:#1a5597}
.pf-missing circle {fill:#506780;stroke:#f1f6fa}
.pf-missing text {stroke:none;font-size:18px}
.pf-missing .pf-model {font-weight:550}
.pf-missing .pf-value {font-weight:650}
.pf-hint {fill:#1a5597;font-weight:620}
</style>
<rect width="1280" height="555" fill="#fff"/>
<g class="pf-key" transform="translate(42,35)">
<circle r="7" fill="#1a5597"/><text x="18" y="7">RunUp-4B</text>
<circle cx="198" r="7" fill="#506780"/><text x="216" y="7">Published checkpoint cost</text>
<circle cx="561" r="6.5" fill="white" stroke="#193765" stroke-width="2.5"/><text x="579" y="7">Published run budget</text>
<path d="M858 0h34" stroke="#1a5597" stroke-width="3"/><text x="905" y="7">Pareto frontier</text>
</g>
<g transform="translate(20,59)">

"""
# Label anchors in the published layout. Marker positions always follow the table.
LABELS = {
    "RunUp-4B": (117, 63, "start", 110, 76),
    "TurboRUA-SFT": (214, 260, "middle", 223, 243),
    "Datum-4B-SFT": (303, 198, "middle", 303, 181),
    "TurboRUA-RL": (389, 283, "middle", 384, 265),
    "Datum-4B-RL": (406, 132, "start", 400, 127),
    "CaPtain-4B": (560, 241, "middle", 560, 223),
    "PEAR-Go-27B": (698, 195, "middle", 707, 178),
    "PyRUA-Coder-1.0": (731, 54, "end", 739, 65),
}
RATE = {
    "A100": (1, "1"),
    "H100": (1 / 0.3155, "1/0.3155"),
    "H100-equivalent": (1 / 0.3155, "1/0.3155"),
    "B200": (2250 / 312, "2250/312"),
}


def sources():
    with (HERE / "cost_performance.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    with (ROOT / "dataset/records/training.csv").open(encoding="utf8") as f:
        hours = sum(float(r["seconds"]) for r in csv.DictReader(f)) * 8 / 3600
    if len(rows) != 17 or len({r["model"] for r in rows}) != 17:
        raise ValueError("Expected 17 unique models")
    for r in rows:
        cost = r["a100_equivalent_hours"]
        if not 0 <= float(r["success_pct"]) <= 100 or not r["score_source"]:
            raise ValueError(r)
        if not cost:
            if r["scope"] != "unavailable" or r["original_hours"]:
                raise ValueError(r)
            continue
        factor, formula = RATE[r["hardware"]]
        expected = float(r["original_hours"]) * factor
        if formula != r["factor"] or abs(expected - float(cost)) > 0.00000051 or not r["budget_source"]:
            raise ValueError(r)
        if r["model"] == "RunUp-4B" and not math.isclose(hours, expected):
            raise ValueError("Training time disagrees with the update log")
    return rows


def x(h):
    return round(52 + 740 * math.log(h / 7) / math.log(62000 / 7), 3)


def y(p):
    return round(50 + 3.8 * (100 - p), 3)


def label(u, v, t, style="pf-tick", align="start"):
    return f'<text class="{style}" text-anchor="{align}" x="{u}" y="{v}">{escape(t)}</text>'


def draw(rows):
    out = [
        HEADER,
        '<g aria-hidden="true">',
        '<rect fill="#f1f6fa" height="431" rx="8" width="425" x="810" y="9"/>',
        label(52, 27, "LIBERO success (%)", "pf-title"),
        label(834, 32, "Cost unavailable", "pf-title"),
        label(1220, 32, "9 models", align="end"),
    ]
    for p in range(20, 101, 10):
        out.extend(
            [f'<path class="pf-grid" d="M52 {y(p)}H792"/>', label(38, y(p) + 4, str(p), align="end")]
        )
    for h in (10, 30, 100, 300, 1000, 3000, 10000, 30000):
        out.extend(
            [
                f'<path class="pf-grid pf-grid-x" d="M{x(h)} 50V373"/>',
                label(x(h), 395, f"{h:,}", align="middle"),
            ]
        )
    out.extend(
        [
            '<path d="M52 50V373H792" fill="none" stroke="#b0bbc6" stroke-width="1.2"/>',
            label(
                422,
                426,
                "Training cost in A100-equivalent GPU-hours  ·  log scale",
                "pf-title",
                "middle",
            ),
            label(1022, 395, "No comparable training budget", "pf-hint", "middle"),
            label(1022, 421, "Only the vertical position encodes a score.", align="middle"),
        ]
    )
    points = sorted(
        (float(r["a100_equivalent_hours"]), -float(r["success_pct"]))
        for r in rows
        if r["a100_equivalent_hours"]
    )
    best = -1
    line = ""
    for h, negative in points:
        if -negative > best:
            best = -negative
            line += f"H{x(h)}V{y(best)}" if line else f"M{x(h)} {y(best)}"
    out.extend([f'<path d="{line}H792" fill="none" stroke="#1a5597" stroke-width="2.2"/>', "</g>"])
    unknown = iter(
        [
            (836, 59),
            (836, 90),
            (836, 119),
            (845, 148),
            (827, 177),
            (836, 206),
            (836, 235),
            (836, 318),
            (836, 351),
        ]
    )
    for r in rows:
        model = r["model"]
        score = float(r["success_pct"])
        price = r["a100_equivalent_hours"]
        own = model == "RunUp-4B"
        percent = f"{score:.2f}%"
        py = y(score)
        if price:
            tx, ty, anc, lx, ly = LABELS[model]
            h = float(price)
            px = x(h)
            kind = "ours" if own else "run" if r["scope"] == "run" else "public"
            hstr = f"≈{h:,.0f}" if h > 1000 else f"{h:g}" if h.is_integer() else f"{h:.2f}"
            value = label(tx, ty + (25 if own else 22), f"{hstr} h  ·  {percent}", "pf-value", anc)
            line = f"M{px} {py}L{lx} {ly}"
            attrs = f' data-hours="{price}"'
            desc = hstr + " A100-equivalent GPU-hours"
        else:
            px, ty = next(unknown)
            kind = "missing"
            tx, anc = 878, "start"
            value = label(1220, ty, percent, "pf-value", "end")
            line = f"M{px} {py}L862 {ty - 5}H871"
            attrs = ""
            desc = "no comparable training budget"
        title = escape(f"{model} · {percent} · {desc}")
        out.extend(
            [
                f'<g class="pf-mark pf-{kind}" data-model="{escape(model)}" data-score="{score:.2f}"{attrs}>',
                f"<title>{title}</title>",
                f'<path class="pf-rule" d="{line}"/>',
                f'<circle cx="{px}" cy="{py}" r="{7 if own else 5.4}"/>',
                label(tx, ty, model, "pf-model", anc),
                value,
                "</g>",
            ]
        )
    out.extend(
        [
            "</g>",
            label(
                640,
                539,
                "RunUp-4B counts optimizer updates. Cross-GPU conversions estimate peak BF16 throughput. Protocols differ.",
                align="middle",
            ),
            "</svg>",
        ]
    )
    return "\n".join(out) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--check", action="store_true", help="Check the SVG and both README layouts without writing"
    )
    cli.add_argument("--chromium", type=Path, help="Also export a PNG with a local Chromium executable")
    args = cli.parse_args()
    rows = sources()
    svg = draw(rows)
    dest = ASSETS / "pareto.svg"
    if args.check:
        if args.chromium or dest.read_text(encoding="utf8") != svg:
            raise SystemExit("Check mode requires an up-to-date SVG and no PNG export")
        expected = {r["model"]: (float(r["success_pct"]), r["a100_equivalent_hours"]) for r in rows}
        for name in ("overview.svg", "overview-mobile.svg", "pareto.svg"):
            nodes = [n for n in ET.parse(ASSETS / name).iter() if n.get("data-model")]
            if (
                len(nodes) != len(rows)
                or {
                    n.get("data-model"): (float(n.get("data-score")), n.get("data-hours", ""))
                    for n in nodes
                }
                != expected
            ):
                raise ValueError(name)
        return
    dest.write_text(svg, encoding="utf8")
    if args.chromium:
        with tempfile.TemporaryDirectory() as profile:
            subprocess.run(
                [
                    str(args.chromium.resolve()),
                    "--headless",
                    "--disable-gpu",
                    "--hide-scrollbars",
                    "--disable-background-networking",
                    "--no-first-run",
                    f"--user-data-dir={profile}",
                    "--window-size=1280,555",
                    "--force-device-scale-factor=2",
                    f"--screenshot={ASSETS / 'pareto.png'}",
                    dest.as_uri(),
                ],
                check=True,
                timeout=60,
            )


if __name__ == "__main__":
    main()

"""Recorded test results. Both download formats use the same rows and operating points."""
from __future__ import annotations

import csv
import io
from itertools import groupby

from app.core.store import Store


def result_rows(store: Store, kind: str | None = None) -> list[dict]:
    names = {d.id: f"{d.name} v{d.version}" for d in store.datasets()}
    rows = []
    for e in store.experiments(status="completed", types=(kind,) if kind else None):
        c, m = e.config, e.metrics
        pre = c.get("preprocessing") or {}
        protocol = c.get("base_type", e.experiment_type)
        target = c.get("test_dataset_id") if protocol == "cross_dataset" else e.dataset_id
        hybrid = e.experiment_type == "hybrid"
        # Trained transfer records have source metrics at the top level. Hybrid metrics already describe the target.
        if e.experiment_type == "cross_dataset":
            m = (m.get("cross") or {}).get("cross_dataset") or {}
        model = e.model_name
        if hybrid and c.get("supervised") and c.get("anomaly"):
            model = c["supervised"]["model"] + " + " + c["anomaly"]["model"]
        rows.append({
            "experiment_id": e.id, "type": e.experiment_type, "protocol": protocol,
            "train_dataset": names.get(e.dataset_id, e.dataset_id), "test_dataset": names.get(target, target),
            "task": pre.get("task"), "seed": e.seed, "model": model,
            "selection": pre.get("selection"), "control_id": c.get("control_id"),
            "n_features": (e.meta.get("preprocessing_report", {}).get("pipeline") or {}).get("n_selected"),
            "operating_point": m.get("headline_variant") if hybrid else "default",
            "withheld": " + ".join(c.get("withheld_categories") or pre.get("withheld_categories") or []),
            **{k: m.get(k) for k in ("f1", "precision", "recall", "fpr", "unseen_detection_rate")},
        })
    return sorted(rows, key=lambda r: (_group(r), r["withheld"], r["seed"] or 0, r["model"] or ""))


def _group(row):
    return tuple(str(row[k]) if row[k] is not None else "-" for k in
                 ("type", "train_dataset", "test_dataset", "protocol", "task", "operating_point"))


def _cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def as_csv(rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(rows[0].keys())
    for row in rows:
        writer.writerow([_cell(v) for v in row.values()])
    return buffer.getvalue().encode("utf-8-sig")


def as_pdf(rows):
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.pdfgen.canvas import Canvas

    buffer = io.BytesIO()
    width, height = landscape(A4)
    pdf = Canvas(buffer, pagesize=(width, height))
    pdf.setTitle("IDS Research Platform | Recorded test results")
    ink, muted, teal = "#12232b", "#475c63", "#0b6f7a"

    def line(x, y, text, size=9, color=ink, bold=False, right=False, limit=None):
        font = "Helvetica-Bold" if bold else "Helvetica"
        pdf.setFont(font, size)
        pdf.setFillColor(color)
        text = " ".join(str(text).split())
        if limit and pdf.stringWidth(text, font, size) > limit:
            text = text[:int(limit / size * 3)]
            while pdf.stringWidth(text + "...", font, size) > limit:
                text = text[:-1]
            text += "..."
        (pdf.drawRightString if right else pdf.drawString)(x, y, text)

    for (kind, train, target, protocol, task, rule), group in groupby(rows, key=_group):
        records = list(group)
        for start in range(0, len(records), 21):
            line(35, height - 32, "IDS Research Platform   /   Recorded test results", 11, teal, True)
            line(width - 35, height - 32, f"{len(rows)} records in export   /   Page {pdf.getPageNumber()}", 9, muted, right=True)
            label = {"ablation": "Feature ablation on the closed set", "closed_set": "Closed set", "loaco": "Leave one attack category out",
                     "cross_dataset": "Cross-dataset transfer"}.get(protocol, protocol)
            title = ("Hybrid   /   " if kind == "hybrid" else "") + label
            line(35, height - 65, title, 19, ink, True)
            line(35, height - 86, f"Train on {train}    /    Test on {target}", 10, limit=770)
            rule = "Rule-based fusion at 1% validation FPR" if rule == "rule_based@0.01" else rule
            line(35, height - 102, f"Task   {task}      /      Operating point   {rule}", 9, muted)
            for x, heading in [(36, "Run ID"), (105, "Model"), (278, "Selection (inputs)" if kind == "ablation" else "Withheld category")]:
                line(x, 465, heading, 9, teal, True)
            columns = [(464, "Seed"), (529, "F1"), (598, "Precision"), (665, "Recall"), (731, "FPR"), (805, "Unseen")]
            for x, heading in columns:
                line(x, 465, heading, 9, teal, True, True)
            for i, row in enumerate(records[start:start + 21]):
                y = 444 - 18 * i
                pdf.setStrokeColor("#d6e0e2")
                pdf.line(35, y + 13, width - 35, y + 13)
                line(36, y, row["experiment_id"][:8], 9, muted)
                line(105, y, row["model"] or "-", limit=168)
                feature = f"{row['selection']} ({row['n_features']})" if kind == "ablation" else row["withheld"]
                line(278, y, feature or "-", limit=145)
                for (x, _), k in zip(columns, ("seed", "f1", "precision", "recall", "fpr", "unseen_detection_rate")):
                    value = row[k]
                    label = "-" if value is None else str(value) if k == "seed" else f"{value:.3%}"
                    line(x, y, label, right=True)
            line(35, 48, "FPR measures benign rows flagged. Unseen measures detection on withheld categories. A dash means unavailable or inapplicable.", 9, muted)
            line(35, 33, "Run IDs are abbreviated. The CSV includes full IDs and unrounded values. Hybrid records reuse trained models.", 9, muted)
            pdf.showPage()
    pdf.save()
    return buffer.getvalue()

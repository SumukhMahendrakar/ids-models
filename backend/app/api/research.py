"""Read-only lab views and exports, also usable without local training caches."""
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response

from app.api.deps import get_store
from app.core.store import Store
from app.services.ablations import complete_blocks, contrasts, observations, summary
from app.services.benchmark import benchmark, saved
from app.services.demo import baselines
from app.services.reports import as_csv, as_pdf, result_rows

router = APIRouter(prefix="/api/research", tags=["research"])


@router.get("/hybrids")
def hybrids(db: Store = Depends(get_store)):
    rows = result_rows(db, "hybrid")
    return [{"id": r["experiment_id"], "dataset": r["train_dataset"], "target": r["test_dataset"],
             "protocol": r["protocol"], "withheld": r["withheld"], "seed": r["seed"]} for r in rows]


@router.get("/benchmark")
def comparisons(db: Store = Depends(get_store)):
    return benchmark(db)


@router.get("/ablations")
def ablations(db: Store = Depends(get_store)):
    rows = list(observations(complete_blocks(db)))
    return {"studies": summary(rows), "tests": contrasts(rows)}


@router.get("/ablations/{table}")
def ablation_csv(table: Literal["observations", "tests"], db: Store = Depends(get_store)):
    rows = list(observations(complete_blocks(db)))
    if not rows:
        raise HTTPException(404, "No matched ablations.")
    return Response(as_csv(rows if table == "observations" else contrasts(rows)), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="ablation_{table}.csv"'})


@router.get("/explanations")
def explanations(db: Store = Depends(get_store)):
    ids = {e.id for base in baselines(db).values() for e in base}
    return [item for item in saved(db, "tree_shap") if item["id"] in ids]


@router.get("/reports")
def inventory(db: Store = Depends(get_store)):
    counts = {}
    for e in db.experiments(status="completed"):
        counts[e.experiment_type] = counts.get(e.experiment_type, 0) + 1
    return counts


@router.get("/reports/{fmt}")
def export(fmt: Literal["csv", "pdf"], kind: Literal["closed_set", "loaco", "cross_dataset", "hybrid", "ablation"] | None = None,
           db: Store = Depends(get_store)):
    rows = result_rows(db, kind)
    if not rows:
        raise HTTPException(404, "No completed records for this selection.")
    body, mime = (as_csv(rows), "text/csv") if fmt == "csv" else (as_pdf(rows), "application/pdf")
    return Response(body, media_type=mime, headers={
        "Content-Disposition": f'attachment; filename="ids-results-{kind or "all"}.{fmt}"'})

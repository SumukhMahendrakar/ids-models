"""Registry completeness and multi-model budget equality tests."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import select

from app.db.models import Artifact, Experiment, Run, RunMetric
from app.db.session import create_db_engine, get_session_factory, session_scope
from app.experiments.traditional_closed_set import run_closed_set_experiment
from app.models.registry import MODEL_REGISTRY, build_model, load_search_spaces
from app.models.traditional.base import BaseDetector


def test_registry_and_search_spaces_complete() -> None:
    """Every required model builds via registry and has a search_spaces.yaml entry."""
    expected = {"logistic_regression", "random_forest", "xgboost", "lightgbm"}
    assert set(MODEL_REGISTRY.keys()) == expected

    spaces = load_search_spaces()
    assert expected.issubset(set(spaces["models"].keys()))

    for name in expected:
        model = build_model(name)
        assert isinstance(model, BaseDetector)
        assert model.model_name == name
        assert "default" in spaces["models"][name]
        assert "search_space" in spaces["models"][name]


def test_budget_equality_across_all_four_models(tmp_path: Path) -> None:
    """All 4 models share identical trial budget, subsample fraction, split_hash, and seed in DB."""
    db_url = f"sqlite:///{(tmp_path / 'budget_test.db').as_posix()}"
    result = run_closed_set_experiment(
        dataset_id="unsw_nb15",
        models=["logistic_regression", "random_forest", "xgboost", "lightgbm"],
        seed=42,
        n_trials=3,
        cv_folds=3,
        subsample_fraction=0.25,
        dry_run_rows=1000,
        artifacts_dir=tmp_path / "artifacts",
        db_url=db_url,
        experiment_name="budget_equality_test",
    )

    engine = create_db_engine(db_url)
    factory = get_session_factory(engine)
    with session_scope(factory) as session:
        exp = session.get(Experiment, result["experiment_id"])
        assert exp is not None
        assert exp.status == "completed"
        assert exp.seed == 42

        runs = list(session.scalars(select(Run).where(Run.experiment_id == exp.id)).all())
        # 3 trials + 1 final refit per model = 4 * 4 = 16 runs
        assert len(runs) == 16

        final_runs = [r for r in runs if r.hyperparameters.get("is_final") is True]
        assert len(final_runs) == 4
        assert {r.model_name for r in final_runs} == {
            "logistic_regression",
            "random_forest",
            "xgboost",
            "lightgbm",
        }
        assert len({r.hyperparameters["n_trials"] for r in final_runs}) == 1
        assert len({r.hyperparameters["subsample_fraction"] for r in final_runs}) == 1
        assert len({r.hyperparameters["split_hash"] for r in final_runs}) == 1
        assert len({r.hyperparameters["pipeline_hash"] for r in final_runs}) == 1

        # Verify all 12 trial runs stored cv_mean metrics
        trial_runs = [r for r in runs if r.hyperparameters.get("is_final") is False]
        assert len(trial_runs) == 12
        for tr in trial_runs:
            metrics = list(
                session.scalars(
                    select(RunMetric).where(RunMetric.run_id == tr.id, RunMetric.split == "cv_mean")
                ).all()
            )
            assert {m.metric_name for m in metrics} == {"pr_auc", "f1"}

        # Verify model artifacts stored on disk with SHA-256
        artifacts = list(session.scalars(select(Artifact)).all())
        assert len(artifacts) == 4
        for art in artifacts:
            assert Path(art.path).is_file()
            assert len(art.sha256) == 64

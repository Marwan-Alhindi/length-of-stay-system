"""The whole loop on the toy family: train, gate, publish, serve, swap, roll back, ingest, retrain.

The tests run in file order and build on each other, like the real life of a model.
"""
from __future__ import annotations

from datetime import timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tests.conftest import make_period

GOOD = {"dx": "D3", "sex": "F", "age": 61}


@pytest.fixture(scope="module")
def client(toy):
    from los.serving import app as app_module

    with TestClient(app_module.app) as c:
        c.app_module = app_module
        yield c


def test_first_model_is_published(toy):
    from los import db, pipeline
    from los.registry import registry

    r = pipeline.retrain("toy", as_of=2020, trigger="bootstrap")
    assert r.status == "promoted", r.summary()
    assert r.decision.bootstrap and r.decision.passed
    assert registry.status("toy") == {"family": "toy", "champion": 1, "previous": None, "challenger": None}
    assert r.evaluation["fresh"]["mae"] < r.evaluation["baselines"]["fresh"]["best_mae"]
    with db.session() as s:
        run = s.get(db.TrainingRun, r.training_run_id)
        assert run.status == "promoted" and run.dataset_id is not None
        assert s.query(db.GateResult).filter_by(training_run_id=run.id).count() == len(r.decision.checks)
    assert (toy / "reports" / "toy" / f"run_{r.training_run_id}.html").exists()


def test_retrain_on_the_same_data_is_rejected(toy):
    from los import pipeline
    from los.registry import registry

    r = pipeline.retrain("toy", as_of=2020, trigger="nothing new")
    assert r.status == "rejected"
    assert "better_on_main_metric" in r.decision.failed()
    assert registry.get_alias("toy", "champion") == 1
    assert registry.version_info("toy", r.version)["tags"]["state"] == "rejected"


def test_api_predicts_and_refuses_bad_input(client):
    assert client.get("/health").json()["models"] == {"toy": 1}
    ok = client.post("/predict/toy", json={"patient": GOOD, "encounter_id": "enc-1"})
    assert ok.status_code == 200, ok.text
    body = ok.json()
    assert body["model_version"] == 1 and body["low"] <= body["predicted_days"] <= body["high"]
    assert abs(sum(body["bucket_probabilities"].values()) - 1) < 1e-3

    bad = client.post("/predict/toy", json={"patient": {"dx": "D3", "sex": "X", "age": 500, "disposition": "home", "typo": 1}})
    assert bad.status_code == 422
    problems = " | ".join(bad.json()["detail"]["problems"])
    assert "sex" in problems and "age" in problems and "unknown field" in problems and "not known at admission" in problems

    missing = client.post("/predict/toy", json={"patient": {"dx": "D3", "sex": "F"}})
    assert missing.status_code == 422 and "age: required" in " ".join(missing.json()["detail"]["problems"])

    unseen = client.post("/predict/toy", json={"patient": {**GOOD, "dx": "NEW_CODE"}})
    assert unseen.status_code == 200 and "never seen in training" in unseen.json()["warnings"][0]

    assert client.post("/predict/nope", json={"patient": GOOD}).status_code == 404


def test_api_batch_keeps_good_rows_when_one_is_bad(client):
    r = client.post("/predict/toy/batch", json={"items": [{"patient": GOOD}, {"patient": {"dx": "D1"}}, {"patient": GOOD}]})
    body = r.json()
    assert body["count"] == 3 and body["failed"] == 1
    assert [x["success"] for x in body["results"]] == [True, False, True]


def test_outcomes_are_recorded_once(client):
    first = client.post("/outcomes", json={"encounter_id": "enc-1", "actual_days": 4})
    assert first.status_code == 200 and first.json()["actual_days"] == 4
    assert client.post("/outcomes", json={"encounter_id": "enc-1", "actual_days": 5}).status_code == 409
    assert client.post("/outcomes", json={"prediction_id": 999999, "actual_days": 5}).status_code == 404
    assert client.post("/outcomes", json={"actual_days": 5}).status_code == 422


def test_drifted_data_gets_a_new_champion_and_the_api_swaps_without_restart(toy, client):
    from los import pipeline
    from los.data import store
    from los.registry import registry

    store.write_period("toy", 2022, make_period(2022, shift=0.35))
    from los.config import get_config
    from los.worker import triggers
    reasons = triggers.check(get_config("toy"))
    assert any(r.startswith("new data") for r in reasons)

    before = client.post("/predict/toy", json={"patient": {"dx": "D9", "sex": "F", "age": 50}}).json()
    assert "never seen in training" in before["warnings"][0]
    r = pipeline.retrain("toy", trigger="; ".join(reasons))
    assert r.status == "promoted", r.summary()
    assert r.decision.champion_metrics["mae"] > r.decision.challenger_metrics["mae"]
    st = registry.status("toy")
    assert st["champion"] == r.version and st["previous"] == 1

    # the API still serves v1 until it looks at the registry again
    assert client.get("/health").json()["models"] == {"toy": 1}
    assert client.app_module.manager.refresh("toy") is True
    after = client.post("/predict/toy", json={"patient": {"dx": "D9", "sex": "F", "age": 50}}).json()
    assert after["model_version"] == r.version and after["warnings"] == []
    assert after["predicted_days"] > before["predicted_days"] + 3  # the new model knows the new long-stay code


def test_rollback_and_back(client):
    from los.registry import registry

    champion = registry.get_alias("toy", "champion")
    res = client.post("/admin/rollback", json={"family": "toy", "reason": "test"})
    assert res.status_code == 200 and res.json()["to"] == 1
    assert client.post("/predict/toy", json={"patient": GOOD}).json()["model_version"] == 1
    registry.rollback("toy", reason="undo the test rollback")
    client.app_module.manager.refresh("toy")
    assert client.get("/health").json()["models"] == {"toy": champion}


def test_admin_token_is_enforced_when_set(client, monkeypatch):
    monkeypatch.setenv("LOS_ADMIN_TOKEN", "s3cret")
    assert client.post("/admin/retrain", json={"family": "toy"}).status_code == 401
    ok = client.post("/admin/retrain", json={"family": "toy"}, headers={"X-Admin-Token": "s3cret"})
    assert ok.status_code == 200 and ok.json()["queued"] is True


def test_incoming_files_are_accepted_or_quarantined(toy):
    from los.config import get_config
    from los.data import store
    from los.worker import ingest

    cfg = get_config("toy")
    folder = toy / "data" / "incoming" / "toy"
    folder.mkdir(parents=True, exist_ok=True)
    good = make_period(2023, n=800).drop(columns=["row_id"])
    good["period"] = 2023
    good.to_csv(folder / "a_good.csv", index=False)
    bad = make_period(2024, n=300).drop(columns=["row_id"])
    bad["period"] = 2024
    bad.loc[0:9, "age"] = -5
    bad.to_csv(folder / "b_bad.csv", index=False)

    results = {r["file"]: r for r in ingest.ingest_files(cfg)}
    assert results["a_good.csv"]["status"] == "accepted" and results["a_good.csv"]["period"] == 2023
    assert results["b_bad.csv"]["status"] == "quarantined" and "age" in results["b_bad.csv"]["detail"]
    assert 2023 in store.list_periods("toy") and 2024 not in store.list_periods("toy")
    assert (toy / "data" / "quarantine" / "toy" / "b_bad.csv.reason.txt").exists()
    assert not list(folder.glob("*.csv"))


def test_matured_outcomes_become_training_rows(toy, client):
    from los import db
    from los.config import get_config
    from los.data import store
    from los.worker import ingest

    cfg = get_config("toy")
    old = (db.now() - timedelta(days=40)).isoformat()
    recent = (db.now() - timedelta(days=2)).isoformat()
    items = [{"patient": {"dx": f"D{i % 8}", "sex": "M", "age": 30 + i % 50}, "encounter_id": f"m-{i}", "admitted_at": old} for i in range(60)]
    items += [{"patient": GOOD, "encounter_id": f"young-{i}", "admitted_at": recent} for i in range(5)]
    assert client.post("/predict/toy/batch", json={"items": items}).json()["failed"] == 0
    for i in range(50):  # 50 of the 60 old stays were discharged; 10 are still in hospital
        assert client.post("/outcomes", json={"encounter_id": f"m-{i}", "actual_days": 3 + i % 4}).status_code == 200

    matured = ingest.matured_rows(cfg)
    assert len(matured) >= 60 and "young-0" not in set(matured.get("encounter_id", []))
    res = ingest.export_outcomes(cfg, min_rows=10)
    assert res["status"] == "accepted"
    stored = store.load("toy", [res["period"]])
    assert int(stored["censored"].sum()) == 10          # stay so far, marked "at least this long"
    assert stored.loc[stored["censored"] == 1, "los_days"].min() >= 39
    assert ingest.export_outcomes(cfg, min_rows=1) is None  # nothing is exported twice


def test_worker_cycle_handles_a_manual_request(toy):
    from los.worker import loop, triggers

    assert triggers.pending_requests("toy")  # queued by the admin token test
    out = loop.run_cycle("toy")
    assert "manual request" in out["reasons"]
    assert out["retrain"]["status"] in ("promoted", "rejected")
    assert not triggers.pending_requests("toy")


def test_new_champion_is_rolled_back_when_it_keeps_failing(toy):
    from los import db
    from los.registry import registry
    from los.worker import loop

    champion, previous = registry.get_alias("toy", "champion"), registry.get_alias("toy", "previous")
    with db.session() as s:  # pretend it was published a moment ago and then failed five times
        s.add(db.Promotion(family="toy", from_version=previous, to_version=champion, mode="auto", reason="test"))
        s.flush()
        for _ in range(5):
            s.add(db.ModelError(family="toy", model_version=champion, error="boom"))
    from los.config import get_config
    res = loop.watch_new_champion(get_config("toy"))
    assert res["rolled_back"] is True
    assert registry.get_alias("toy", "champion") == previous
    with db.session() as s:
        assert s.query(db.Promotion).filter_by(family="toy").order_by(db.Promotion.id.desc()).first().mode == "auto_rollback"


def test_status_page_is_written(toy):
    from los.monitoring import reports

    page = reports.write_status_page()
    text = page.read_text()
    assert "toy" in text and "Recent retrains" in text

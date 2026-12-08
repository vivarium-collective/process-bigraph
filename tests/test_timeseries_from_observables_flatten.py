"""``_load_runs`` must flatten nested ``history.state`` into dotted keys.

Regression for a charting bug: ``TimeSeriesFromObservables._load_runs`` only
flattened stored state ONE level, so a nested state like
``{"stores": {"prey": 9.1, "predator": 5.2}, "global_time": 0.1}`` produced a
single observable named ``stores`` (a dict) instead of ``stores.prey`` /
``stores.predator``. Requested dotted observables were then missing and the
default chart collapsed to ``global_time`` vs time — a flat line. This test
pins the recursive dotted-key flatten so nested-store models stay plottable.
"""

import json
import sqlite3

from process_bigraph.visualizations.timeseries_from_observables import _load_runs


def _make_runs_db(path, states):
    """Create a runs.db with the shape ``_load_runs`` reads and insert
    one history row per state dict (state stored as JSON)."""
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            "CREATE TABLE runs_meta "
            "(run_id TEXT, sim_name TEXT, params_json TEXT)"
        )
        conn.execute(
            "CREATE TABLE history "
            "(simulation_id TEXT, step INTEGER, global_time REAL, state TEXT)"
        )
        conn.execute(
            "INSERT INTO runs_meta VALUES (?, ?, ?)",
            ("run-1", "default", "{}"),
        )
        for step, state in enumerate(states):
            conn.execute(
                "INSERT INTO history VALUES (?, ?, ?, ?)",
                ("run-1", step, state.get("global_time", float(step)),
                 json.dumps(state)),
            )
        conn.commit()
    finally:
        conn.close()


def test_load_runs_flattens_nested_state_into_dotted_keys(tmp_path):
    db = tmp_path / "runs.db"
    _make_runs_db(db, [
        {"stores": {"prey": 9.1, "predator": 5.2}, "global_time": 0.1},
        {"stores": {"prey": 8.4, "predator": 5.9}, "global_time": 0.2},
    ])

    runs = _load_runs(str(db), sources=[])

    assert len(runs) == 1
    observables = runs[0]["observables"]

    # Nested leaves are flattened to dotted keys — NOT a single "stores" dict.
    assert "stores.prey" in observables
    assert "stores.predator" in observables
    assert "stores" not in observables

    assert observables["stores.prey"] == [9.1, 8.4]
    assert observables["stores.predator"] == [5.2, 5.9]

    # Top-level scalars stay top-level.
    assert observables["global_time"] == [0.1, 0.2]

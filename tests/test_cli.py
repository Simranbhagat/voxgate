import tempfile
from pathlib import Path

from typer.testing import CliRunner

from voxgate.cli import app

runner = CliRunner()


DB = Path(tempfile.mkdtemp()) / "cli.duckdb"


def test_inspect_replays_a_call():
    res = runner.invoke(app, ["inspect", "reservations.book.03", "--trial", "1"])
    assert res.exit_code == 0, res.output
    assert "CALLER said" in res.output and "SUCCESS" in res.output


def test_compare_exits_1_on_a_regression():
    res = runner.invoke(
        app, ["compare", "--trials", "3", "--cand", "endpoint_ms=120", "--db", str(DB)]
    )
    assert res.exit_code == 1, res.output
    assert "BLOCK" in res.output


def test_compare_exits_0_on_no_change():
    res = runner.invoke(app, ["compare", "--trials", "3", "--db", str(DB)])
    assert res.exit_code == 0, res.output


def test_run_saves_and_compare_by_stored_run_ids(tmp_path):
    db = str(tmp_path / "v.duckdb")
    ids = []
    for extra in ([], ["--set", "barge_in=false"]):
        res = runner.invoke(app, ["run", "--trials", "2", "--db", db, "--run-seed",
                                  str(len(ids)), *extra])  # fmt: skip
        assert res.exit_code == 0, res.output
        ids.append(res.output.split("run ")[-1].split()[0])
    res = runner.invoke(app, ["compare", "--base-run", ids[0], "--cand-run", ids[1], "--db", db,
                              "--gate", "gate.example.yaml"])  # fmt: skip
    assert res.exit_code == 1 and "barge_in_m" in res.output, res.output
    assert runner.invoke(app, ["runs", "--db", db]).exit_code == 0


def test_bad_override_is_a_clean_error():
    res = runner.invoke(app, ["run", "--trials", "1", "--set", "nope=1", "--no-save"])
    assert res.exit_code != 0 and "unknown config field" in res.output

"""The validation study and the judge baseline run end to end (tiny sizes, fake model)."""

import types

from voxgate.validate import FAULTS, render, validate

SUITE = "reservations"


def test_validate_runs_end_to_end_at_tiny_size():
    res = validate(SUITE, trials=1, fault_reps=2, null_reps=2, workers=2, out=None)
    assert set(res["faults"]) == set(FAULTS)
    for row in res["faults"].values():
        assert 0.0 <= row["voxgate"] <= 1.0
    assert set(res["false_alarm_rate"]) == {"voxgate", "naive", "iid", "text_only"}
    assert "faults caught" in render(res)


class _FakeMessages:
    def create(self, **kw):
        text = kw["messages"][0]["content"]
        return types.SimpleNamespace(
            content=[types.SimpleNamespace(type="text", text="2" if "transfer" in text else "5")],
            usage=types.SimpleNamespace(input_tokens=100, output_tokens=5),
        )


def test_judge_baseline_with_a_fake_model(tmp_path, monkeypatch):
    import pytest

    anthropic = pytest.importorskip("anthropic")

    from voxgate.validate import judge_baseline

    monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **k: types.SimpleNamespace(
        messages=_FakeMessages()))  # fmt: skip
    monkeypatch.chdir(tmp_path)
    res = judge_baseline(SUITE)
    assert set(res["detection"]) == {*FAULTS, "null"}
    assert res["usage"]["calls"] > 0 and res["cost_usd_this_run"] >= 0

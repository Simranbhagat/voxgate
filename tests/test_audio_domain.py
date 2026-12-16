"""Audio channel signal processing (FR-V2), word alignment, and domain loading."""

import math

import numpy as np
import pytest

from voxgate import audio
from voxgate.domain import load_domain
from voxgate.metrics.wer import align


@pytest.mark.parametrize("snr", [-5.0, 0.0, 5.0, 10.0, 20.0])
def test_mixer_hits_target_snr_within_0_1_db(snr):
    rng = np.random.default_rng(0)
    speech = np.sin(np.linspace(0, 2000, 16000)).astype(np.float32) * 0.3
    noise = audio.pink_noise(16000, rng)
    mixed = audio.mix_at_snr(speech, noise, snr)
    measured = 10 * math.log10(audio.power(speech) / audio.power(mixed - speech))
    assert abs(measured - snr) < 0.1


def test_mulaw_roundtrip_keeps_speech_band_and_length():
    t = np.arange(16000) / 16000
    x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    y = audio.mulaw_roundtrip(x)
    assert len(y) == len(x)
    core = slice(500, -500)
    corr = np.corrcoef(x[core], y[core])[0, 1]
    assert corr > 0.98  # a 440 Hz tone survives 8 kHz μ-law nearly intact


def test_mulaw_roundtrip_removes_content_above_4khz():
    t = np.arange(16000) / 16000
    hi = (0.5 * np.sin(2 * np.pi * 6000 * t)).astype(np.float32)
    assert audio.power(audio.mulaw_roundtrip(hi)) < 0.05 * audio.power(hi)


def test_align_pairs_substitutions_and_marks_deletions():
    ref = "march the fifteenth at three p m".split()
    assert align(ref, "march fifteenth at tree p m".split()) == [
        "march", None, "fifteenth", "at", "tree", "p", "m"]  # fmt: skip
    assert align(ref, ref) == ref
    assert align(["a"], []) == [None]


def test_domain_loading_validates_the_interface():
    assert load_domain("voxgate.domains.reservations").name == "voxgate.domains.reservations"
    with pytest.raises(ValueError, match="no DOMAIN"):
        load_domain("voxgate.stats")
    with pytest.raises(ModuleNotFoundError):
        load_domain("no_such_module_xyz")


@pytest.mark.skipif(not audio.available(), reason="needs faster-whisper and macOS say")
def test_real_audio_call_end_to_end():
    from voxgate.config import AgentConfig, Condition
    from voxgate.models import load_suite
    from voxgate.sim import run_trial

    sc = load_suite("reservations")[0]
    tr = run_trial(sc, AgentConfig(giveup_prob=0, slip_prob=0), Condition(mode="audio"),
                   trial=0, suite_seed=0, run_seed=0)  # fmt: skip
    assert tr.turns and tr.end_reason in ("completed", "escalated", "max_turns")
    assert all(isinstance(w, str) for t in tr.turns for w in t["heard"])

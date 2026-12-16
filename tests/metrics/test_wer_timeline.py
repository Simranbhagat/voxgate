from voxgate.metrics.timeline import barge_in_stop_ms, cut_in_flags, voice_to_voice_ms
from voxgate.metrics.wer import edit_distance, wer
from voxgate.sim import Event


def test_edit_distance_hand_cases():
    assert edit_distance("a b c".split(), "a b c".split()) == 0
    assert edit_distance("a b c".split(), "a x c".split()) == 1  # substitution
    assert edit_distance("a b c".split(), "a c".split()) == 1  # deletion
    assert edit_distance("a b".split(), "a b c d".split()) == 2  # insertions
    assert edit_distance([], "a".split()) == 1


def test_corpus_wer_weights_by_reference_length():
    pairs = [("a b c d".split(), "a b c d".split()), ("x y".split(), "x".split())]
    assert wer(pairs) == 1 / 6


def test_timeline_metrics():
    ev = [
        Event(1000, "user_speech_start", 0), Event(2000, "user_speech_end", 0),
        Event(2800, "agent_response_ready", 0),  # 800 ms reply
        Event(3000, "user_speech_start", 1), Event(4000, "user_speech_end", 1),
        Event(3700, "agent_response_ready", 1),  # talked over the caller
        Event(5000, "barge_in", 2), Event(5180, "agent_audio_end", 2),
    ]  # fmt: skip
    assert voice_to_voice_ms(ev) == [800]
    assert cut_in_flags(ev) == [False, True]
    assert barge_in_stop_ms(ev) == [180]

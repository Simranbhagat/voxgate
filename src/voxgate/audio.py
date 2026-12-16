"""Real-audio channel (FR-C3): caller text → speech → noise at an exact SNR → phone codec → ASR.

    TTS      macOS `say` (built in; five English accents) — cached by (voice, text)
    noise    seeded pink noise, mixed so 10·log10(P_speech / P_noise) equals the target SNR
    codec    8 kHz μ-law (G.711), i.e. what a phone call actually carries
    ASR      faster-whisper (`pip install voxgate[audio]`), default model tiny.en

What the recogniser outputs is normalised to spoken-form tokens and aligned to what the caller
said, so entity errors are real recognition errors rather than a confusion model's guesses.
"""

from __future__ import annotations

import hashlib
import math
import shutil
import subprocess
import tempfile
import wave
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

SR = 16000
CACHE = Path(".voxgate/tts")
VOICES = ["Samantha", "Daniel", "Karen", "Moira", "Rishi"]  # en_US, en_GB, en_AU, en_IE, en_IN


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    return shutil.which("say") is not None


def tts(text: str, voice: str = "Samantha", rate_wpm: float = 165) -> np.ndarray:
    """Speech for `text` as float32 in [-1, 1] at 16 kHz."""
    key = hashlib.sha256(f"{voice}|{int(rate_wpm)}|{text}".encode()).hexdigest()[:20]
    path = CACHE / f"{key}.wav"
    if not path.exists():
        if shutil.which("say") is None:
            raise RuntimeError("audio mode needs a TTS: macOS `say` was not found")
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(suffix=".wav", dir=CACHE, delete=False) as tmp:
            subprocess.run(["say", "-v", voice, "-r", str(int(rate_wpm)), "-o", tmp.name,
                            "--data-format=LEI16@16000", text], check=True, timeout=30)  # fmt: skip
            Path(tmp.name).replace(path)
    with wave.open(str(path)) as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """1/f noise by spectral shaping of white noise."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec), dtype=float)
    f[0] = 1.0
    return np.fft.irfft(spec / np.sqrt(f), n).astype(np.float32)


def power(x: np.ndarray) -> float:
    return float(np.mean(np.square(x, dtype=np.float64)))


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """speech + noise scaled so the speech-to-noise power ratio is exactly `snr_db`."""
    ps, pn = power(speech), power(noise)
    if ps == 0 or pn == 0:
        return speech.copy()
    gain = math.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return (speech + gain * noise).astype(np.float32)


def _lowpass(x: np.ndarray, cutoff: float, taps: int = 63) -> np.ndarray:
    n = np.arange(taps) - (taps - 1) / 2
    h = np.sinc(2 * cutoff * n) * np.hamming(taps)
    return np.convolve(x, h / h.sum(), mode="same").astype(np.float32)


MU = 255.0


def mulaw_roundtrip(x16k: np.ndarray) -> np.ndarray:
    """16 kHz → 8 kHz G.711 μ-law (8-bit) → back to 16 kHz: the phone-line bottleneck."""
    x8 = _lowpass(x16k, 0.25)[::2]
    x8 = np.clip(x8, -1, 1)
    enc = np.sign(x8) * np.log1p(MU * np.abs(x8)) / np.log1p(MU)
    q = np.round((enc + 1) / 2 * 255) / 255 * 2 - 1  # 8-bit quantisation
    dec = np.sign(q) * ((1 + MU) ** np.abs(q) - 1) / MU
    up = np.zeros(len(dec) * 2, dtype=np.float32)
    up[::2] = dec
    return _lowpass(up, 0.25) * 2


@lru_cache(maxsize=2)
def _model(name: str) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(name, device="cpu", compute_type="int8")


def transcribe(audio: np.ndarray, model: str = "tiny.en") -> str:
    segments, _ = _model(model).transcribe(
        audio, language="en", beam_size=1, vad_filter=False, condition_on_previous_text=False
    )
    return " ".join(s.text for s in segments).strip()


def hear_audio(
    words: list[str],
    *,
    voice: str,
    rate_wpm: float,
    snr_db: float | None,
    codec: str,
    seed: int,
    model: str = "tiny.en",
    normalize: Any = None,
    text: str | None = None,
) -> list[str]:
    """What a real recogniser hears of `words` spoken over a noisy phone line."""
    if normalize is None:
        from voxgate.domains.entities import normalize

    if not words:
        return []
    x = tts(text or " ".join(words), voice=voice, rate_wpm=rate_wpm)
    x = np.concatenate([np.zeros(SR // 5, np.float32), x, np.zeros(SR // 5, np.float32)])
    if snr_db is not None:
        x = mix_at_snr(x, pink_noise(len(x), np.random.default_rng(seed)), snr_db)
    if codec == "mulaw8k":
        x = mulaw_roundtrip(x)
    peak = float(np.max(np.abs(x))) or 1.0
    return normalize(transcribe(x / max(peak, 1.0), model=model))

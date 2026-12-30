"""Load any audio file into a mono float32 signal at config.SAMPLE_RATE.

A digital recording is just a long list of numbers: the air pressure at the
microphone, sampled SAMPLE_RATE times per second.
"""
import subprocess
from dataclasses import dataclass, field

import librosa
import numpy as np
import soundfile as sf

import config


class AudioError(Exception):
    """A problem with the input file, with a message safe to show the user."""


@dataclass
class Audio:
    y: np.ndarray
    sr: int
    original_sr: int
    duration: float
    warnings: list = field(default_factory=list)


def _read_soundfile(path):
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        data = f.read(frames=int(config.MAX_SECONDS * sr) + 1,
                      dtype="float32", always_2d=True)
    return data.mean(axis=1), sr


def _read_ffmpeg(path):
    """Fallback for formats libsndfile cannot read (m4a, aac, wma ...)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file,pipe",
           "-i", f"file:{path}", "-vn", "-ac", "1", "-ar", str(config.SAMPLE_RATE),
           "-t", str(config.MAX_SECONDS + 1), "-f", "f32le", "pipe:1"]
    out = subprocess.run(cmd, capture_output=True, check=True, timeout=180).stdout
    return np.frombuffer(out, dtype=np.float32).copy(), config.SAMPLE_RATE


def load_audio(path) -> Audio:
    path = str(path)
    try:
        y, sr = _read_soundfile(path)
    except Exception:
        try:
            y, sr = _read_ffmpeg(path)
        except Exception as exc:
            raise AudioError("Could not decode this file. It may be corrupted "
                             "or in an unsupported format.") from exc

    warnings = []
    if y.size == 0:
        raise AudioError("The file contains no audio samples.")
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, posinf=0.0, neginf=0.0)
        warnings.append("The file contained invalid samples, replaced with silence.")
    if y.size / sr > config.MAX_SECONDS:
        y = y[: int(config.MAX_SECONDS * sr)]
        warnings.append(f"Only the first {config.MAX_SECONDS / 60:.0f} minutes were analysed.")
    duration = y.size / sr
    if duration < config.MIN_SECONDS:
        raise AudioError(f"The audio is only {duration:.2f} s long; "
                         f"at least {config.MIN_SECONDS:.0f} s is needed.")

    original_sr = sr
    if sr != config.SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=config.SAMPLE_RATE)

    peak = float(np.abs(y).max())
    rms_db = 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)
    if rms_db < config.SILENCE_RMS_DB:
        raise AudioError("The file is silent (or almost silent).")
    if peak < config.LOW_VOLUME_PEAK:
        warnings.append("Very low recording volume: it was amplified, "
                        "which also amplifies background noise.")
    return Audio(y.astype(np.float32), config.SAMPLE_RATE, original_sr, duration, warnings)

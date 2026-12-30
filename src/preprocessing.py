"""Signal -> fixed-length segments -> log-Mel spectrograms.

Spectrogram: slice the signal into short overlapping windows and take the
Fourier transform of each, giving energy per frequency over time.
Mel: squash the frequency axis to match hearing (fine detail at low pitches,
coarse at high). Log (decibels): loudness is also perceived logarithmically.
"""
import librosa
import numpy as np

import config


def peak_normalize(y: np.ndarray) -> np.ndarray:
    peak = np.abs(y).max()
    return y / peak if peak > 1e-8 else y


def segment_audio(y: np.ndarray):
    """Return (segments [n, SEGMENT_SAMPLES], start times in seconds).

    A clip shorter than one segment is zero-padded. The tail of a longer clip
    is covered by one extra segment aligned to the end.
    """
    size = config.SEGMENT_SAMPLES
    hop = int(config.HOP_SECONDS * config.SAMPLE_RATE)
    if len(y) <= size:
        return np.pad(y, (0, size - len(y)))[None], np.array([0.0])
    starts = list(range(0, len(y) - size + 1, hop))
    if len(y) - (starts[-1] + size) > config.SAMPLE_RATE // 2:
        starts.append(len(y) - size)
    segments = np.stack([y[s:s + size] for s in starts])
    return segments, np.array(starts) / config.SAMPLE_RATE


def is_silent(segment: np.ndarray) -> bool:
    rms = np.sqrt(np.mean(segment ** 2))
    return 20 * np.log10(rms + 1e-12) < config.SILENCE_RMS_DB


def log_mel(segment: np.ndarray) -> np.ndarray:
    """Log-Mel spectrogram [N_MELS, N_FRAMES], scaled to [0, 1].

    Decibels are relative to the segment's own maximum, so the result does not
    depend on how loud the recording is.
    """
    mel = librosa.feature.melspectrogram(
        y=segment, sr=config.SAMPLE_RATE, n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH, n_mels=config.N_MELS)
    db = librosa.power_to_db(mel, ref=np.max, top_db=config.TOP_DB)
    db = librosa.util.fix_length(db, size=config.N_FRAMES, axis=1,
                                 constant_values=-config.TOP_DB)
    return ((db + config.TOP_DB) / config.TOP_DB).astype(np.float32)

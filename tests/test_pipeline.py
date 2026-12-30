import numpy as np
import pandas as pd
import pytest
import soundfile as sf

import config
from src import preprocessing as pp
from src.audio_loader import AudioError, load_audio

SR = config.SAMPLE_RATE


def tone(seconds, amp=0.5, sr=SR):
    return (amp * np.sin(2 * np.pi * 440 * np.arange(int(seconds * sr)) / sr)).astype(np.float32)


def write(tmp_path, y, sr=SR, name="a.wav"):
    path = tmp_path / name
    sf.write(path, y, sr)
    return path


@pytest.mark.parametrize("seconds", [1.0, 3.0, 4.0, 30.0, 31.7])
def test_segments_have_fixed_shape_and_cover_the_end(seconds):
    y = tone(seconds)
    segments, starts = pp.segment_audio(y)
    assert segments.shape == (len(starts), config.SEGMENT_SAMPLES)
    assert starts[-1] + config.SEGMENT_SECONDS >= seconds - 0.5


def test_log_mel_shape_and_range():
    mel = pp.log_mel(pp.segment_audio(tone(3))[0][0])
    assert mel.shape == (config.N_MELS, config.N_FRAMES)
    assert 0.0 <= mel.min() and mel.max() <= 1.0


def test_log_mel_ignores_volume():
    loud = pp.log_mel(tone(3, 0.8))
    quiet = pp.log_mel(tone(3, 0.08))
    assert np.allclose(loud, quiet, atol=1e-3)


def test_stereo_is_mixed_and_resampled(tmp_path):
    stereo = np.stack([tone(2, sr=44100)] * 2, axis=1)
    audio = load_audio(write(tmp_path, stereo, sr=44100))
    assert audio.y.ndim == 1 and audio.sr == SR and abs(len(audio.y) - 2 * SR) <= 1


@pytest.mark.parametrize("signal", [np.zeros(SR * 3), tone(0.3)], ids=["silent", "too short"])
def test_unusable_audio_is_rejected(tmp_path, signal):
    with pytest.raises(AudioError):
        load_audio(write(tmp_path, signal))


def test_corrupted_file_is_rejected(tmp_path):
    path = tmp_path / "broken.mp3"
    path.write_bytes(b"this is not audio" * 100)
    with pytest.raises(AudioError):
        load_audio(path)


def test_low_volume_warns(tmp_path):
    assert load_audio(write(tmp_path, tone(3, 0.01))).warnings


def test_no_track_is_in_two_splits():
    table_path = config.PROCESSED_DIR / "segments.csv"
    if not table_path.exists():
        pytest.skip("dataset not processed yet")
    table = pd.read_csv(table_path, usecols=["file", "split", "random_split"])
    for column in ("split", "random_split"):
        assert table.groupby("file")[column].nunique().max() == 1

"""Hand-designed features for the traditional ML baseline.

Each frame-level measurement is summarised by its mean and standard deviation,
so one segment becomes one short vector.

  MFCC      compact description of the spectrum's overall shape (timbre)
  centroid  "brightness": the centre of mass of the spectrum
  bandwidth spread of energy around the centroid
  rolloff   frequency below which 85% of the energy lies
  ZCR       how often the waveform crosses zero (noisiness, percussion)
  chroma    energy in each of the 12 pitch classes (harmony)
  RMS       loudness over time
"""
import librosa
import numpy as np

import config


def extract_features(segment: np.ndarray) -> dict:
    sr, n_fft, hop = config.SAMPLE_RATE, config.N_FFT, config.HOP_LENGTH
    S = np.abs(librosa.stft(segment, n_fft=n_fft, hop_length=hop))
    mel = librosa.feature.melspectrogram(S=S ** 2, sr=sr, n_mels=config.N_MELS)
    frames = {
        "mfcc": librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=config.N_MFCC),
        "centroid": librosa.feature.spectral_centroid(S=S, sr=sr),
        "bandwidth": librosa.feature.spectral_bandwidth(S=S, sr=sr),
        "rolloff": librosa.feature.spectral_rolloff(S=S, sr=sr),
        "zcr": librosa.feature.zero_crossing_rate(segment, frame_length=n_fft, hop_length=hop),
        "chroma": librosa.feature.chroma_stft(S=S ** 2, sr=sr, tuning=0.0),
        "rms": librosa.feature.rms(y=segment, frame_length=n_fft, hop_length=hop),
    }
    features = {}
    for name, values in frames.items():
        for i, row in enumerate(values):
            key = f"{name}{i}" if len(values) > 1 else name
            features[f"{key}_mean"] = float(row.mean())
            features[f"{key}_std"] = float(row.std())
    return features

"""Matplotlib figures, shared by the app and the reports (dark surface)."""
import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

import config

SURFACE, INK, MUTED, GRID, ACCENT = "#1a1a19", "#ffffff", "#c3c2b7", "#383835", "#3987e5"
BLUES = LinearSegmentedColormap.from_list("blues_dark", [SURFACE, "#104281", ACCENT, "#cde2fb"])


def _figure(width=10.0, height=2.8):
    fig = Figure(figsize=(width, height), facecolor=SURFACE, layout="constrained")
    ax = fig.subplots()
    _style(ax)
    return fig, ax


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(INK)
    for spine in ax.spines.values():
        spine.set_color(GRID)


def _colorbar(fig, image, ax, **kwargs):
    bar = fig.colorbar(image, ax=ax, **kwargs)
    bar.ax.tick_params(colors=MUTED, labelsize=8)
    bar.outline.set_edgecolor(GRID)


def waveform(y, sr):
    fig, ax = _figure(height=2.2)
    librosa.display.waveshow(y, sr=sr, ax=ax, color=ACCENT)
    ax.set(xlabel="Time (s)", ylabel="Amplitude")
    return fig


def _mel_db(y, sr):
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=config.N_FFT,
                                         hop_length=config.HOP_LENGTH, n_mels=config.N_MELS)
    return librosa.power_to_db(mel, ref=np.max, top_db=config.TOP_DB)


def mel_spectrogram(y, sr, title=None, ax=None):
    fig = None
    if ax is None:
        fig, ax = _figure(height=3.2)
    image = librosa.display.specshow(_mel_db(y, sr), sr=sr, hop_length=config.HOP_LENGTH,
                                     x_axis="time", y_axis="mel", cmap="magma", ax=ax)
    ax.set(title=title or "")
    if fig is not None:
        _colorbar(fig, image, ax, format="%+.0f dB")
        return fig
    return image


def mfcc(y, sr):
    fig, ax = _figure(height=3.0)
    values = librosa.feature.mfcc(S=_mel_db(y, sr), n_mfcc=config.N_MFCC)
    # coefficient 0 is just overall loudness and would swamp the colour scale
    values = values[1:]
    limit = float(np.percentile(np.abs(values), 99)) or 1.0
    diverging = LinearSegmentedColormap.from_list("div", ["#3987e5", "#383835", "#e66767"])
    image = ax.imshow(values, aspect="auto", origin="lower", cmap=diverging,
                      vmin=-limit, vmax=limit,
                      extent=[0, len(y) / sr, 0.5, config.N_MFCC - 0.5])
    ax.set(xlabel="Time (s)", ylabel="MFCC coefficient")
    _colorbar(fig, image, ax)
    return fig


def probability_bars(probabilities, top=5):
    order = np.argsort(probabilities)[::-1][:top]
    fig, ax = _figure(height=0.45 * top + 0.4)
    names = [config.GENRES[i] for i in order]
    values = [probabilities[i] for i in order]
    bars = ax.barh(names, values, color=ACCENT, height=0.6)
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=4, color=INK, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xticks([])
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    return fig


def segment_timeline(segment_probs, starts):
    """Genre x time heatmap: how the prediction moves through the song."""
    fig, ax = _figure(height=3.6)
    step = config.HOP_SECONDS
    # each column covers the time from its segment's start to the next one's
    edges = np.append(starts, starts[-1] + step)
    if len(starts) == 1:
        edges = np.array([starts[0], starts[0] + config.SEGMENT_SECONDS])
    image = ax.pcolormesh(edges, np.arange(len(config.GENRES) + 1) - 0.5,
                          segment_probs.T, cmap=BLUES, vmin=0, vmax=1)
    ax.set_yticks(range(len(config.GENRES)), config.GENRES)
    ax.invert_yaxis()
    ax.set_xlabel("Segment start time (s)")
    _colorbar(fig, image, ax, label=None)
    return fig


def confusion_heatmap(matrix, title=""):
    matrix = np.asarray(matrix)
    fig, ax = _figure(width=7, height=6)
    share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
    for i, j in np.argwhere(matrix > 0):
        ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=8,
                color="#0b0b0b" if share[i, j] > 0.7 else INK)
    ax.set_xticks(range(len(config.GENRES)), config.GENRES, rotation=45, ha="right")
    ax.set_yticks(range(len(config.GENRES)), config.GENRES)
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    return fig


def training_curves(history):
    fig = Figure(figsize=(10, 3.2), facecolor=SURFACE, layout="constrained")
    left, right = fig.subplots(1, 2)
    epochs = [h["epoch"] for h in history]
    series = [(left, "Loss", "train_loss", "val_loss"),
              (right, "Accuracy (per segment)", "train_accuracy_augmented",
               "val_segment_accuracy")]
    for ax, title, train_key, val_key in series:
        _style(ax)
        ax.plot(epochs, [h[train_key] for h in history], color=ACCENT, lw=2, label="train")
        ax.plot(epochs, [h[val_key] for h in history], color="#d95926", lw=2,
                label="validation")
        ax.set(title=title, xlabel="Epoch")
        ax.grid(color=GRID, lw=0.5)
        ax.legend(facecolor=SURFACE, edgecolor=GRID, labelcolor=INK)
    return fig


def genre_gallery(examples: dict):
    """examples: {genre: (y, sr)} -> one spectrogram per genre."""
    fig = Figure(figsize=(12, 13), facecolor=SURFACE, layout="constrained")
    axes = fig.subplots(5, 2).ravel()
    for ax, (genre, (y, sr)) in zip(axes, examples.items()):
        _style(ax)
        mel_spectrogram(y, sr, title=genre, ax=ax)
    return fig

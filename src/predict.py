"""Inference: file -> segments -> CNN -> aggregated genre probabilities.

CLI:  python -m src.predict path/to/song.mp3
"""
import sys
from functools import lru_cache

import librosa
import numpy as np
import torch

import config
from src import preprocessing as pp
from src.audio_loader import AudioError, load_audio
from src.cnn_model import load_checkpoint
from src.train import similarity_to_train

CHECKPOINT = config.CHECKPOINTS_DIR / "cnn_best.pt"


@lru_cache(maxsize=1)
def get_model():
    if not CHECKPOINT.exists():
        raise AudioError("No trained model found. Run: python -m src.train")
    return load_checkpoint(CHECKPOINT)


def predict_file(path) -> dict:
    model, ckpt = get_model()
    audio = load_audio(path)
    y = pp.peak_normalize(audio.y)          # same order as training
    segments, starts = pp.segment_audio(y)
    keep = np.array([not pp.is_silent(s) for s in segments])
    if not keep.any():
        raise AudioError("No audible segments found.")
    segments, starts = segments[keep], starts[keep]

    x = torch.from_numpy(np.stack([pp.log_mel(s) for s in segments])).unsqueeze(1)
    with torch.no_grad():
        chunks = [x[i:i + 64] for i in range(0, len(x), 64)]
        embeds = torch.cat([model.embed(c) for c in chunks])
        probs = (model.head(embeds) / ckpt["temperature"]).softmax(1).numpy()
        embeds = torch.nn.functional.normalize(embeds, dim=1)
        similarity = float(similarity_to_train(embeds, ckpt["ood_bank"].float()).mean())
    overall = probs.mean(axis=0)
    order = overall.argsort()[::-1]

    warnings = list(audio.warnings)
    if audio.duration < config.SEGMENT_SECONDS:
        warnings.append("Shorter than one 3 s segment: padded with silence, so less reliable.")
    flatness = float(np.median(librosa.feature.spectral_flatness(y=y)))
    if flatness > 0.2:
        warnings.append("The signal looks like noise more than music.")
    if similarity < ckpt["ood_threshold"]:
        warnings.append("This sounds unlike the training music (it may be speech, noise or a "
                        "style outside the 10 genres). The genre below is a forced choice.")
    if overall[order[0]] < 0.5:
        warnings.append("Low confidence: the model is not sure.")
    elif overall[order[0]] - overall[order[1]] < 0.15:
        warnings.append(f"Close call between {config.GENRES[order[0]]} and "
                        f"{config.GENRES[order[1]]}.")

    return {
        "genre": config.GENRES[order[0]],
        "confidence": float(overall[order[0]]),
        "top5": [(config.GENRES[i], float(overall[i])) for i in order[:5]],
        "probabilities": overall,
        "segment_probs": probs,
        "segment_starts": starts,
        "similarity": similarity,
        "warnings": warnings,
        "audio": audio,
    }


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m src.predict FILE [FILE ...]")
    for path in sys.argv[1:]:
        print(f"\n{path}")
        try:
            r = predict_file(path)
        except AudioError as exc:
            print(f"  error: {exc}")
            continue
        for genre, p in r["top5"]:
            print(f"  {genre:10s} {p:6.1%}")
        for w in r["warnings"]:
            print(f"  ! {w}")


if __name__ == "__main__":
    main()

"""Metrics shared by both models. A "track" score averages its segments."""
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

import config


def aggregate_by_track(probs: np.ndarray, files: np.ndarray, labels: np.ndarray):
    names = np.unique(files)
    track_probs = np.stack([probs[files == f].mean(axis=0) for f in names])
    track_labels = np.array([labels[files == f][0] for f in names])
    return track_probs, track_labels, names


def evaluate(probs, files, labels) -> dict:
    track_probs, track_labels, names = aggregate_by_track(probs, files, labels)
    pred = track_probs.argmax(axis=1)
    ids = list(range(len(config.GENRES)))
    report = classification_report(track_labels, pred, labels=ids, output_dict=True,
                                   target_names=config.GENRES, zero_division=0)
    return {
        "segment_accuracy": float(accuracy_score(labels, probs.argmax(axis=1))),
        "track_accuracy": float(accuracy_score(track_labels, pred)),
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "per_genre": {g: report[g] for g in config.GENRES},
        "confusion_matrix": confusion_matrix(track_labels, pred, labels=ids).tolist(),
        "predictions": [{"file": str(f), "true": config.GENRES[t], "pred": config.GENRES[p],
                         "confidence": float(track_probs[i].max())}
                        for i, (f, t, p) in enumerate(zip(names, track_labels, pred))],
    }

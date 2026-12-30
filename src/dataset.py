"""Inspect GTZAN, define the splits, and cache features.

Run:  python -m src.dataset

Data leakage is the main trap here. Segments of one track sound nearly the
same, so every segment inherits the split of its TRACK. We also use the
fault-filtered split (Kereliuk & Sturm), which removes faulty/repeated tracks
and keeps an artist's songs from straddling splits.
"""
import hashlib

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

import config
from src import preprocessing as pp
from src.feature_extraction import extract_features
from src.utils import save_json

SPLIT_FILES = {"train": "train_filtered.txt", "val": "valid_filtered.txt",
               "test": "test_filtered.txt"}


def inspect_tracks() -> pd.DataFrame:
    """One row per file: genre, duration, sample rate, checksum, readability."""
    rows = []
    for path in sorted(config.GTZAN_DIR.rglob("*.wav")):
        if path.name.startswith("._"):
            continue
        row = {"file": f"{path.parent.name}/{path.name}", "genre": path.parent.name,
               "path": str(path), "readable": True, "duration": 0.0, "sr": 0,
               "md5": hashlib.md5(path.read_bytes()).hexdigest()}
        try:
            data, sr = sf.read(path, dtype="float32", always_2d=True)
            row.update(duration=len(data) / sr, sr=sr)
        except Exception:
            row["readable"] = False
        rows.append(row)
    return pd.DataFrame(rows)


def assign_splits(tracks: pd.DataFrame) -> pd.DataFrame:
    split_of = {}
    for split, filename in SPLIT_FILES.items():
        for line in (config.SPLITS_DIR / filename).read_text().split():
            split_of[line] = split
    tracks["split"] = tracks["file"].map(split_of).fillna("unused")

    # A second, naive split (random by track, all readable files) to measure
    # how much duplicates and shared artists inflate the score.
    ok = tracks[tracks.readable]
    train, rest = train_test_split(ok.index, test_size=0.3, stratify=ok.genre,
                                   random_state=config.SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=ok.genre[rest],
                                 random_state=config.SEED)
    tracks["random_split"] = "unused"
    for name, index in (("train", train), ("val", val), ("test", test)):
        tracks.loc[index, "random_split"] = name
    return tracks


def process_track(path: str):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == config.SAMPLE_RATE, f"{path}: unexpected sample rate {sr}"
    y = pp.peak_normalize(y.mean(axis=1))
    segments, _ = pp.segment_audio(y)
    segments = [s for s in segments if not pp.is_silent(s)]
    mels = np.stack([pp.log_mel(s) for s in segments]).astype(np.float16)
    feats = [extract_features(s) for s in segments]
    return mels, feats


def fingerprint(mels: np.ndarray) -> np.ndarray:
    """Coarse per-track summary used to flag near-identical recordings."""
    v = np.concatenate([mels.mean(axis=(0, 2)), mels.std(axis=(0, 2)),
                        mels.mean(axis=1).ravel()[:2000]]).astype(np.float32)
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-8)


def main() -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    tracks = assign_splits(inspect_tracks())
    if tracks.empty:
        raise SystemExit(f"No .wav files under {config.GTZAN_DIR}")

    ok = tracks[tracks.readable].reset_index(drop=True)
    print(f"Processing {len(ok)} readable tracks ...", flush=True)
    results = Parallel(n_jobs=3, verbose=5)(delayed(process_track)(p) for p in ok.path)

    mels = np.concatenate([m for m, _ in results])
    np.save(config.PROCESSED_DIR / "mels.npy", mels)
    rows = []
    for (_, track), (_, feats) in zip(ok.iterrows(), results):
        for i, f in enumerate(feats):
            rows.append({"file": track.file, "genre": track.genre, "split": track.split,
                         "random_split": track.random_split, "segment": i, **f})
    pd.DataFrame(rows).to_csv(config.PROCESSED_DIR / "segments.csv", index=False)
    tracks.drop(columns="path").to_csv(config.PROCESSED_DIR / "tracks.csv", index=False)

    # Duplicate report: exact (same bytes) and near (very similar fingerprint).
    exact = [g.file.tolist() for _, g in ok.groupby("md5") if len(g) > 1]
    prints = np.stack([fingerprint(m.astype(np.float32)) for m, _ in results])
    sim = prints @ prints.T
    near = [(ok.file[i], ok.file[j], round(float(sim[i, j]), 4), ok.split[i], ok.split[j])
            for i, j in zip(*np.where(np.triu(sim, 1) > 0.995))]
    crossing = [p for p in near if p[3] != p[4] and "unused" not in p[3:]]

    report = {
        "files_per_genre": tracks.genre.value_counts().sort_index().to_dict(),
        "unreadable_files": tracks[~tracks.readable].file.tolist(),
        "sample_rates": sorted(int(s) for s in ok.sr.unique()),
        "duration_seconds": {"min": float(ok.duration.min()), "max": float(ok.duration.max()),
                             "mean": float(ok.duration.mean())},
        "split_tracks": tracks.split.value_counts().to_dict(),
        "split_tracks_per_genre": pd.crosstab(tracks.genre, tracks.split).to_dict(),
        "exact_duplicate_groups": exact,
        "near_duplicate_pairs": near,
        "near_duplicates_crossing_filtered_splits": crossing,
        "total_segments": int(len(mels)),
    }
    save_json(report, config.REPORTS_DIR / "dataset_report.json")
    for key in ("files_per_genre", "unreadable_files", "sample_rates", "duration_seconds",
                "split_tracks", "total_segments"):
        print(key, "=", report[key])
    print("exact duplicate groups:", len(exact), "| near-duplicate pairs:", len(near),
          "| crossing filtered splits:", len(crossing))


if __name__ == "__main__":
    main()

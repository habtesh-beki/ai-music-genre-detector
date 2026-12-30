"""Write the report figures to reports/.  Run:  python -m src.make_figures"""
import librosa

import config
from src import visualization as viz
from src.utils import load_json


def save(fig, name):
    fig.savefig(config.REPORTS_DIR / name, dpi=120, facecolor=fig.get_facecolor())
    print("wrote", name)


def main():
    train = (config.SPLITS_DIR / "train_filtered.txt").read_text().split()
    examples = {}
    for genre in config.GENRES:
        path = config.GTZAN_DIR / "genres" / next(f for f in train if f.startswith(genre))
        examples[genre] = librosa.load(path, sr=config.SAMPLE_RATE, duration=10)
    save(viz.genre_gallery(examples), "spectrograms_by_genre.png")
    y, sr = examples["rock"]
    save(viz.waveform(y, sr), "example_waveform.png")
    save(viz.mfcc(y, sr), "example_mfcc.png")

    for name in ("baseline", "cnn"):
        path = config.REPORTS_DIR / f"{name}_metrics.json"
        if not path.exists():
            continue
        metrics = load_json(path)
        test = metrics["test"]
        save(viz.confusion_heatmap(test["confusion_matrix"], f"{name}: test tracks"),
             f"confusion_{name}.png")
        if "history" in metrics:
            save(viz.training_curves(metrics["history"]), "training_curves.png")


if __name__ == "__main__":
    main()

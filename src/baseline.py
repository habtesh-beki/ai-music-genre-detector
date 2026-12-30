"""Model A: traditional ML on hand-designed features.

Run:  python -m src.baseline

The best model is chosen on VALIDATION tracks. Test tracks are scored once,
afterwards. The same models are also run on a naive random split to show how
much leakage flatters the numbers.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

import config
from src.evaluate import evaluate
from src.utils import save_json, set_seed

META = ["file", "genre", "split", "random_split", "segment"]


def candidates():
    yield "random_forest", RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, n_jobs=3, random_state=config.SEED)
    for c in (1, 3, 10):
        yield f"svm_C{c}", make_pipeline(StandardScaler(), SVC(
            C=c, probability=True, random_state=config.SEED))
    for depth in (3, 5):
        yield f"xgboost_depth{depth}", XGBClassifier(
            n_estimators=200, max_depth=depth, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, n_jobs=3, random_state=config.SEED)


def run(table: pd.DataFrame, split_column: str):
    X = table.drop(columns=META).to_numpy(np.float32)
    y = table.genre.map(config.GENRES.index).to_numpy()
    part = {s: (table[split_column] == s).to_numpy() for s in ("train", "val", "test")}
    results, models = {}, {}
    for name, model in candidates():
        model.fit(X[part["train"]], y[part["train"]])
        scores = {}
        for s in ("train", "val"):
            r = evaluate(model.predict_proba(X[part[s]]),
                         table.file.to_numpy()[part[s]], y[part[s]])
            scores[s] = {k: r[k] for k in ("segment_accuracy", "track_accuracy", "macro_f1")}
        results[name] = scores
        models[name] = model
        print(f"[{split_column}] {name:16s} train {scores['train']['track_accuracy']:.3f}"
              f"  val {scores['val']['track_accuracy']:.3f}", flush=True)
    best = max(results, key=lambda n: (results[n]["val"]["track_accuracy"],
                                       results[n]["val"]["macro_f1"]))
    test = evaluate(models[best].predict_proba(X[part["test"]]),
                    table.file.to_numpy()[part["test"]], y[part["test"]])
    print(f"[{split_column}] best on validation: {best} -> test {test['track_accuracy']:.3f}")
    return {"candidates": results, "best": best, "test": test}, models[best]


def main():
    set_seed(config.SEED)
    table = pd.read_csv(config.PROCESSED_DIR / "segments.csv")
    filtered, model = run(table, "split")
    naive, _ = run(table, "random_split")
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": [c for c in table.columns if c not in META]},
                config.MODELS_DIR / "baseline.joblib")
    save_json({**filtered, "random_split_comparison": {
        "best": naive["best"], "test_track_accuracy": naive["test"]["track_accuracy"]}},
        config.REPORTS_DIR / "baseline_metrics.json")


if __name__ == "__main__":
    main()

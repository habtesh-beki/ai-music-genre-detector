"""Streamlit UI.  Run:  streamlit run app.py"""
import hashlib
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

import config
from src import visualization as viz
from src.audio_loader import AudioError
from src.predict import CHECKPOINT, predict_file
from src.utils import load_json

ICONS = {"blues": "🎷", "classical": "🎻", "country": "🤠", "disco": "🪩", "hiphop": "🎤",
         "jazz": "🎺", "metal": "🤘", "pop": "⭐", "reggae": "🌴", "rock": "🎸"}
UPLOAD_TYPES = ["wav", "mp3", "flac", "ogg", "m4a", "aac", "wma", "aiff", "opus"]

st.set_page_config(page_title="AI Music Genre Detector", page_icon="🎧", layout="wide")
st.markdown("""<style>
.hero{font-size:2.8rem;font-weight:800;line-height:1.1;
  background:linear-gradient(90deg,#3987e5,#9085e9,#d55181);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent}
.card{border:1px solid #383835;border-radius:18px;padding:22px;text-align:center;
  background:linear-gradient(160deg,#1d2a3d,#1a1a19)}
.card .icon{font-size:3.4rem}
.card .genre{font-size:2.6rem;font-weight:800;color:#fff;text-transform:uppercase}
.card .conf{color:#c3c2b7;font-size:1.05rem}
</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=3)
def analyse(data: bytes, suffix: str, model_version: float):
    """Cached on the file contents; model_version drops stale results after retraining."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(data)
        return predict_file(path)


def report(name):
    path = config.REPORTS_DIR / name
    return load_json(path) if path.exists() else None


def detector_tab():
    upload = st.file_uploader("Drop a song here", type=UPLOAD_TYPES)
    if upload is None:
        st.info("Upload a WAV, MP3, FLAC, OGG or M4A file. Everything runs on this computer.")
        return None
    data = upload.getvalue()
    if not CHECKPOINT.exists():
        st.error("No trained model yet. Run `python -m src.train` first.")
        return None
    try:
        with st.spinner("Listening..."):
            result = analyse(data, Path(upload.name).suffix.lower(), CHECKPOINT.stat().st_mtime)
    except AudioError as exc:
        st.error(str(exc))
        return None
    audio = result["audio"]
    # play the decoded signal, so formats the browser cannot decode still work
    st.audio(audio.y, sample_rate=audio.sr)

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown(
            f"<div class='card'><div class='icon'>{ICONS[result['genre']]}</div>"
            f"<div class='genre'>{result['genre']}</div>"
            f"<div class='conf'>model confidence {result['confidence']:.0%}</div></div>",
            unsafe_allow_html=True)
    with right:
        st.subheader("Top 5 genres")
        st.pyplot(viz.probability_bars(result["probabilities"]))
    for warning in result["warnings"]:
        st.warning(warning)
    st.caption("Confidence is the model's calibrated estimate, not a guarantee. "
               "It can only answer with one of its 10 genres.")
    st.subheader("Waveform")
    st.pyplot(viz.waveform(audio.y, audio.sr))
    st.subheader("Mel spectrogram")
    st.pyplot(viz.mel_spectrogram(audio.y[: audio.sr * 60], audio.sr))
    if audio.duration > 60:
        st.caption("First 60 seconds shown.")
    return result


def analysis_tab(result):
    if result is None:
        st.info("Upload a song on the Detector tab first.")
        return
    audio = result["audio"]
    starts, probs = result["segment_starts"], result["segment_probs"]
    st.subheader("Genre through the song")
    st.pyplot(viz.segment_timeline(probs, starts))
    st.subheader("Segment-level predictions")
    st.dataframe(pd.DataFrame({
        "start (s)": starts.round(1),
        "end (s)": (starts + config.SEGMENT_SECONDS).clip(max=audio.duration).round(1),
        "genre": [config.GENRES[i] for i in probs.argmax(1)],
        "confidence": probs.max(1),
    }), hide_index=True, width="stretch", column_config={
        "confidence": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0,
                                                      format="%.2f")})
    st.subheader("Probability distribution (all genres)")
    st.pyplot(viz.probability_bars(result["probabilities"], top=len(config.GENRES)))
    longest = max(int(audio.duration) - 10, 0)
    begin = st.slider("Zoom: 10-second window starting at (s)", 0, longest, 0) if longest else 0
    window = audio.y[begin * audio.sr:(begin + 10) * audio.sr]
    st.subheader("Mel spectrogram")
    st.pyplot(viz.mel_spectrogram(window, audio.sr))
    st.subheader("MFCC features")
    st.pyplot(viz.mfcc(window, audio.sr))


def model_tab():
    cnn, base = report("cnn_metrics.json"), report("baseline_metrics.json")
    data = report("dataset_report.json")
    if cnn is None:
        st.info("No evaluation results yet.")
        return
    test = cnn["test"]
    cols = st.columns(4)
    cols[0].metric("Test accuracy (per song)", f"{test['track_accuracy']:.1%}")
    cols[1].metric("Macro F1", f"{test['macro_f1']:.2f}")
    cols[2].metric("Genres", len(config.GENRES))
    cols[3].metric("Parameters", f"{cnn['parameters'] / 1000:.0f}k")

    st.subheader("Architecture")
    channels = cnn["params"]["channels"]
    st.markdown(
        f"Log-Mel spectrogram ({config.N_MELS} × {config.N_FRAMES}, "
        f"{config.SEGMENT_SECONDS:.0f} s) → {len(channels)} × [3×3 convolution, batch norm, "
        f"ReLU, max pool] with {', '.join(map(str, channels))} filters → average over "
        "frequency, mean + max over time → dropout → 128 units → 10-way softmax. "
        "Song probability = mean of its segment probabilities.")
    st.subheader("Dataset")
    st.markdown("GTZAN with the fault-filtered split"
                + (f": {data['split_tracks']['train']} train, {data['split_tracks']['val']} "
                   f"validation, {data['split_tracks']['test']} test songs." if data else "."))

    st.subheader("Accuracy by split")
    rows = [{"model": "CNN", **{s: cnn[s]["track_accuracy"] for s in ("train", "val", "test")},
             "test macro F1": test["macro_f1"]}]
    if base:
        best = base["candidates"][base["best"]]
        rows.append({"model": f"Baseline ({base['best']})",
                     "train": best["train"]["track_accuracy"],
                     "val": best["val"]["track_accuracy"],
                     "test": base["test"]["track_accuracy"],
                     "test macro F1": base["test"]["macro_f1"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    st.subheader("Per-genre results (test songs)")
    st.dataframe(pd.DataFrame(test["per_genre"]).T[["precision", "recall", "f1-score", "support"]]
                 .round(2))
    left, right = st.columns(2)
    left.pyplot(viz.confusion_heatmap(test["confusion_matrix"], "CNN"))
    if base:
        right.pyplot(viz.confusion_heatmap(base["test"]["confusion_matrix"], "Baseline"))
    st.subheader("Training history")
    st.pyplot(viz.training_curves(cnn["history"]))

    st.subheader("Examples from the test set")
    preds = pd.DataFrame(test["predictions"]).sort_values("confidence", ascending=False)
    correct, wrong = st.columns(2)
    correct.markdown("**Correct**")
    correct.dataframe(preds[preds.true == preds.pred].head(8), hide_index=True)
    wrong.markdown("**Incorrect (most confident first)**")
    wrong.dataframe(preds[preds.true != preds.pred].head(8), hide_index=True)

    st.subheader("Known limitations")
    st.markdown("""
- Small, old (pre-2001), mostly Western dataset with some wrong labels and distorted clips.
- Only 10 genres; anything else is forced into one of them.
- Speech and noise detection is a rough heuristic and can miss.
- Genre boundaries are subjective: rock, country, pop and disco overlap heavily.
""")


st.markdown("<div class='hero'>AI Music Genre Detector</div>", unsafe_allow_html=True)
st.caption("A CNN trained from scratch on spectrograms · runs locally")
detector, analysis, model = st.tabs(["🎧 Detector", "🔬 Audio analysis", "🧠 Model"])
with detector:
    current = detector_tab()
with analysis:
    analysis_tab(current)
with model:
    model_tab()

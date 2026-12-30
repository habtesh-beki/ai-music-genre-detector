# AI Music Genre Detector

Upload a song and a CNN trained on log-Mel spectrograms predicts its genre.
Everything runs locally; no external recognition API is used.

> **Status: work in progress.** The pipeline and app are written, but the models
> have not been trained or evaluated yet, so there are no accuracy results.

## Genres

blues, classical, country, disco, hip-hop, jazz, metal, pop, reggae, rock

## Setup

Python 3.11 and `ffmpeg` (for M4A/AAC and similar) are required.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt        # CPU build of PyTorch
```

## Run

```bash
python -m src.download_data            # GTZAN (1.2 GB) and split lists
python -m src.dataset                  # inspect data, cache features
python -m src.baseline                 # Random Forest, SVM, XGBoost
python -m src.train --experiments      # compare CNN settings on validation data
python -m src.train                    # train, calibrate, evaluate the CNN
python -m src.make_figures             # plots in reports/
streamlit run app.py
```

## Approach

- Audio is converted to mono at 22,050 Hz and cut into 3 s segments with 50% overlap.
- **Baseline:** MFCC, chroma, spectral, zero-crossing and energy statistics.
- **CNN:** convolution, batch norm, ReLU and max-pool blocks, then a dense head.
  A song's probabilities are the average over its segments.
- **No leakage:** every segment stays in its track's split, using the
  fault-filtered split by
  [Kereliuk and Sturm](https://github.com/coreyker/dnn-mgr/tree/master/gtzan).

## Dataset and limitations

[GTZAN](https://huggingface.co/datasets/marsyas/gtzan): 1,000 clips of 30 s.
It has duplicates, wrong labels and distorted clips
([Sturm, 2013](https://arxiv.org/abs/1306.1461)), and its recordings were
collected without copyright clearance. Use it for research and education only and
do not redistribute the audio. The model knows only 10 mostly Western genres, so
anything else is forced into one of them.

"""Every setting that training and inference must agree on lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
GTZAN_DIR = DATA_DIR / "gtzan"
SPLITS_DIR = DATA_DIR / "splits"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
CHECKPOINTS_DIR = ROOT / "checkpoints"
REPORTS_DIR = ROOT / "reports"

GENRES = ["blues", "classical", "country", "disco", "hiphop",
          "jazz", "metal", "pop", "reggae", "rock"]

# Audio
SAMPLE_RATE = 22050
SEGMENT_SECONDS = 3.0
SEGMENT_SAMPLES = int(SAMPLE_RATE * SEGMENT_SECONDS)
HOP_SECONDS = 1.5                 # 50% overlap between neighbouring segments

# Spectrogram
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
N_MFCC = 20
N_FRAMES = 1 + SEGMENT_SAMPLES // HOP_LENGTH   # 130
TOP_DB = 80.0

# Input limits
MIN_SECONDS = 1.0                 # shorter clips are rejected
MAX_SECONDS = 600.0               # only the first 10 minutes are analysed
SILENCE_RMS_DB = -60.0            # segments quieter than this are skipped
LOW_VOLUME_PEAK = 0.05

SEED = 42

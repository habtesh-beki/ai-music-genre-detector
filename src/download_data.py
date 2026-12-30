"""Download GTZAN and the fault-filtered split lists.

Run:  python -m src.download_data

The audio is copyrighted and is for local research/education only. It is not
part of this repository.
"""
import hashlib
import tarfile
import urllib.request

import config

AUDIO_URL = "https://huggingface.co/datasets/marsyas/gtzan/resolve/main/data/genres.tar.gz"
AUDIO_SHA256 = "b28cc067ff6199bd826f5d1a6931458586d64acae7f44b2e882b7a97af057531"
SPLIT_URL = "https://raw.githubusercontent.com/coreyker/dnn-mgr/master/gtzan/{}.txt"
SPLITS = ("train_filtered", "valid_filtered", "test_filtered")


def main() -> None:
    config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        urllib.request.urlretrieve(SPLIT_URL.format(name), config.SPLITS_DIR / f"{name}.txt")
    print("split lists downloaded")

    archive = config.DATA_DIR / "raw" / "genres.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print("downloading GTZAN (about 1.2 GB) ...", flush=True)
        partial = archive.with_suffix(".part")
        urllib.request.urlretrieve(AUDIO_URL, partial)
        partial.rename(archive)
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != AUDIO_SHA256:
            raise SystemExit(f"Checksum mismatch. Delete {archive} and try again.")

    config.GTZAN_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(config.GTZAN_DIR, filter="data")
    print("extracted to", config.GTZAN_DIR)


if __name__ == "__main__":
    main()

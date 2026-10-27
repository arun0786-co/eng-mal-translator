"""Download English-Malayalam parallel data into data/raw/.

Each corpus ends up as two line-aligned files: <name>.en and <name>.ml

    python download_data.py                       # small: pmindia + test sets
    python download_data.py --corpora samanantar  # big: 5.9M pairs, ~410 MB zip
"""
import argparse
import shutil
import tarfile
import threading
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW = Path("data/raw")

# Training corpora. The OPUS copy of PMIndia (v1b) has misaligned lines, so
# PMIndia comes from the original release instead.
TRAIN_CORPORA = {
    "pmindia": "https://data.statmt.org/pmindia/v1/parallel/pmindia.v1.ml-en.tsv",
    "samanantar": "https://object.pouta.csc.fi/OPUS-Samanantar/v0.2/moses/en-ml.txt.zip",
}
# Evaluation sets: FLORES-200 (news/wiki, the standard benchmark) and
# Tatoeba (short everyday sentences). These are never used for training.
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
TATOEBA_URL = "https://object.pouta.csc.fi/OPUS-Tatoeba/v2026-07-08/moses/en-ml.txt.zip"
# Files bigger than this are downloaded over several connections
PARALLEL_MIN_BYTES = 50_000_000


def fetch(url, dest, connections=16):
    if dest.exists():
        print(f"already have {dest}")
        return dest
    print(f"downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"))
    total = int(head.headers.get("Content-Length") or 0)
    ranges_ok = head.headers.get("Accept-Ranges") == "bytes"
    head.close()

    # The OPUS server limits each connection to ~50 KB/s, so big files are
    # fetched as several byte ranges at once and written into place.
    n = connections if ranges_ok and total > PARALLEL_MIN_BYTES else 1
    chunk = -(-total // n) if n > 1 else 0
    done = [0]
    lock = threading.Lock()

    def get_range(i):
        start = i * chunk
        end = min(start + chunk, total) - 1
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"} if n > 1 else {})
        for _ in range(5):
            got = 0
            try:
                with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "r+b") as f:
                    f.seek(start)
                    while data := resp.read(1 << 16):
                        f.write(data)
                        got += len(data)
                        with lock:
                            before = done[0] // 1_000_000
                            done[0] += len(data)
                            if done[0] // 1_000_000 != before:
                                print(f"\r  {done[0] / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
                if n == 1 or got == end - start + 1:
                    return
            except OSError:
                pass
            with lock:
                done[0] -= got  # retry this range from the start
        raise RuntimeError(f"failed to download bytes {start}-{end} of {url}")

    with open(tmp, "wb") as f:
        f.truncate(total)
    with ThreadPoolExecutor(n) as pool:
        list(pool.map(get_range, range(n)))
    print()
    tmp.rename(dest)
    return dest


def extract_opus_zip(zip_path, name):
    # OPUS moses zips hold <Corpus>.en-ml.en and <Corpus>.en-ml.ml
    with zipfile.ZipFile(zip_path) as z:
        for lang in ("en", "ml"):
            member = next(m for m in z.namelist() if m.endswith(f".en-ml.{lang}"))
            with z.open(member) as src, open(RAW / f"{name}.{lang}", "wb") as dst:
                shutil.copyfileobj(src, dst)


def get_pmindia():
    tsv = fetch(TRAIN_CORPORA["pmindia"], RAW / "pmindia.tsv")
    with open(tsv, encoding="utf-8") as f, \
            open(RAW / "pmindia.en", "w", encoding="utf-8") as en, \
            open(RAW / "pmindia.ml", "w", encoding="utf-8") as ml:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 2:
                en.write(parts[0] + "\n")
                ml.write(parts[1] + "\n")


def get_samanantar():
    extract_opus_zip(fetch(TRAIN_CORPORA["samanantar"], RAW / "samanantar.zip"), "samanantar")


def get_test_sets():
    tgz = fetch(FLORES_URL, RAW / "flores200.tar.gz")
    files = {
        "flores_dev.en": "flores200_dataset/dev/eng_Latn.dev",
        "flores_dev.ml": "flores200_dataset/dev/mal_Mlym.dev",
        "flores_test.en": "flores200_dataset/devtest/eng_Latn.devtest",
        "flores_test.ml": "flores200_dataset/devtest/mal_Mlym.devtest",
    }
    with tarfile.open(tgz) as t:
        for out_name, member in files.items():
            data = t.extractfile("./" + member).read()
            (RAW / out_name).write_bytes(data)
    extract_opus_zip(fetch(TATOEBA_URL, RAW / "tatoeba.zip"), "tatoeba")


def check_aligned(name):
    en = (RAW / f"{name}.en").read_text(encoding="utf-8").splitlines()
    ml = (RAW / f"{name}.ml").read_text(encoding="utf-8").splitlines()
    assert len(en) == len(ml), f"{name}: {len(en)} English lines vs {len(ml)} Malayalam lines"
    print(f"{name}: {len(en)} pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpora", nargs="+", default=["pmindia"], choices=sorted(TRAIN_CORPORA))
    args = parser.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    getters = {"pmindia": get_pmindia, "samanantar": get_samanantar}
    for name in args.corpora:
        getters[name]()
        check_aligned(name)
    get_test_sets()
    for name in ("flores_dev", "flores_test", "tatoeba"):
        check_aligned(name)


if __name__ == "__main__":
    main()

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "features"
REFERENCE = "6523f5753efa979df3da8b91414b77785257b644e47eee700e935221c1517ab3"


def run_pipeline():
    parser = argparse.ArgumentParser(description="Ранжирование объявлений V2")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("result"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--pretrained", action="store_true")
    parser.add_argument("--reuse-features", action="store_true")
    args = parser.parse_args()
    src = args.data.resolve()
    out = args.out.resolve()
    cache = out / "cache"
    files = ("train.csv.gz", "test.csv.gz", "sample_submission.csv")
    pack = ROOT / "pack_submission.py"
    if any(not (src / name).is_file() for name in files):
        parser.error("В папке --data нужны train.csv.gz, test.csv.gz и sample_submission.csv")
    cache.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        PYTHONUTF8="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="6",
        POLARS_MAX_THREADS="5",
        PYTHONDONTWRITEBYTECODE="1",
    )
    started = time.monotonic()

    def launch(script, *arguments, threads=5):
        print(f"[{time.monotonic() - started:.0f} c] {script.name}", *arguments, flush=True)
        subprocess.run(
            [sys.executable, "-u", str(script), *map(str, arguments)],
            cwd=cache,
            env=dict(env, POLARS_MAX_THREADS=str(threads)),
            check=True,
        )

    def text():
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(launch, SCRIPTS / "text_features.py", s) for s in ["train", "test"]]
            for job in jobs:
                job.result()
        launch(SCRIPTS / "make_features.py", "train", "test")

    def repeats():
        launch(SCRIPTS / "context.py")
        launch(SCRIPTS / "pers.py", "test", "train", threads=2)
        launch(SCRIPTS / "pcnew.py", "train", "test", threads=2)
        launch(SCRIPTS / "session.py", "test", "train", threads=2)

    if not args.reuse_features:
        for name in files:
            shutil.copyfile(src / name, cache / name)
        launch(SCRIPTS / "prepare.py")
        launch(SCRIPTS / "meta.py")
        with ThreadPoolExecutor(max_workers=2) as pool:
            association = pool.submit(launch, SCRIPTS / "association.py")
            text()
            association.result()
        with ThreadPoolExecutor(max_workers=2) as pool:
            related = pool.submit(repeats)
            launch(SCRIPTS / "softmatch.py", "train", "test")
            launch(SCRIPTS / "wte.py", threads=2)
            related.result()
    elif not all((cache / f"wte5_{s}.parquet").is_file() for s in ["train", "test"]):
        parser.error("Сначала запустите расчёт признаков без --reuse-features")

    flags = []
    if args.pretrained:
        flags = ["--pretrained", ROOT / "models"]
    elif args.validate:
        flags = ["--validate"]
    launch(ROOT / "model.py", *flags, threads=4)
    packed = out / "submission-top10.txt"
    temp = cache / "submission-top10.txt"
    if temp.exists():
        temp.unlink()
    launch(pack, "submission.csv", "--candidates", "test.csv.gz", "--output", temp.name)
    shutil.copyfile(cache / "submission.csv", out / "submission.csv")
    temp.replace(packed)
    digest = hashlib.sha256(packed.read_text(encoding="ascii").encode()).hexdigest()
    print("SHA256 (LF)", digest)
    print("Совпадение с V2", "да" if digest == REFERENCE else "нет")
    print("Файлы готовы", out)


if __name__ == "__main__":
    run_pipeline()

import os
import shutil
import tarfile
import zipfile
import gzip
import bz2
import lzma
import traceback
import logging
import hashlib
from pathlib import Path
import pandas as pd

try:
    import py7zr
    HAS_7Z = True
except:
    HAS_7Z = False

print(" Final BioSymphony Pipeline Booting...")

# =========================
# CONFIG
# =========================
ROOT_DIR = r"D:\Completed Projects\BioSymphony\Datasets"

ARCHIVE_EXT = (".tar", ".gz", ".bz2", ".xz", ".zip", ".7z")
DATA_EXT = (".tsv", ".txt", ".csv")
BIO_EXT = (".fastq", ".mtx", ".cel")

EXTRACT_DIR = "extracted_all"
CSV_DIR = "csv_output"
TXT_FALLBACK_DIR = "txt_output"

LOG_FILE = "pipeline.log"

# =========================
# LOGGING
# =========================
logging.basicConfig(filename=LOG_FILE, level=logging.INFO)

def log(msg):
    print(msg)
    logging.info(msg)

def log_error(e, path):
    logging.error(f"{path}\n{traceback.format_exc()}")

# =========================
# VALIDATION
# =========================
def dataset_done(dataset_path):
    csv_dir = dataset_path / CSV_DIR
    return csv_dir.exists() and any(csv_dir.rglob("*.csv"))

# =========================
# ARCHIVE DETECTION
# =========================
def is_archive(p):
    return str(p).lower().endswith(ARCHIVE_EXT)

# =========================
# EXTRACTION
# =========================
def extract_file(file_path, extract_root):
    try:
        out = extract_root / file_path.name.replace(".", "_")
        out.mkdir(parents=True, exist_ok=True)

        p = str(file_path).lower()

        if p.endswith(".tar.gz") or p.endswith(".tgz"):
            with tarfile.open(file_path, "r:gz") as t: t.extractall(out)
        elif p.endswith(".tar.bz2"):
            with tarfile.open(file_path, "r:bz2") as t: t.extractall(out)
        elif p.endswith(".tar.xz"):
            with tarfile.open(file_path, "r:xz") as t: t.extractall(out)
        elif file_path.suffix == ".tar":
            with tarfile.open(file_path) as t: t.extractall(out)
        elif file_path.suffix == ".zip":
            with zipfile.ZipFile(file_path) as z: z.extractall(out)
        elif file_path.suffix == ".gz":
            with gzip.open(file_path, 'rb') as f, open(out / file_path.stem, 'wb') as o:
                shutil.copyfileobj(f, o)
        elif file_path.suffix == ".bz2":
            with bz2.open(file_path, 'rb') as f, open(out / file_path.stem, 'wb') as o:
                shutil.copyfileobj(f, o)
        elif file_path.suffix == ".xz":
            with lzma.open(file_path, 'rb') as f, open(out / file_path.stem, 'wb') as o:
                shutil.copyfileobj(f, o)
        elif file_path.suffix == ".7z" and HAS_7Z:
            with py7zr.SevenZipFile(file_path) as z: z.extractall(out)
        else:
            return None

        log(f"Extracted: {file_path}")
        return out

    except Exception as e:
        log_error(e, file_path)

def recursive_extract(start, extract_root):
    q = [start]
    while q:
        cur = q.pop()
        if cur.is_file() and is_archive(cur):
            nxt = extract_file(cur, extract_root)
            if nxt: q.append(nxt)
        elif cur.is_dir():
            q.extend(list(cur.iterdir()))

# =========================
# BIO → USABLE OUTPUT
# =========================
def process_mtx(file_path, out_dir):
    try:
        # basic sparse read fallback (no scipy dependency)
        with open(file_path) as f:
            lines = [l for l in f if not l.startswith("%")]

        out = out_dir / (file_path.stem + ".csv")
        with open(out, "w") as o:
            o.write("row,col,value\n")
            for l in lines:
                o.write(l.replace(" ", ","))

        log(f"MTX → CSV: {file_path}")

    except Exception as e:
        log_error(e, file_path)

def process_fastq(file_path, out_dir):
    try:
        out = out_dir / (file_path.stem + ".txt")

        with open(file_path) as f, open(out, "w") as o:
            for i, line in enumerate(f):
                if i > 1000: break  # summary only
                o.write(line)

        log(f"FASTQ → TXT summary: {file_path}")

    except Exception as e:
        log_error(e, file_path)

def process_cel(file_path, out_dir):
    try:
        out = out_dir / (file_path.stem + ".txt")
        with open(out, "w") as o:
            o.write(f"CEL file detected: {file_path}\nRequires affy/oligo in R\n")
        log(f"CEL → TXT note: {file_path}")
    except Exception as e:
        log_error(e, file_path)

# =========================
# TABULAR → CSV
# =========================
def convert_tabular(file_path, dataset_root, csv_root):
    try:
        rel = file_path.relative_to(dataset_root)
        out_dir = csv_root / rel.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        out = out_dir / (file_path.stem + ".csv")

        if out.exists():
            return

        if file_path.suffix == ".csv":
            shutil.copy(file_path, out)

        else:
            reader = pd.read_csv(file_path, sep="\t", chunksize=50000)
            for i, chunk in enumerate(reader):
                chunk.to_csv(out, mode="a", index=False, header=(i == 0))

        log(f"Converted → CSV: {file_path}")

    except Exception as e:
        log_error(e, file_path)

# =========================
# FALLBACK TXT
# =========================
def fallback_txt(file_path, dataset_root, txt_root):
    try:
        rel = file_path.relative_to(dataset_root)
        out_dir = txt_root / rel.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        out = out_dir / (file_path.name + ".txt")

        with open(file_path, errors="ignore") as f, open(out, "w") as o:
            o.write(f.read(50000))  # partial read

        log(f"Fallback TXT: {file_path}")

    except Exception as e:
        log_error(e, file_path)

# =========================
# PROCESS DATASET
# =========================
def process_dataset(ds):
    try:
        log(f"\n Processing: {ds}")

        if dataset_done(ds):
            log("✔ Already processed")
            return

        ext = ds / EXTRACT_DIR
        csv = ds / CSV_DIR
        txt = ds / TXT_FALLBACK_DIR

        ext.mkdir(exist_ok=True)
        csv.mkdir(exist_ok=True)
        txt.mkdir(exist_ok=True)

        recursive_extract(ds, ext)

        for root, _, files in os.walk(ds):

            if EXTRACT_DIR in root or CSV_DIR in root:
                continue

            for f in files:
                p = Path(root) / f
                suf = p.suffix.lower()

                if suf in DATA_EXT:
                    convert_tabular(p, ds, csv)

                elif suf == ".mtx":
                    process_mtx(p, csv)

                elif suf == ".fastq":
                    process_fastq(p, txt)

                elif suf == ".cel":
                    process_cel(p, txt)

                else:
                    fallback_txt(p, ds, txt)

    except Exception as e:
        log_error(e, ds)

# =========================
# MAIN
# =========================
def run():
    root = Path(ROOT_DIR)
    if not root.exists():
        print(" Root missing")
        return

    for d in root.iterdir():
        if d.is_dir():
            process_dataset(d)

# =========================
# ENTRY
# =========================
if __name__ == "__main__":
    try:
        run()
        print("\n DONE")
    except:
        print(traceback.format_exc())

    input("\nPress ENTER to exit...")
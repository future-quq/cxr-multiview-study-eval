"""Adapt the official cxr_first ZIP while retaining all original compressed bytes."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_data import main as prepare
from src.data import load_manifest
from src.io_utils import write_json


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--out", default="data/official")
    args = parser.parse_args(argv)
    archive = Path(args.archive).resolve()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Use a new manifest directory: {out}")
    raw = out / "source_csv"
    with zipfile.ZipFile(archive) as source:
        names = source.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP member names")
        tables = {}
        for split, filename in (("train", "train.csv"), ("val", "valid.csv"), ("test", "test.csv")):
            matches = [n for n in names if Path(n).name == filename]
            if len(matches) != 1:
                raise ValueError(f"Expected one {filename}, found {matches}")
            tables[split] = source.read(matches[0])
        raw.mkdir(parents=True)
        for split, content in tables.items():
            (raw / f"{split}.csv").write_bytes(content)
    prepare(["--images", str(archive), "--train-csv", str(raw / "train.csv"),
             "--val-csv", str(raw / "val.csv"), "--test-csv", str(raw / "test.csv"), "--out", str(out)])
    import json
    report = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
    report["storage"] = "original ZIP; no image re-encoding or extraction"
    report["archive_bytes"] = archive.stat().st_size
    used = set()
    for split in ("train", "val", "test"):
        frame = load_manifest(out / f"{split}.csv", labeled=split != "test")
        used.update(frame.image)
        if not all(f"/{'valid' if split == 'val' else split}/" in name for name in frame.image):
            raise ValueError(f"CSV points outside its published {split} image folder")
        counts = frame.groupby(["Subject_id", "Study_id"]).size()
        report["splits"][split]["views_histogram"] = {str(k): int(v) for k, v in sorted(Counter(counts).items())}
    from src.image_store import ImageStore
    store = ImageStore(archive)
    report["unreferenced_archive_images"] = len(set(store.image_names()) - used)
    report["integrity_scope"] = "CSV/member correspondence only; JPEG decode and ZIP CRC checked on read"
    write_json(out / "dataset.json", report)
    return report


if __name__ == "__main__":
    main()

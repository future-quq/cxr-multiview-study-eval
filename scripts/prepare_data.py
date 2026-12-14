"""Convert official wide/long annotation CSVs and image tree into study manifests."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ImageIndex, prepare_manifest, audit_splits
from src.io_utils import write_json
from src.labels import CLASS_NAMES, CLASS_IDS


def main(argv=None):
    p = argparse.ArgumentParser("接入官方胸片数据")
    p.add_argument("--images", required=True, help="图片根目录，内含 subject_*/study_*，或匹配 CSV 的 image 路径")
    p.add_argument("--train-csv", required=True)
    p.add_argument("--val-csv", required=True)
    p.add_argument("--test-csv", required=True)
    p.add_argument("--out", default="data/official")
    args = p.parse_args(argv)
    index = ImageIndex(args.images)
    train = prepare_manifest(args.train_csv, index)
    val = prepare_manifest(args.val_csv, index)
    test = prepare_manifest(args.test_csv, index, labeled=False)
    report = audit_splits(train, val, test, index.root)
    report.update(image_root=str(index.root), class_ids=CLASS_IDS, classes=CLASS_NAMES)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, manifest in (("train", train), ("val", val), ("test", test)):
        manifest.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
        item = report["splits"][name]
        print(f"{name}: {item['studies']} 次检查 / {item['images']} 张图片 / {item['patients']} 个患者")
    write_json(out / "dataset.json", report)
    print(f"就绪: {out}；病例标签固定为官方 10 类，患者/检查编号保留原始字符串")


if __name__ == "__main__":
    main()

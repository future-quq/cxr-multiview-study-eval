"""Official-shaped synthetic studies for engineering checks, with no real patient data."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.labels import ID_COLUMNS


def make_dataset(out, size=64, n_train=40, n_val=20, n_test=12, seed=42):
    out = Path(out)
    rng = np.random.default_rng(seed)
    image_root = out / "images"
    image_root.mkdir(parents=True, exist_ok=True)
    counts = {"train": n_train, "val": n_val, "test": n_test}
    offsets = {"train": 10000, "val": 20000, "test": 30000}
    for split, count in counts.items():
        records = []
        for i in range(count):
            subject = f"{offsets[split] + i:07d}"
            study = f"{offsets[split] * 10 + i:08d}"
            positive = [i % 10 + 1]
            if positive != [10] and i % 3 == 0:
                second = (i + 4) % 9 + 1
                if second not in positive:
                    positive.append(second)
            directory = image_root / f"subject_{subject}" / f"study_{study}"
            directory.mkdir(parents=True, exist_ok=True)
            # Vary view count/aspect ratio. Clinical validity is not implied.
            for view in range(1 + i % 3):
                height, width = size + i % 7, size + view * 5
                image = rng.normal(50, 8, (height, width)).clip(0, 255)
                for label in positive:
                    if label == 10:
                        continue
                    x = ((label - 1) % 3) * width // 3
                    y = ((label - 1) // 3) * height // 3
                    image[y:y + max(2, height // 6), x:x + max(2, width // 6)] += 130
                Image.fromarray(image.clip(0, 255).astype(np.uint8)).save(directory / f"image_{view:03d}.png")
            if split == "test":
                records.append(dict(zip(ID_COLUMNS, [subject, study])))
            else:
                for label in positive:
                    records.append({"Subject_id": subject, "Study_id": study, "Predict_class": label})
        pd.DataFrame(records).to_csv(out / f"{split}.csv", index=False, encoding="utf-8")
    return image_root


def main():
    p = argparse.ArgumentParser("生成比赛格式的工程自检数据")
    p.add_argument("--out", default="data/synthetic_raw")
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--n-train", type=int, default=40)
    p.add_argument("--n-val", type=int, default=20)
    p.add_argument("--n-test", type=int, default=12)
    args = p.parse_args()
    root = make_dataset(**vars(args))
    print(f"模拟图片: {root}；原始长表 CSV 在 {args.out}")


if __name__ == "__main__":
    main()

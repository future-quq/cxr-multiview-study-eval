"""One command: official-shaped data -> training -> reload -> CSV -> full timing."""
import argparse
import logging
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.make_synthetic import make_dataset
from scripts.prepare_data import main as prepare
from scripts.benchmark_latency import main as benchmark
from scripts.compare_runs import main as compare
from src.train import main as train
from src.predict import main as predict
from src.io_utils import write_json, load_checkpoint
from src.spatial_pool import SPATIAL_POOLING_MODES


def main():
    p = argparse.ArgumentParser("不依赖官方数据的完整自检")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--arch", default="resnet18", help="默认用小骨干快速验证，可选 efficientnet_v2_s")
    p.add_argument("--loss", default="bce", choices=["bce", "asl"])
    p.add_argument("--asl-detach-focal-weight", action="store_true")
    p.add_argument("--spatial-pooling", choices=SPATIAL_POOLING_MODES, default="avg")
    p.add_argument("--lse-gamma", type=float, default=1.0)
    p.add_argument("--out", default="outputs/selftest")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="chest-study-selftest-") as temporary:
        base = Path(temporary)
        raw, manifest, run = base / "raw", base / "manifest", base / "run"
        try:
            print("[1/6] 生成含多图、前导零、正常类别的模拟数据", flush=True)
            images = make_dataset(raw)
            prepare(["--images", str(images), "--train-csv", str(raw / "train.csv"),
                     "--val-csv", str(raw / "val.csv"), "--test-csv", str(raw / "test.csv"), "--out", str(manifest)])
            print("[2/6] 检查级短训练（包含 EMA 和梯度累积）", flush=True)
            train_options = ["--train-csv", str(manifest / "train.csv"), "--val-csv", str(manifest / "val.csv"),
                   "--arch", args.arch, "--img-size", "64", "--epochs", "2", "--batch-size", "4",
                   "--accum-steps", "2", "--warmup-epochs", "0.5", "--device", args.device,
                   "--loss", args.loss, "--spatial-pooling", args.spatial_pooling,
                   "--lse-gamma", str(args.lse_gamma), "--out", str(run)]
            if args.asl_detach_focal_weight:
                train_options.append("--asl-detach-focal-weight")
            train(train_options)
            print("[3/6] 从磁盘重载模型并导出全部检查/类别", flush=True)
            predict(["--test-csv", str(manifest / "test.csv"), "--ckpt", str(run / "best.pth"),
                     "--submission-mode", "all", "--device", args.device, "--out", str(out / "submission.csv")])
            print("[4/6] 验证集复评：模型集成和 TTA 使用同一推理链路", flush=True)
            predict(["--test-csv", str(manifest / "val.csv"), "--ckpt", str(run / "best.pth"),
                     str(run / "best.pth"), "--weights", "0.7", "0.3", "--evaluate", "--tta",
                     "--device", args.device, "--out", str(out / "validation.csv")])
            print("[5/6] 解码到 CSV 的完整链路计时", flush=True)
            latency = benchmark(["--test-csv", str(manifest / "test.csv"), "--ckpt", str(run / "best.pth"),
                                 "--n", "3", "--warmup", "3", "--device", args.device, "--out", str(out / "latency.json")])
            print("[6/6] 校验输出与续训状态", flush=True)
            import pandas as pd
            frame = pd.read_csv(out / "submission.csv", dtype={"Subject_id": str, "Study_id": str})
            assert len(frame) == 120 and frame.Study_id.str.startswith("0").all()
            full_validation = pd.read_csv(out / "validation_all_classes.csv")
            assert len(full_validation) == 200
            state = load_checkpoint(run / "last.pth")
            assert "optimizer" in state and state["ema_state"]["updates"] > 0
            comparison = compare(["--reference", str(run), "--candidate", str(run),
                                  "--val-csv", str(manifest / "val.csv"), "--bootstrap", "20",
                                  "--out", str(out / "comparison_selftest")])
            assert comparison["delta_macro_auc"] == 0
            shutil.copyfile(run / "val_metrics.json", out / "val_metrics.json")
            summary = {"passed": True, "data": "synthetic, engineering checks only", "arch": args.arch,
                       "loss": args.loss, "asl_detach_focal_weight": args.asl_detach_focal_weight,
                       "spatial_pooling": args.spatial_pooling, "lse_gamma": args.lse_gamma,
                       "comparison_delta_auc": comparison["delta_macro_auc"],
                       "studies": 12, "submission_rows": len(frame), "latency": latency}
            write_json(out / "summary.json", summary)
            print(f"全部通过。结果: {out}；合成数据分数用于工程自检。", flush=True)
        finally:
            logger = logging.getLogger("chestxray")
            for handler in logger.handlers[:]:
                handler.close()
                logger.removeHandler(handler)


if __name__ == "__main__":
    main()

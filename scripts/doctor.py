"""Read-only environment and official-data readiness check."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    print(f"解释器: {sys.executable}")
    try:
        from src.io_utils import env_info
        print(f"环境: {env_info()}")
    except ImportError as error:
        print(f"缺少依赖: {error}；用 README 中的解释器安装 requirements.txt")
        return 1
    ready = all((Path("data/official") / f"{name}.csv").is_file() for name in ("train", "val", "test"))
    print(f"官方数据 manifest: {'就绪' if ready else '尚未接入（10月15日15:00开放数据）'}")
    print("现在可运行: python scripts/selftest.py")
    print("数据到位后: prepare_data.py → src.train --config configs/efficientnet_v2_s.json → src.predict")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

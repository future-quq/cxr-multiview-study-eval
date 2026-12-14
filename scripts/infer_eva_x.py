"""Reload standalone EVA-X weights and evaluate original images/CSV/latency."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import deployment
from src.eva_x_adapter import restore_eva_model


if __name__ == '__main__':
    deployment.build_model_from_ckpt = restore_eva_model
    from scripts.infer_studies import main
    main()

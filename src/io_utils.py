"""Runtime configuration, JSON logs and portable weights-only checkpoints."""
import json
import logging
import platform
import random
from pathlib import Path

import numpy as np
import torch
from .labels import CLASS_NAMES, CLASS_IDS


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name="auto"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("所选解释器无法使用 CUDA；先运行 scripts/doctor.py 检查显卡与 CUDA PyTorch 安装")
    return torch.device(name)


def configure_runtime():
    # Packed study batches have varying view counts. Autotuning each new batch
    # shape causes long pauses; heuristic convolution selection is predictable.
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False


def env_info():
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def setup_logger(path):
    logger = logging.getLogger("chestxray")
    logger.setLevel(logging.INFO)
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
    formatter = logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for handler in (logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def checkpoint_payload(model, preprocess, config, metrics=None, epoch=None, source="raw"):
    return {"format_version": 2, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "model": model.model_spec(), "classes": CLASS_NAMES, "class_ids": CLASS_IDS,
            "preprocess": preprocess, "training": config, "metrics": metrics,
            "epoch": epoch, "weight_source": source}


def load_checkpoint(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=True)


def capture_rng():
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), *state[2:]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    s = state["numpy"]
    np.random.set_state((s[0], np.array(s[1], dtype=np.uint32), s[2], s[3], s[4]))
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])

"""Train fixed NIH-only ConvNeXt-Tiny arms (3 arms x 3 seeds) and perform one locked test evaluation.

Arms:
  - ``single_full``:    1 full image encoding per sample (slot [0])
  - ``three_full``:     3 full image encodings per sample (slots [0, 0, 0]) — equal-compute control
  - ``full_two_local``: 1 full + 2 fixed local windows (slots [0, 1, 2])
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
from timm.models.convnext import checkpoint_filter_fn
import torch
from torch import nn
from sklearn.metrics import roc_auc_score

from cohort import ARMS, BATCH, DATA, EPOCHS, LABELS, OUT, SEEDS, WEIGHTS, WEIGHT_SHA, put, sha

SLOTS = {"single_full": [0], "three_full": [0, 0, 0], "full_two_local": [0, 1, 2]}
MICRO = 4


def new_model(seed: int, priors: np.ndarray) -> nn.Module:
    torch.manual_seed(seed)
    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=0, drop_path_rate=0.2)
    original = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    weights = checkpoint_filter_fn(original.get("model", original), model)
    assert tuple(weights.pop("head.fc.weight").shape) == (1000, 768)
    weights.pop("head.fc.bias")
    model.load_state_dict(weights, strict=True)
    head = nn.Linear(768, len(LABELS))
    nn.init.normal_(head.weight, std=0.001)
    with torch.no_grad():
        head.bias.copy_(torch.logit(torch.tensor(priors).clamp(0.001, 0.999)))
    model.head.fc = head
    return model.to(device="cuda", memory_format=torch.channels_last)


def forward(model, cache, idx, slots, augmentation=None):
    images = torch.from_numpy(cache[idx[:, None], slots]).to("cuda").float().div_(255.0)
    if augmentation is not None:
        a = torch.from_numpy(augmentation[:, : len(slots)]).to("cuda").float()
        flip = a[..., 0, None, None] < 0.5
        images = torch.where(flip, images.flip((-1,)), images)
        images = (((images - 0.5) * a[..., 1, None, None] + 0.5) * a[..., 2, None, None]).clamp_(0, 1)
    x = images.flatten(0, 1)[:, None].expand(-1, 3, -1, -1)
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        features = model.forward_head(model.forward_features(x), pre_logits=True)
    return model.head.fc(features.float()).reshape(len(idx), len(slots), len(LABELS)).mean(1)


@torch.inference_mode()
def predict(model, cache, idx, slots):
    model.eval()
    chunks = [forward(model, cache, idx[i : i + MICRO], slots).cpu().numpy() for i in range(0, len(idx), MICRO)]
    logits = np.concatenate(chunks)
    assert logits.shape == (len(idx), len(LABELS)) and np.isfinite(logits).all()
    return logits


def update(model, opt, cache, idx, y, slots, seed, step, total):
    model.train()
    scale = min((step + 1) / 20.0, 1.0) * (0.05 + 0.95 * (1.0 + math.cos(math.pi * step / total)) / 2.0)
    for group in opt.param_groups:
        group["lr"] = group["base_lr"] * scale
    aug = np.random.default_rng(seed + step).uniform(size=(len(idx), 3, 3)).astype(np.float32)
    aug[..., 1:] = 0.9 + 0.2 * aug[..., 1:]
    opt.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device="cuda")
    for i in range(0, len(idx), MICRO):
        ids = idx[i : i + MICRO]
        logits = forward(model, cache, ids, slots, aug[i : i + MICRO])
        target = torch.from_numpy(y[ids]).to("cuda")
        loss = nn.functional.binary_cross_entropy_with_logits(logits, target) * len(ids) / len(idx)
        loss.backward()
        total_loss += loss.detach()
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return float(total_loss), float(norm)


def train_arm(arm, seed, cache, frame, y, identity, preflight=False):
    idx = np.flatnonzero(frame.split == "train")
    dev = np.flatnonzero(frame.split == "dev")
    slots = SLOTS[arm]
    out = OUT / f"{arm}_{seed}.pt"
    dev_path = OUT / f"{arm}_{seed}_dev.json"
    priors = y[idx].mean(0)
    model = new_model(seed, priors)
    head_params = list(model.head.fc.parameters())
    head_ids = {id(p) for p in head_params}
    trunk_params = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW(
        [dict(params=trunk_params, base_lr=2e-5), dict(params=head_params, base_lr=2e-4)],
        weight_decay=0.01,
        fused=True,
    )
    per_epoch = math.ceil(len(idx) / BATCH)
    total = per_epoch * EPOCHS
    start = 0
    arm_id = [identity, arm, seed]
    if out.exists() and not preflight:
        ckpt = torch.load(out, map_location="cpu", weights_only=True)
        assert ckpt["identity"] == arm_id
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        torch.set_rng_state(ckpt["cpu_rng"])
        torch.cuda.set_rng_state(ckpt["cuda_rng"])
        start = ckpt["epoch"]
        del ckpt
    if preflight:
        before = model.head.fc.weight.detach().clone()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        losses = [update(model, opt, cache, idx[k * BATCH : (k + 1) * BATCH], y, slots, seed, k, total)[0] for k in range(2)]
        assert not torch.equal(before, model.head.fc.weight) and all(np.isfinite(losses))
        pred = predict(model, cache, dev[:MICRO], slots)
        alone = predict(model, cache, dev[:1], slots)
        assert np.allclose(pred[:1], alone, atol=0.01, rtol=0.01)
        assert (np.ptp(pred, axis=0) > 1e-4).all(), "Collapsed development predictions"
        put(
            "preflight.json",
            dict(peak_mib=torch.cuda.max_memory_allocated() / 2**20, losses=losses, seconds=time.perf_counter() - t, arm=arm),
        )
        return
    for epoch in range(start, EPOCHS):
        order = np.random.default_rng(seed + epoch).permutation(idx)
        t = time.perf_counter()
        for k in range(per_epoch):
            loss, _ = update(model, opt, cache, order[k * BATCH : (k + 1) * BATCH], y, slots, seed, epoch * per_epoch + k, total)
            if k == 0 or (k + 1) % 25 == 0:
                status = dict(
                    phase="training",
                    arm=arm,
                    seed=seed,
                    epoch=epoch + 1,
                    epoch_steps=per_epoch,
                    step=k + 1,
                    loss=loss,
                    seconds_per_step=(time.perf_counter() - t) / (k + 1),
                )
                put("training_progress.json", status)
                print(status, flush=True)
        tmp = out.with_suffix(".pending")
        torch.save(
            dict(
                identity=arm_id,
                epoch=epoch + 1,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
            ),
            tmp,
        )
        tmp.replace(out)
    p = predict(model, cache, dev, slots)
    unique = [len(np.unique(column)) for column in p.T]
    assert min(unique) >= 10, "Insufficient score variation on development data"
    put(
        dev_path.name,
        dict(identity=arm_id, studies=len(dev), macro_auc=float(roc_auc_score(y[dev], p)), weights_sha256=sha(out), unique_scores_per_label=unique),
    )
    del opt, model
    torch.cuda.empty_cache()


def final_test(cache, frame, y, identity):
    idx = np.flatnonzero(frame.split == "test")
    pairs = {}
    for seed in SEEDS:
        for arm in ARMS:
            out = OUT / f"{arm}_{seed}.pt"
            dev = json.loads((OUT / f"{arm}_{seed}_dev.json").read_text("utf-8"))
            assert dev["weights_sha256"] == sha(out) and dev["identity"] == [identity, arm, seed]
            ckpt = torch.load(out, map_location="cpu", weights_only=True)
            assert ckpt["epoch"] == EPOCHS
            model = new_model(seed, y[frame.split == "train"].mean(0))
            model.load_state_dict(ckpt["model"])
            primary = predict(model, cache, idx, SLOTS[arm])
            common = primary if arm == "single_full" else predict(model, cache, idx, [0])
            pairs[(seed, arm)] = (primary, common)
            del ckpt, model
            torch.cuda.empty_cache()
    report = {}
    for mode, i in [("assigned_views", 0), ("common_full", 1)]:
        scores = {}
        for (seed, arm), pred in pairs.items():
            auc = roc_auc_score(y[idx], pred[i], average=None)
            scores.setdefault(arm, {})[str(seed)] = dict(macro=float(auc.mean()), per_label=dict(zip(LABELS, auc.tolist())))
        contrasts = {}
        for base in ("three_full", "single_full"):
            rng = np.random.default_rng(SEEDS[0])
            draws = []
            for _ in range(2000):
                sample = rng.integers(len(idx), size=len(idx))
                values = [
                    roc_auc_score(y[idx][sample], pairs[(seed, "full_two_local")][i][sample])
                    - roc_auc_score(y[idx][sample], pairs[(seed, base)][i][sample])
                    for seed in SEEDS
                ]
                draws.append(float(np.mean(values)))
            delta = [scores["full_two_local"][str(seed)]["macro"] - scores[base][str(seed)]["macro"] for seed in SEEDS]
            contrasts[f"full_two_local_minus_{base}"] = dict(
                by_seed=delta,
                mean=float(np.mean(delta)),
                patient_bootstrap_ci95=np.percentile(draws, [2.5, 97.5]).tolist(),
            )
        report[mode] = dict(arms=scores, contrasts=contrasts)
    put(
        "results.json",
        dict(scope="NIH only; fixed final epoch, label-enriched holdout", test_patients=len(idx), protocol_sha256=identity, evaluation=report),
    )


def main(preflight: bool) -> None:
    torch.set_num_threads(4)
    assert torch.cuda.is_bf16_supported() and sha(WEIGHTS) == WEIGHT_SHA
    protocol = json.loads((OUT / "protocol.json").read_text("utf-8"))
    frame = pd.read_csv(OUT / "cohort.csv")
    assert frame.patient.is_unique and sha(OUT / "cohort.csv") == protocol["cohort_sha256"]
    stamp = json.loads((OUT / "cache_identity.json").read_text("utf-8"))
    cache = np.load(DATA / "views_384.npy", mmap_mode="r", allow_pickle=False)
    assert list(cache.shape) == stamp["shape"] and stamp["cohort_sha256"] == protocol["cohort_sha256"]
    assert sha(DATA / "views_384.npy") == stamp["cache_sha256"]
    identity = sha(OUT / "protocol.json")
    y = frame[LABELS].to_numpy(dtype=np.float32)
    if preflight:
        train_arm("full_two_local", SEEDS[0], cache, frame, y, identity, preflight=True)
        return
    assert (OUT / "preflight.json").exists(), "Run --preflight before full training"
    for seed in SEEDS:
        for arm in ARMS:
            if not (OUT / f"{arm}_{seed}_dev.json").exists():
                train_arm(arm, seed, cache, frame, y, identity)
    if not (OUT / "results.json").exists():
        final_test(cache, frame, y, identity)
    put("training_progress.json", dict(phase="complete", seeds=SEEDS))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="NIH ChestX-ray14 equal-compute local-crop ablation runner.")
    cli.add_argument("--preflight", action="store_true", help="Run 2-step GPU sanity preflight before training.")
    main(cli.parse_args().preflight)

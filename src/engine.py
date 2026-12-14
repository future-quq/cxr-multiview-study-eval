"""Shared batched inference, used for validation, export and full-pipeline timing."""
import numpy as np
import torch


def forward_studies(model, images, study_index, num_studies, view_batch_size=16, tta=False):
    if view_batch_size < 1 or len(images) < 1:
        raise ValueError("图片与 view_batch_size 必须为正")
    device = next(model.parameters()).device
    study_index = study_index.to(device, non_blocking=True)
    # Keep full input on the host. Only the current image chunk and compact
    # features enter the accelerator; TTA flips the current chunk, not the bag.
    features, flipped = [], []
    for part in images.split(view_batch_size):
        chunk = part.to(device, non_blocking=True, memory_format=torch.channels_last)
        features.append(model.encode_images(chunk))
        if tta:
            flipped.append(model.encode_images(chunk.flip(-1)))
        del chunk
    logits = model.pool_features(torch.cat(features), study_index, num_studies)
    if tta:
        logits = (logits + model.pool_features(torch.cat(flipped), study_index, num_studies)) * 0.5
    return logits


@torch.inference_mode()
def infer_loader(model, loader, device, amp=True, view_batch_size=16, tta=False):
    predictions, targets, identities = infer_models_loader(
        [model], loader, device, amp, view_batch_size, tta)
    return predictions[0], targets, identities


@torch.inference_mode()
def infer_models_loader(models, loader, device, amp=True, view_batch_size=16, tta=False):
    """Evaluate same-preprocessing models with one decoding pass (raw + EMA)."""
    if not models:
        raise ValueError("至少需要一个模型")
    for model in models:
        model.eval()
    predictions, targets, identities = [[] for _ in models], [], []
    for images, groups, y, keys in loader:
        for i, model in enumerate(models):
            with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
                logits = forward_studies(model, images, groups, len(keys), view_batch_size, tta)
            predictions[i].append(logits.float().sigmoid().cpu().numpy())
        targets.append(y.numpy())
        identities.extend(keys)
    return [np.concatenate(p) for p in predictions], np.concatenate(targets), identities

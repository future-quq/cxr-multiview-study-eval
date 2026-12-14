"""Original-image V2-S deployment timing before training; no accuracy estimate."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    from src.io_utils import configure_runtime, set_seed, checkpoint_payload, write_json
    from src.model import build_model
    from src.train import state_fingerprint
    from src.data import load_manifest, resolve_image_root
    from src.labels import ID_COLUMNS
    from src.deployment import StudyPredictor
    from scripts.infer_studies import benchmark
    os.chdir(ROOT)
    out = ROOT/'outputs/v2s_screen_v1'
    if (out/'profile_latency.json').exists():
        raise FileExistsError('Preserve previous latency probe')
    os.environ['TORCH_HOME'] = str(out/'pretrained_sources')
    configure_runtime(); set_seed(42)
    model = build_model('efficientnet_v2_s', 'mean', .2, True)
    expected = json.loads((out/'initialization.json').read_text(encoding='utf-8'))['initial_state_sha256']
    if state_fingerprint(model) != expected:
        raise ValueError('Latency source initialization differs from training recipe')
    checkpoint = out/'capacity_only.pth'
    torch.save(checkpoint_payload(model, dict(img_size=320, resize_mode='letterbox', normalization='imagenet'),
                                   dict(profile_only=True, scope='ImageNet initialization; no disease accuracy')),
               checkpoint)
    del model
    spec = out/'capacity_spec.json'
    write_json(spec, dict(kind='student', checkpoint=checkpoint.name,
                         native_gray_resize=True, warmup_view_shapes=[1,2,3,4,5]))
    manifest = ROOT/'data/official_zip/val.csv'
    frame = load_manifest(manifest, labeled=False)
    entries = [(key, group.image.tolist()) for key,group in frame.groupby(ID_COLUMNS, sort=False)]
    predictor = StudyPredictor(spec, resolve_image_root(manifest), torch.device('cuda'))
    try:
        report = benchmark(predictor, entries, out/'pretrain_latency_probe', n=60, warmup=5)
    finally:
        predictor.close()
    report['weights_scope'] = 'ImageNet initialization; capacity/latency only, no fitted medical classifier'
    report['requires_post_training_remeasurement'] = True
    write_json(out/'profile_latency.json', report)
    print(json.dumps({k:report[k] for k in ['single_image','study_ms_per_image','local_sample_budget_pass','weight_files_mb']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

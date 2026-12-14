"""Capacity test of the exact EVA-X/cached/full-view training path."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eva_x_adapter import configure_eva_training, build_eva_model


def main(argv=None):
    train = configure_eva_training()
    train.configure_runtime()
    from scripts import profile_training
    from src.io_utils import write_json
    import torch
    record = {}
    def capture(*args, **kwargs):
        model = build_eva_model(*args, **kwargs)
        record['model'] = model
        record['before'] = {k: model.state_dict()[k].clone() for k in (
            'encoder.patch_embed.proj.weight', 'encoder.blocks.11.attn.qkv.weight')}
        return model
    profile_training.build_model = capture
    result = profile_training.main(argv)
    changes = {k: float((record['model'].state_dict()[k].detach().cpu() - value).abs().max())
               for k, value in record['before'].items()}
    if not all(torch.isfinite(torch.tensor(v)) and v > 0 for v in changes.values()):
        raise RuntimeError('Real-image profile did not update both early and late encoder layers')
    result['encoder_parameter_max_abs_changes'] = changes
    result['backbone_finetuning_verified'] = True
    # Reuse the profiler parser for its report path without changing the recipe.
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--report', default='outputs/training_profile.json')
    args, _ = parser.parse_known_args(argv)
    write_json(args.report, result)
    return result


if __name__ == '__main__':
    main()

"""Train EVA-X using the unchanged all-view cached trainer."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eva_x_adapter import configure_eva_training, ARCH


def main(argv=None):
    train = configure_eva_training()
    args = train.parse_args(argv)
    if (args.arch != ARCH or args.img_size != 320 or not args.deterministic_training
            or args.student_augmentation != 'none' or args.distill_alpha != 0
            or args.resize_mode != 'letterbox' or not args.pretrained or args.hflip):
        raise ValueError('EVA-X launcher requires the registered direct-finetune recipe')
    return train.main(argv)


if __name__ == '__main__':
    main()

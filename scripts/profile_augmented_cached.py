"""Exercise exactly the formal mild/cache/teacher training input builder."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import train
from src.augmented_pixel_cache import cached_dataset, augmentation_policy
from scripts import profile_training


def main(argv=None):
    original = train.StudyDataset
    train.StudyDataset = cached_dataset
    try:
        result = profile_training.main(argv)
        result['student_augmentation_policy'] = augmentation_policy()
        # profile_training writes the numerical evidence to the requested path.
        # The input policy is also explicit in the formal recipe/runtime files.
        return result
    finally:
        train.StudyDataset = original


if __name__ == '__main__':
    main()

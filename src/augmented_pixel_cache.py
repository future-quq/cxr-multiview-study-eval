"""Apply the existing mild student augmentation after lossless cached letterbox."""
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .training_pixel_cache import CachedStudyDataset
from .transforms import LetterBox


def augmentation_policy():
    return dict(name='mild_v1', rotation_degrees=5, brightness=.1, contrast=.1,
                horizontal_flip=0, crop=False, views='all_manifest_images',
                teacher_input='unchanged deterministic original-image logits',
                student_input='random mild augmentation of cached lossless letterbox pixels',
                validation_input='unchanged deterministic original-image preprocessing')


class AugmentedCachedStudyDataset(CachedStudyDataset):
    def __init__(self, df, image_root, transform, labeled=True, max_views=0):
        ops = getattr(transform, 'transforms', [])
        if (len(ops) != 5 or not isinstance(ops[0], LetterBox)
                or not isinstance(ops[1], transforms.RandomRotation)
                or list(ops[1].degrees) != [-5., 5.] or ops[1].expand
                or ops[1].interpolation != InterpolationMode.BILINEAR
                or ops[1].fill != 0 or ops[1].center is not None
                or not isinstance(ops[2], transforms.ColorJitter)
                or ops[2].brightness != (.9, 1.1) or ops[2].contrast != (.9, 1.1)
                or ops[2].saturation is not None or ops[2].hue is not None
                or not isinstance(ops[3], transforms.ToTensor)
                or not isinstance(ops[4], transforms.Normalize)):
            raise ValueError('Only the registered mild_v1 augmentation is supported')
        # Keep the original cache's source/completion/view/byte-length guards.
        deterministic = transforms.Compose([ops[0], *ops[-2:]])
        super().__init__(df, image_root, deterministic, labeled, max_views)
        # Cache already contains letterbox pixels: skip a second resize.
        self.transform = transforms.Compose(ops[1:])


def cached_dataset(df, image_root, transform, labeled=True, max_views=0):
    count = len(getattr(transform, 'transforms', []))
    cls = CachedStudyDataset if count == 3 else AugmentedCachedStudyDataset
    return cls(df, image_root, transform, labeled, max_views)

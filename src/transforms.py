"""Full-field chest X-ray transforms; no aggressive crop of peripheral lesions."""
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

GRAY_MEAN, GRAY_STD = [0.5] * 3, [0.25] * 3
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class LetterBox:
    def __init__(self, size):
        self.size = int(size)

    def __call__(self, image):
        w, h = image.size
        scale = min(self.size / w, self.size / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        image = image.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.size, self.size), 0)
        canvas.paste(image, ((self.size - nw) // 2, (self.size - nh) // 2))
        return canvas


def build_transforms(img_size=320, train=False, resize_mode="letterbox",
                     normalization="gray", hflip=0.0):
    if resize_mode not in ("letterbox", "stretch") or normalization not in ("gray", "imagenet"):
        raise ValueError("未知预处理模式")
    operations = [LetterBox(img_size) if resize_mode == "letterbox"
                  else transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BILINEAR)]
    if train:
        operations += [transforms.RandomRotation(5, interpolation=InterpolationMode.BILINEAR, fill=0),
                       transforms.ColorJitter(brightness=0.1, contrast=0.1)]
        if hflip:
            operations.append(transforms.RandomHorizontalFlip(hflip))
    mean, std = (GRAY_MEAN, GRAY_STD) if normalization == "gray" else (IMAGENET_MEAN, IMAGENET_STD)
    return transforms.Compose(operations + [transforms.ToTensor(), transforms.Normalize(mean, std)])

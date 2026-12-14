"""Read original image bytes from a directory or ZIP without extracting them."""
from contextlib import contextmanager
import io
import os
from pathlib import Path, PurePosixPath
import zipfile

from PIL import Image


class ImageStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.is_archive = self.root.is_file() and self.root.suffix.lower() == ".zip"
        self._zip = None
        self._pid = None
        self._members = None
        if self.is_archive:
            with zipfile.ZipFile(self.root) as archive:
                names = [item.filename for item in archive.infolist() if not item.is_dir()]
            if len(names) != len(set(names)):
                raise ValueError("ZIP contains duplicate member names")
            self._members = set(names)
        elif not self.root.is_dir():
            raise FileNotFoundError(f"Image directory or ZIP not found: {self.root}")

    def image_names(self):
        extensions = {".jpg", ".jpeg", ".png"}
        if self.is_archive:
            return sorted(n for n in self._members if PurePosixPath(n).suffix.lower() in extensions)
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*")
                      if p.is_file() and p.suffix.lower() in extensions)

    def contains(self, name):
        if self.is_archive:
            return str(name) in self._members
        return (self.root / name).is_file()

    def read_bytes(self, name):
        if not self.is_archive:
            return (self.root / name).read_bytes()
        name = str(name)
        if name not in self._members:
            raise FileNotFoundError(name)
        # Workers receive their own file handle; never pickle an open ZipFile.
        if self._zip is None or self._pid != os.getpid():
            self.close()
            self._zip = zipfile.ZipFile(self.root)
            self._pid = os.getpid()
        return self._zip.read(name)  # ZipFile also verifies each member's CRC.

    @contextmanager
    def open(self, name):
        if self.is_archive:
            with io.BytesIO(self.read_bytes(name)) as data, Image.open(data) as image:
                yield image
        else:
            with Image.open(self.root / name) as image:
                yield image

    def close(self):
        if self._zip is not None:
            self._zip.close()
            self._zip = None

    def __getstate__(self):
        return {**self.__dict__, "_zip": None, "_pid": None}

    def __del__(self):
        self.close()

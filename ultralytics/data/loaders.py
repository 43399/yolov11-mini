# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import glob
import math
import os
from dataclasses import dataclass
from pathlib import Path

from ultralytics.data.utils import IMG_FORMATS
from ultralytics.utils import LOGGER
from ultralytics.utils.patches import imread


@dataclass
class SourceTypes:
    """Class to represent input source flags for predictions."""

    stream: bool = False
    screenshot: bool = False
    from_img: bool = False
    tensor: bool = False


class LoadImagesAndVideos:
    """
    A class for loading single images or image folders for YOLO inference.

    Attributes:
        files (List[str]): List of image file paths.
        nf (int): Total number of image files.
        ni (int): Number of images.
        mode (str): Current mode, always 'image'.
        bs (int): Batch size.
        count (int): Counter for iteration, initialized at 0 during __iter__().
    """

    def __init__(self, path, batch=1, vid_stride=1):
        """Initialize dataloader for a single image file or a directory of images."""
        a = str(Path(path).absolute())
        if os.path.isdir(a):
            files = sorted(glob.glob(os.path.join(a, "*.*")))
        elif os.path.isfile(a):
            files = [a]
        else:
            raise FileNotFoundError(f"{path} does not exist")

        images = [f for f in files if f.split(".")[-1].lower() in IMG_FORMATS]
        ni = len(images)
        if ni == 0:
            raise FileNotFoundError(f"No images found in {path}. Supported image formats: {sorted(IMG_FORMATS)}")

        self.files = images
        self.nf = ni
        self.ni = ni
        self.mode = "image"
        self.bs = batch

    def __iter__(self):
        """Iterates through image files, yielding source paths, images, and metadata."""
        self.count = 0
        return self

    def __next__(self):
        """Returns the next batch of images with their paths and metadata."""
        paths, imgs, info = [], [], []
        while len(imgs) < self.bs:
            if self.count >= self.nf:
                if imgs:
                    return paths, imgs, info
                raise StopIteration

            path = self.files[self.count]
            im0 = imread(path)  # BGR
            if im0 is None:
                LOGGER.warning(f"WARNING ⚠️ Image Read Error {path}")
            else:
                paths.append(path)
                imgs.append(im0)
                info.append(f"image {self.count + 1}/{self.nf} {path}: ")
            self.count += 1
            if self.count >= self.ni:
                break

        return paths, imgs, info

    def __len__(self):
        """Returns the number of batches in the dataset."""
        return math.ceil(self.nf / self.bs)

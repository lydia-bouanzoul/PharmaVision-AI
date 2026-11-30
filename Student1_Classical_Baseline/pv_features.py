"""pv_features.py - image loading and classical descriptors (Student 1, PharmaVision AI).

Nothing in this file learns from labels: every function transforms ONE image at a time,
so computing descriptors before cross-validation cannot leak information between folds.
"""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog, local_binary_pattern

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLIT_NAMES = {"train": ("train", "training"),
               "validation": ("val", "validation"),
               "test": ("test", "testing")}
# Official number of images in each split / class. Any other number means a wrong dataset copy.
EXPECTED_COUNTS = {"train": 190, "validation": 30, "test": 100}


# ----------------------------------------------------------------------------------------------
# 1. Finding the dataset
# ----------------------------------------------------------------------------------------------
def find_split_dirs(root):
    """Return {'train': Path, 'validation': Path, 'test': Path} found below `root`."""
    root = Path(root)
    found = {split: [] for split in SPLIT_NAMES}
    for folder in sorted(p for p in root.rglob("*") if p.is_dir()):
        sub = {c.name.lower() for c in folder.iterdir() if c.is_dir()}
        if not {"normal", "defective"} <= sub:
            continue                                   # not a split folder
        for split, names in SPLIT_NAMES.items():
            if folder.name.lower() in names:
                found[split].append(folder)
    for split, folders in found.items():
        if len(folders) != 1:
            raise FileNotFoundError(
                f"Expected exactly one '{split}' folder below {root}, found {len(folders)}: "
                f"{[str(f) for f in folders]}. Point the configuration to the ORIGINAL dataset only.")
        if "processed" in [part.lower() for part in folders[0].relative_to(root).parts] or \
                "processed" in [part.lower() for part in root.parts[-2:]]:
            raise ValueError("This is the 'processed' copy (re-compressed images). Use the original dataset.")
    return {split: folders[0] for split, folders in found.items()}


def list_images(class_dir):
    return sorted(p for p in Path(class_dir).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def class_dir(split_dir, class_name):
    return next(p for p in Path(split_dir).iterdir() if p.is_dir() and p.name.lower() == class_name)


def build_dev_table(split_dirs, class_mapping):
    """One row per TRAIN or VALIDATION image. The test split is deliberately not listed here.

    image_id = 'split/class/filename' identifies an image for the whole team.
    """
    rows = []
    for split in ("train", "validation"):
        for name, label in sorted(class_mapping.items(), key=lambda kv: kv[1]):
            for path in list_images(class_dir(split_dirs[split], name)):
                rows.append(dict(image_id=f"{split}/{name}/{path.name}", split=split,
                                 class_name=name, label=label, path=str(path)))
    return pd.DataFrame(rows)


def count_images(split_dirs, class_mapping):
    """Count FILES per split and class (files are only listed, never opened)."""
    rows = [dict(split=s, class_name=c, n=len(list_images(class_dir(d, c))))
            for s, d in split_dirs.items() for c in class_mapping]
    table = pd.DataFrame(rows).pivot(index="split", columns="class_name", values="n")
    return table.loc[list(SPLIT_NAMES)]


# ----------------------------------------------------------------------------------------------
# 2. Reading and resizing one image
# ----------------------------------------------------------------------------------------------
def read_rgb(path):
    """Read an image as RGB uint8. OpenCV applies the EXIF orientation automatically."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:                                  # OpenCV returns None instead of raising
        raise ValueError(f"Unreadable image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _interpolation(height, width, new_height, new_width):
    # INTER_AREA averages pixels (best to shrink); INTER_CUBIC is smoother when enlarging.
    return cv2.INTER_AREA if new_height <= height and new_width <= width else cv2.INTER_CUBIC


def resize_image(image, size=224, mode="stretch"):
    """'stretch'   : force a size x size square (same geometry as the V2 notebook).
    'letterbox' : keep the aspect ratio and repeat the border pixels to fill the square."""
    h, w = image.shape[:2]
    if mode == "stretch":
        return cv2.resize(image, (size, size), interpolation=_interpolation(h, w, size, size))
    if mode == "letterbox":
        scale = size / max(h, w)
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        small = cv2.resize(image, (nw, nh), interpolation=_interpolation(h, w, nh, nw))
        top, left = (size - nh) // 2, (size - nw) // 2
        return cv2.copyMakeBorder(small, top, size - nh - top, left, size - nw - left,
                                  cv2.BORDER_REPLICATE)
    raise ValueError(f"Unknown resize mode: {mode}")


def load_images(paths, size=224, mode="stretch"):
    return np.stack([resize_image(read_rgb(p), size, mode) for p in paths]).astype(np.uint8)


def tablet_mask(image):
    """Rough foreground mask: pixels whose colour differs from the image border.

    Returns a boolean mask. If the result is implausible (too small / too large), the whole image
    is used, so a bad segmentation can never remove the tablet completely.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    b = max(2, image.shape[0] // 32)
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    distance = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
    distance = cv2.GaussianBlur(np.clip(distance, 0, 255).astype(np.uint8), (5, 5), 0)
    _, binary = cv2.threshold(distance, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if n < 2:
        return np.ones(image.shape[:2], bool)
    mask = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return mask if 0.10 <= mask.mean() <= 0.95 else np.ones(image.shape[:2], bool)


# ----------------------------------------------------------------------------------------------
# 3. The three descriptors. Formulas are UNCHANGED from the V2 notebook (cell 13);
#    the optional `mask` argument is only used by the sensitivity study.
# ----------------------------------------------------------------------------------------------
def hog_descriptor(image, mask=None):
    """Shape / edges: 6084 values for a 224 x 224 image. (The mask is ignored: masking would
    create an artificial edge around the tablet.)"""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
               block_norm="L2-Hys")


def lbp_descriptor(image, mask=None):
    """Micro-texture: 10 + 18 = 28 values (two radii)."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    out = []
    for points, radius in [(8, 1), (16, 2)]:
        codes = local_binary_pattern(gray, points, radius, method="uniform")
        codes = codes if mask is None else codes[mask]
        hist, _ = np.histogram(codes, bins=points + 2, range=(0, points + 2), density=True)
        out.append(hist)
    return np.concatenate(out)


def color_descriptor(image, mask=None):
    """Colour: 3 x 8 HSV histogram bins + 3 RGB means + 3 RGB standard deviations = 30 values."""
    keep = np.ones(image.shape[:2], bool) if mask is None else mask
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hists = [np.histogram(hsv[..., i][keep], bins=8, range=(0, 256 if i else 180), density=True)[0]
             for i in range(3)]
    pixels = image[keep].astype(np.float64)
    return np.concatenate(hists + [pixels.mean(0) / 255, pixels.std(0) / 255])


DESCRIPTORS = {"HOG": hog_descriptor, "LBP": lbp_descriptor, "Color": color_descriptor}


def extract_descriptors(images, use_mask=False):
    """Return {'HOG': (n, 6084), 'LBP': (n, 28), 'Color': (n, 30)} as float32 arrays."""
    masks = [tablet_mask(x) if use_mask else None for x in images]
    return {name: np.stack([f(x, m) for x, m in zip(images, masks)]).astype(np.float32)
            for name, f in DESCRIPTORS.items()}


def block_layout(features, names):
    """Positions of each descriptor in the concatenated matrix: [(name, start, stop), ...]."""
    layout, start = [], 0
    for name in names:
        stop = start + features[name].shape[1]
        layout.append((name, start, stop))
        start = stop
    return layout


def concatenate(features, names):
    return np.concatenate([features[name] for name in names], axis=1)


def md5_of_files(paths):
    """Fingerprint of the image files, used to detect a changed dataset."""
    h = hashlib.md5()
    for p in paths:
        h.update(hashlib.md5(Path(p).read_bytes()).digest())
    return h.hexdigest()

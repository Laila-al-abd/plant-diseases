"""Field-style augmentation: put a PlantVillage leaf on a new background.

Steps for one photo:
  1. leaf_mask()   find which pixels are leaf, using the "segmented" copy,
                   plus brown parts that copy missed
  2. paste()       keep the leaf from the ORIGINAL photo, put it on a new background
  3. field_look()  random light, colour warmth and blur, like an outdoor phone photo
"""
import random
import cv2
import numpy as np


def recover_brown_parts(photo, mask, reach=0.12, min_light=50):
    """Add back dry, brown leaf parts that the segmented copy cut away.

    Dead leaf tissue is browner than the lab table. The hard part is not adding the
    leaf's shadow, so a pixel must pass two brownness tests against the table:
    one on colour ratios (fails for shadows on a bluish table) and one on the
    yellow-blue channel of LAB colour (fails for shadows on a reddish table).
    """
    h, w = mask.shape
    size = int(reach * min(h, w)) | 1
    near = cv2.dilate(mask, np.ones((size, size), np.uint8))
    far = near == 0
    if far.mean() < 0.03:            # leaf fills the photo: no table left to compare with
        return mask
    im = cv2.GaussianBlur(photo, (0, 0), 1).astype(np.float32)
    brown = (im[..., 2] - im[..., 0]) / (im.sum(axis=2) + 1)     # (red - blue) / total
    yellow = cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_BGR2LAB)[..., 2].astype(np.float32)
    is_brown = (brown - np.median(brown[far]) > 0.05) & (yellow - np.median(yellow[far]) > 5)
    extra = (is_brown & (im.max(axis=2) > min_light) & (near == 1)).astype(np.uint8)
    extra = cv2.morphologyEx(extra, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    joined = mask | extra
    # keep only recovered parts that are attached to the leaf
    _, labels = cv2.connectedComponents(joined)
    attached = np.unique(labels[mask == 1])
    return np.isin(labels, attached[attached > 0]).astype(np.uint8)


def leaf_mask(photo, segmented, threshold=20):
    """Return a mask (1 = leaf, 0 = background)."""
    mask = (segmented.max(axis=2) > threshold).astype(np.uint8)
    if mask.any():
        mask = recover_brown_parts(photo, mask)
    # close thin gaps and remove isolated specks
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # keep the pieces that are at least 2% of the biggest piece
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = [i + 1 for i, a in enumerate(areas) if a >= 0.02 * areas.max()]
        mask = np.isin(labels, keep).astype(np.uint8)

    # fill small holes: they are usually dark disease spots, not background
    n, labels, stats, _ = cv2.connectedComponentsWithStats(1 - mask, connectivity=4)
    h, w = mask.shape
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches_border = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not touches_border and area < 0.01 * h * w:
            mask[labels == i] = 1
    return mask


def random_background(texture, h, w, rng):
    """Cut a random piece of a texture photo, and flip it at random."""
    th, tw = texture.shape[:2]
    side = int(min(th, tw) * rng.uniform(0.5, 1.0))
    y, x = rng.randint(0, th - side), rng.randint(0, tw - side)
    bg = cv2.resize(texture[y:y + side, x:x + side], (w, h), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        bg = bg[:, ::-1]
    if rng.random() < 0.5:
        bg = bg[::-1]
    return bg.copy()


def paste(photo, mask, background, rng):
    """Put the leaf on the background with a soft edge and a soft shadow."""
    # shrink the leaf by 1 pixel so no grey lab background is left around it
    # (outside the frame counts as leaf, so a leaf cut by the frame stays cut there)
    small = cv2.erode(mask, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=1)
    alpha = cv2.GaussianBlur(small.astype(np.float32), (0, 0), 0.8)[..., None]

    h, w = mask.shape
    dx, dy = rng.randint(-8, 8), rng.randint(2, 10)
    move = np.float32([[1, 0, dx], [0, 1, dy]])
    shadow = cv2.warpAffine(mask.astype(np.float32), move, (w, h))
    shadow = cv2.GaussianBlur(shadow, (0, 0), 6)[..., None] * rng.uniform(0.2, 0.55)

    background = background.astype(np.float32) * (1 - shadow)
    return alpha * photo.astype(np.float32) + (1 - alpha) * background


def field_look(img, rng):
    """Random light, contrast, colour warmth and blur on the whole picture."""
    img = img * rng.uniform(0.75, 1.25)                              # light
    img = (img - img.mean()) * rng.uniform(0.85, 1.15) + img.mean()  # contrast
    warm = rng.uniform(-0.06, 0.06)                                  # warmer / cooler
    img = img * np.float32([1 - warm, 1, 1 + warm])                  # OpenCV order: B, G, R
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.2))
    return np.clip(img, 0, 255).astype(np.uint8)


def augment(photo, segmented, texture, seed):
    """Original photo + its segmented copy + a texture -> field-style photo."""
    rng = random.Random(seed)
    h, w = photo.shape[:2]
    if segmented.shape[:2] != (h, w):
        segmented = cv2.resize(segmented, (w, h))
    mask = leaf_mask(photo, segmented)
    background = random_background(texture, h, w, rng)
    return field_look(paste(photo, mask, background, rng), rng), mask

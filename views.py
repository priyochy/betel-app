"""Extra pictures for the detection page."""
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern


def affected_area(img):
    """Colour-based estimate: leaf pixels that are not green. Returns (overlay, percent) or None."""
    mask = np.zeros(img.shape[:2], np.uint8)
    h, w = mask.shape
    cv2.grabCut(img, mask, (8, 8, w - 16, h - 16), np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
    leaf = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    if leaf.sum() < 0.05 * h * w:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    bad = leaf & ((hsv[..., 0] < 30) | (hsv[..., 0] > 90) | (hsv[..., 2] < 50))
    out = img.copy()
    out[bad] = (0.35 * out[bad] + 0.65 * np.array([230, 40, 40])).astype(np.uint8)
    cv2.drawContours(out, cv2.findContours(leaf.astype(np.uint8), 0, 2)[0], -1, (255, 255, 255), 1)
    return out, round(100 * bad.sum() / leaf.sum(), 1)


def feature_views(img):
    """What the handcrafted features look at: colour, texture (LBP) and shape (HOG)."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    hue = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 0]
    colour = cv2.cvtColor(cv2.applyColorMap(hue, cv2.COLORMAP_HSV), cv2.COLOR_BGR2RGB)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    _, shape = hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)

    def to_rgb(a):
        return cv2.cvtColor((a / max(a.max(), 1e-6) * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)

    return [("Colour map (HSV hue)", colour), ("Leaf texture (LBP)", to_rgb(lbp)),
            ("Edges and shape (HOG)", to_rgb(np.sqrt(shape)))]

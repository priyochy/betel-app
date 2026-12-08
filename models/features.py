import cv2
import numpy as np
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops, hog

IMG_SIZE = 224  # one common image size for both pipelines


def preprocess(rgb):
    """Resize an RGB image to the common size. Used in training and in the web app."""
    return cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def extract_features(img):
    """Handcrafted features from one preprocessed RGB image."""
    small = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    # 1. Color: HSV histogram (8 x 4 x 4 bins = 128 values)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256])
    color_feat = cv2.normalize(hist, hist).flatten()

    # 2. Texture: uniform LBP histogram (10 values)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_feat, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), density=True)

    # 3. Texture: GLCM statistics, 4 angles x 4 properties (16 values)
    gray_q = (gray // 8).astype(np.uint8)  # 32 gray levels
    glcm = graycomatrix(
        gray_q,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    props = ["contrast", "homogeneity", "energy", "correlation"]
    glcm_feat = np.concatenate([graycoprops(glcm, p).flatten() for p in props])

    # 4. Shape and edges: HOG on a 64 x 64 gray image (324 values)
    hog_feat = hog(cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA),
                   orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))

    return np.concatenate([color_feat, lbp_feat, glcm_feat, hog_feat]).astype(np.float32)

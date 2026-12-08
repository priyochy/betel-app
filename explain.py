"""Occlusion map: hide one patch at a time and see how much the CNN's confidence drops."""
import cv2
import numpy as np


def heatmap(model, img, class_index, base_prob, step=32):
    cells = img.shape[0] // step
    batch = np.repeat(img[None], cells * cells, axis=0).astype("float32")
    fill = img.mean(axis=(0, 1))
    for k in range(cells * cells):
        y, x = divmod(k, cells)
        batch[k, y * step:(y + 1) * step, x * step:(x + 1) * step] = fill
    drop = base_prob - model(batch, training=False).numpy()[:, class_index]
    drop = np.clip(drop, 0, None).reshape(cells, cells)
    if drop.max() < 0.01:
        return None  # no single area changes the result
    big = cv2.resize((drop / drop.max() * 255).astype(np.uint8), img.shape[1::-1])
    color = cv2.cvtColor(cv2.applyColorMap(big, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img, 0.6, color, 0.4, 0)

"""Card-aware preprocessing for NeoJaundice photos (prototype).
Each photo = colour-calibration card with a square hole showing skin."""
import cv2, numpy as np


def skin_window(bgr):
    """Skin hole = region connected to the image centre whose Lab colour is close to the centre patch.
    Returns (x0, y0, x1, y1, mask) or None."""
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    c = lab[int(h*.45):int(h*.55), int(w*.45):int(w*.55)].reshape(-1, 3)
    med, sd = np.median(c, 0), c.std(0) + 4
    m = (np.sqrt((((lab - med) / sd) ** 2).sum(-1)) < 4).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    _, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    k = lbl[h // 2, w // 2]
    if k == 0:
        return None
    x, y, ww, hh, _ = st[k]
    return x, y, x + ww, y + hh, lbl == k


def _ref_gains(bgr, win, sel):
    x0, y0, x1, y1 = win[:4]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    out = np.ones(bgr.shape[:2], bool)
    out[max(0, y0-15):y1+15, max(0, x0-15):x1+15] = False
    m = out & sel(hsv, out)
    if m.sum() < 500:
        return None
    ref = np.median(bgr[m].astype(np.float32), 0)
    return ref.mean() / ref  # per-channel gains that make the reference neutral


def white_gains(bgr, win):
    """Gains from the card's white paper (low saturation, top-20% brightness outside the hole)."""
    return _ref_gains(bgr, win, lambda hsv, out: (hsv[..., 1] < 40) & (hsv[..., 2] > np.percentile(hsv[..., 2][out], 80)))


def gray_gains(bgr, win):
    """Gains from the mid-grey corner squares."""
    return _ref_gains(bgr, win, lambda hsv, out: (hsv[..., 1] < 40) & (hsv[..., 2] > 70) & (hsv[..., 2] < 190))


def skin_crop(bgr, margin=0.12, correct=True):
    """Crop the skin hole (minus a margin so no card edge leaks in), optionally white-balanced to the card."""
    win = skin_window(bgr)
    x0, y0, x1, y1, _ = win
    mx, my = int((x1 - x0) * margin), int((y1 - y0) * margin)
    crop = bgr[y0+my:y1-my, x0+mx:x1-mx]
    if correct:
        g = white_gains(bgr, win)
        if g is not None:
            crop = np.clip(crop.astype(np.float32) * g, 0, 255).astype(np.uint8)
    return crop, win

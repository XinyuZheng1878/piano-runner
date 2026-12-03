"""Find the black keys of the keyboard in a hand-free (median) camera image.

Returns, per black key seen, the image points of its front end (towards the player) and back end, ordered
along the keyboard.  Works on oblique views too: white keys = big bright region; black keys = dark,
elongated blobs whose surroundings are mostly white keys.
"""
import numpy as np
import cv2


def white_region(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 2] > 150) & (hsv[..., 1] < 60)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    # keyboard = the bright component with the most "keyness": large and with many dark holes
    best, score = None, -1
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 3000:
            continue
        comp = (lab == i).astype(np.uint8)
        hull = cv2.convexHull(cv2.findNonZero(comp))
        hm = np.zeros_like(comp); cv2.fillConvexPoly(hm, hull, 1)
        holes = cv2.connectedComponents(((hm > 0) & (comp == 0)).astype(np.uint8))[0] - 1
        s = holes * np.sqrt(st[i, cv2.CC_STAT_AREA])
        if s > score:
            best, score = (comp, hm), s
    return best


def black_keys(img, min_area=12):
    comp, hull = white_region(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark = ((gray < 90) & (hull > 0) & (comp == 0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(dark)
    keys = []
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if a < min_area:
            continue
        pts = np.column_stack(np.where(lab == i))[:, ::-1].astype(np.float32)
        c = pts.mean(0); u, s, vt = np.linalg.svd(pts - c, full_matrices=False)
        d = vt[0]; proj = (pts - c) @ d
        elong = s[0] / max(s[1], 1e-6)
        if elong < 1.8:
            continue
        keys.append(dict(c=c, d=d, p0=c + proj.min() * d, p1=c + proj.max() * d, area=a, elong=elong))
    return keys, comp, hull


def draw(img, keys):
    out = img.copy()
    for i, k in enumerate(keys):
        cv2.line(out, tuple(map(int, k["p0"])), tuple(map(int, k["p1"])), (0, 0, 255), 2)
        cv2.putText(out, str(i), tuple(map(int, k["c"])), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)
    return out

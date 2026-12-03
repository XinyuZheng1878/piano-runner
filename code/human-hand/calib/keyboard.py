"""Calibrate a camera against the piano keyboard (no checkerboard needed).

The keyboard is a known 3D object: 88 keys at known positions (RoboPianist model = a real 88-key piano, piano frame:
keys along +y with A0 at -y, player at +x, white key tops at z = 0.0225, black key tops at z = 0.035).
Input: a hand-free image of the camera (median of a take) + 4 rough clicks: the front (player-side) and back corners of
the keyboard at the A0 end and at the C8 end.  The fit then moves the model until every black key top lands on dark pixels and every
white key top on bright pixels, solving the pose and the focal length.

usage: python calib/keyboard.py <img> <out.json> a0f_x,y c8f_x,y a0b_x,y c8b_x,y [--vis out.jpg] [--f 600]
"""
import argparse, json
import numpy as np
import cv2
from scipy.optimize import least_squares

WW, GAP, WL, BW, BL = 0.0225, 0.001, 0.15, 0.01, 0.09
ZW, ZB = 0.0225, 0.035
BLACK = [k for k in range(88) if (k + 9) % 12 in (1, 3, 6, 8, 10)]   # key 0 = A0


def key_y():
    """y centre of each of the 88 keys (same as the RoboPianist MJCF)."""
    y, wi = np.zeros(88), 0
    x0 = -(52 * WW + 51 * GAP) / 2 + WW / 2
    for k in range(88):
        if k in BLACK:
            continue
        y[k] = x0 + wi * (WW + GAP); wi += 1
    for k in BLACK:
        y[k] = (y[k - 1] + y[k + 1]) / 2
    return y


Y = key_y()
YEND = Y[0] - WW / 2, Y[87] + WW / 2
CORNERS = np.array([[WL / 2, YEND[0], ZW], [WL / 2, YEND[1], ZW], [-WL / 2, YEND[0], ZW], [-WL / 2, YEND[1], ZW]])


def model_edges(step=0.002):
    """Points sampled along the model's visible edges (n, 3)."""
    P = []
    def seg(a, b):
        a, b = np.array(a), np.array(b); n = max(2, int(np.linalg.norm(b - a) / step))
        P.extend(a + (b - a) * t for t in np.linspace(0, 1, n))
    seg([WL / 2, YEND[0], ZW], [WL / 2, YEND[1], ZW])            # front edge of the white keys
    for ye in YEND:
        seg([WL / 2, ye, ZW], [-WL / 2, ye, ZW])                 # keyboard ends
    xf = -WL / 2 + BL
    for k in BLACK:
        y0, y1 = Y[k] - BW / 2, Y[k] + BW / 2
        seg([xf, y0, ZB], [xf, y1, ZB]); seg([xf, y0, ZB], [-WL / 2, y0, ZB]); seg([xf, y1, ZB], [-WL / 2, y1, ZB])
    return np.array(P)


def K_of(f, shape):
    h, w = shape[:2]
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def project(P, rvec, tvec, f, shape):
    return cv2.projectPoints(P, rvec, tvec, K_of(f, shape), None)[0].reshape(-1, 2)


def init_pose(seeds, shape, fs=np.arange(350, 1201, 10)):
    best = None
    for f in fs:
        ok, r, t = cv2.solvePnP(CORNERS, seeds, K_of(f, shape), None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        e = np.abs(project(CORNERS, r, t, f, shape) - seeds).max()
        if t[2] > 0 and (best is None or e < best[0]):
            best = (e, r.ravel(), t.ravel(), float(f))
    return best


def shade_points():
    """Points that must look dark (black key tops) and bright (white key tops away from black keys)."""
    D, B = [], []
    xf = -WL / 2 + BL
    for k in BLACK:
        for yy in np.linspace(-0.3, 0.3, 3) * BW:
            for xx in np.linspace(xf - 0.008, -WL / 2 + 0.01, 8):
                D.append([xx, Y[k] + yy, ZB])
    for k in range(88):
        if k in BLACK:
            continue
        # only in front of the black keys: further back, black keys hide the white key centres in oblique views
        for xx in np.linspace(xf + 0.006, WL / 2 - 0.006, 6):
            for yy in (-0.004, 0.0, 0.004):
                B.append([xx, Y[k] + yy, ZW])
    # the piano body behind and beside the keys is black (back felt, cheeks); the front is left out: the white keys'
    # front faces are bright in oblique views
    for yy in np.linspace(YEND[0], YEND[1], 120):
        D.append([-WL / 2 - 0.012, yy, ZW + 0.004])
    for ye, sgn in ((YEND[0], -1), (YEND[1], 1)):
        for xx in np.linspace(-WL / 2 + 0.01, WL / 2 - 0.01, 8):
            D.append([xx, ye + sgn * 0.012, ZW + 0.005])
    return np.array(D), np.array(B)


def fit(img, seeds, f0=None, fix_f=False, fs=(450, 600, 800), prior_w=0.15, n_starts=40, jitter=8.0):
    """Multi-start (focal length x half-key shifts), coarse-to-fine (image blur 4 -> 2 -> 1 px) shading fit."""
    g0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g0.shape
    hull = np.zeros((h, w), np.uint8); cv2.fillConvexPoly(hull, cv2.convexHull(seeds.astype(np.int32)), 1)
    lo, hi = np.percentile(g0[hull > 0], [10, 90]); mid = (lo + hi) / 2; sc = (hi - lo) / 4
    PD, PB = shade_points()
    grays = {sg: cv2.GaussianBlur(g0, (0, 0), sg) for sg in (4.0, 2.0, 1.0)}

    def sample(gray, uv):
        return cv2.remap(gray, uv[:, 0].reshape(-1, 1).astype(np.float32), uv[:, 1].reshape(-1, 1).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()

    def res(x, gray, f_fixed):
        rr, tt = x[:3], x[3:6]; ff = f_fixed if f_fixed else float(np.exp(x[6]))
        gd = sample(gray, project(PD, rr, tt, ff, img.shape)); gb = sample(gray, project(PB, rr, tt, ff, img.shape))
        prior = (project(CORNERS, rr, tt, ff, img.shape) - seeds).ravel() * prior_w
        return np.concatenate([np.maximum(gd - mid, 0) / sc, np.maximum(mid - gb, 0) / sc, prior])

    def solve(x, sg, f_fixed):
        bnd = (-np.inf, np.inf) if f_fixed else ([-np.inf] * 6 + [np.log(300)], [np.inf] * 6 + [np.log(1500)])
        return least_squares(res, x, args=(grays[sg], f_fixed), loss="soft_l1", x_scale="jac", diff_step=1e-4, bounds=bnd)

    # stage 1: many rough starts (clicks jittered by a few px, several focal lengths), coarse image, fixed focal length
    rng = np.random.default_rng(0)
    cands = []
    for f in ([f0] if f0 else fs):
        for i in range(n_starts):
            sd = seeds + (rng.normal(0, jitter, seeds.shape) if i else 0)
            ip = init_pose(sd, img.shape, [f])
            if ip is None:
                continue
            e, r, t, _ = ip
            sol = solve(np.concatenate([r, t]), 4.0, f)
            cands.append((sol.cost, sol.x, f))
    cands.sort(key=lambda c: c[0])
    # stage 2: refine the best few on sharper images, focal length free
    best = None
    for cost, x, f in cands[:5]:
        x = solve(x, 2.0, f).x
        if not fix_f:
            x = np.concatenate([x, [np.log(f)]])
        for sg in (2.0, 1.0):
            sol = solve(x, sg, f if fix_f else None); x = sol.x
        if best is None or sol.cost < best[0]:
            best = (sol.cost, x.copy(), f)
    x = best[1]; rr, tt = x[:3], x[3:6]; ff = best[2] if fix_f else float(np.exp(x[6]))
    gray = grays[1.0]
    gd = sample(gray, project(PD, rr, tt, ff, img.shape)); gb = sample(gray, project(PB, rr, tt, ff, img.shape))
    return dict(rvec=list(map(float, rr)), tvec=list(map(float, tt)), f=ff, cx=w / 2, cy=h / 2, width=w, height=h,
                dark_ok=float((gd < mid).mean()), bright_ok=float((gb > mid).mean()), cost=float(best[0]),
                seed_px_max=float(np.abs(project(CORNERS, rr, tt, ff, img.shape) - seeds).max()))


def draw(img, cal):
    out = img.copy(); r, t, f = np.array(cal["rvec"]), np.array(cal["tvec"]), cal["f"]
    for p in project(model_edges(0.004), r, t, f, img.shape):
        cv2.circle(out, tuple(np.round(p).astype(int)), 1, (0, 0, 255), -1)
    for k in (0, 39, 87):   # A0, C4 (middle C), C8 labels
        p = project(np.array([[WL / 2, Y[k], ZW]]), r, t, f, img.shape)[0]
        cv2.putText(out, {0: "A0", 39: "C4", 87: "C8"}[k], tuple(np.round(p).astype(int)), 0, 0.4, (0, 255, 0), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("img"); ap.add_argument("out"); ap.add_argument("pts", nargs=4)
    ap.add_argument("--vis"); ap.add_argument("--f", type=float); ap.add_argument("--fix_f", action="store_true")
    ap.add_argument("--try_flip", action="store_true", help="also try the clicks with the A0 and C8 ends swapped; keep the better fit")
    a = ap.parse_args()
    img = cv2.imread(a.img); seeds = np.array([list(map(float, s.split(","))) for s in a.pts])
    cal = fit(img, seeds, a.f, a.fix_f); cal["seeds"] = seeds.tolist(); cal["image"] = a.img
    if a.try_flip:
        sw = seeds[[1, 0, 3, 2]]; c2 = fit(img, sw, a.f, a.fix_f)
        if c2["cost"] < cal["cost"]:
            cal = c2; cal["seeds"] = sw.tolist(); cal["image"] = a.img; cal["flipped"] = True
    json.dump(cal, open(a.out, "w"), indent=1)
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in cal.items() if not isinstance(v, list)}))
    if a.vis:
        cv2.imwrite(a.vis, draw(img, cal))


if __name__ == "__main__":
    main()

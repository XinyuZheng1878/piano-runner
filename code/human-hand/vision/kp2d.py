"""2D whole-body keypoints (RTMW via rtmlib, Apache-2.0) for every frame of one camera video.
Saves (n_frames, 133, 2) keypoints + (n_frames, 133) scores of the main person; hands are 91-111 (left) and
112-132 (right), 21 points each in MediaPipe order. Optionally writes a few annotated frames for checking.

usage: python kp2d.py <video> <out.npz> [--vis dir] [--mode balanced|performance|lightweight]
"""
import argparse, os
import numpy as np
import cv2


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("out")
    ap.add_argument("--vis", default=None); ap.add_argument("--mode", default="performance")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    from rtmlib import Wholebody, draw_skeleton
    model = Wholebody(mode=a.mode, backend="onnxruntime", device=a.device, to_openpose=False)
    v = cv2.VideoCapture(a.video); n = int(v.get(7))
    K = np.zeros((n, 133, 2), np.float32); S = np.zeros((n, 133), np.float32); i = 0
    while True:
        ok, fr = v.read()
        if not ok or i >= n:
            break
        kp, sc = model(fr)
        if len(kp):
            j = int(np.argmax(sc[:, 91:].mean(1)))  # the person whose hands are seen best (the pianist)
            K[i], S[i] = kp[j], sc[j]
        if a.vis and i % 150 == 75:
            os.makedirs(a.vis, exist_ok=True)
            im = draw_skeleton(fr.copy(), kp[j:j + 1], sc[j:j + 1], kpt_thr=0.3) if len(kp) else fr
            cv2.imwrite(f"{a.vis}/{os.path.basename(a.video)[:-4]}_{i:05d}.jpg", im)
        i += 1
    np.savez_compressed(a.out, kp=K[:i], score=S[:i])
    print(a.video, "frames", i, "mean hand score", float(S[:i, 91:].mean()))


if __name__ == "__main__":
    main()

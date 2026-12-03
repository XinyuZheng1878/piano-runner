"""Write RGB frames as an H.264 mp4 that browsers, Jupyter and QuickTime can play (OpenCV's own mp4 codec cannot)."""
import os, shutil, subprocess
import numpy as np


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def write_mp4(path, frames, fps):
    """frames: list of (h, w, 3) uint8 RGB."""
    if not len(frames):
        return
    h, w = frames[0].shape[:2]; exe = ffmpeg_exe()
    if exe is None:
        raise RuntimeError("no ffmpeg: pip install imageio-ffmpeg")
    p = subprocess.Popen([exe, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    for fr in frames:
        p.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg failed")

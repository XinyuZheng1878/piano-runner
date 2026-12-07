import os, time
import kp_batch as KB


def test_needs(tmp_path):
    v = tmp_path / "CAM_1.avi"; o = tmp_path / "CAM_1.npz"; v.write_bytes(b"x"); now = time.time()
    os.utime(v, (now - 3600, now - 3600))
    assert KB.needs(str(v), str(o), 1200, now)                   # finished upload, no output
    o.write_bytes(b"y"); os.utime(o, (now - 1800, now - 1800))
    assert not KB.needs(str(v), str(o), 1200, now)               # output newer than the video
    os.utime(v, (now - 1500, now - 1500))
    assert KB.needs(str(v), str(o), 1200, now)                   # video replaced after the output was made
    os.utime(v, (now - 60, now - 60))
    assert not KB.needs(str(v), str(o), 1200, now)               # still uploading

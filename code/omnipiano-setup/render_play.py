"""Watch a policy play an OmniPiano task: MP4 with key colouring, a caption bar and synthesised piano sound.

usage: MUJOCO_GL=glfw PYTHONPATH=omnipiano-setup envs/omni/bin/python omnipiano-setup/render_play.py \
           --policy sb3:<model.zip> | random  --env <task id> --out <file.mp4> [--title 标题] [--camera piano/closeup]

Key colours (drawn only for the picture; colours do not enter the physics):
  blue  = the score wants this key now but it is not pressed
  green = pressed and the score wants it
  red   = pressed but the score does not want it
The sound is synthesised from the keys actually pressed (simple decaying piano-like tones), because the
sound-font synth is not installed on this machine. Frame rate = control rate (20 fps).
"""
import argparse, os, subprocess, tempfile, wave
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import omnipiano
import local_tasks
import record_dataset as RD

FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
BLUE, GREEN, RED = (0.30, 0.55, 0.95, 1.0), (0.10, 0.75, 0.25, 1.0), (0.90, 0.20, 0.20, 1.0)
SR = 22050


def synth(key_on, dt):
    """key_on: (T, 88) bool -> mono int16 audio; a note sounds from its press until release (+ short tail)."""
    T = len(key_on); n = int(T * dt * SR) + SR; out = np.zeros(n)
    on = np.vstack([np.zeros((1, 88), bool), key_on, np.zeros((1, 88), bool)])
    for k in range(88):
        d = np.diff(on[:, k].astype(int)); starts = np.flatnonzero(d == 1); ends = np.flatnonzero(d == -1)
        f = 440.0 * 2 ** ((k + 21 - 69) / 12)
        for s, e in zip(starts, ends):
            i0 = int(s * dt * SR); ln = int((e - s) * dt * SR) + int(0.25 * SR); t = np.arange(ln) / SR
            env = np.exp(-3.0 * t) * np.minimum(1, t / 0.005)
            env[int((e - s) * dt * SR):] *= np.exp(-12 * t[: ln - int((e - s) * dt * SR)])
            tone = sum(a * np.sin(2 * np.pi * f * h * t) for h, a in ((1, 1.0), (2, 0.45), (3, 0.2), (4, 0.1)))
            seg = out[i0:i0 + ln]; seg += (tone * env)[: len(seg)]
    out /= max(1e-6, np.abs(out).max()) / 0.8
    return (out * 32767).astype(np.int16)


def caption(img, title, t, counts, font_big, font_small):
    w, h = img.size; bar = 92
    canvas = Image.new("RGB", (w, h + bar), (24, 24, 22)); canvas.paste(img, (0, 0))
    d = ImageDraw.Draw(canvas)
    d.text((20, h + 12), title, font=font_big, fill=(240, 240, 236))
    x = 20; y = h + 54
    for c, label in (((77, 140, 242), "该按未按"), ((26, 191, 64), "按对"), ((230, 51, 51), "按错")):
        d.rectangle([x, y + 4, x + 16, y + 20], fill=c); d.text((x + 24, y), label, font=font_small, fill=(210, 210, 205)); x += 24 + int(d.textlength(label, font=font_small)) + 28
    d.text((x + 20, y), f"{t:5.2f} 秒   按对 {counts[0]} 格 · 按错 {counts[1]} 格 · 漏按 {counts[2]} 格",
           font=font_small, fill=(210, 210, 205))
    return np.asarray(canvas)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="random"); p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--env", default="OmniPiano-TwinkleTwinkleLittleStar-TwoHand-GeneralRL-v0")
    p.add_argument("--out", required=True); p.add_argument("--title", default="")
    p.add_argument("--camera", default="piano/closeup"); p.add_argument("--seed", type=int, default=100)
    p.add_argument("--width", type=int, default=1280); p.add_argument("--height", type=int, default=640)
    a = p.parse_args()
    local_tasks.register_all()
    env = omnipiano.make(a.env, mode="eval", seed=a.seed)
    pol = RD.make_policy(a.policy, env, a.seed, a.noise)
    lay = RD.obs_layout(env)
    obs, _ = env.reset(seed=a.seed)
    fb, fs = ImageFont.truetype(FONT, 28), ImageFont.truetype(FONT, 20)
    frames, key_log = [], []; counts = [0, 0, 0]; done = False; t = 0.0; info = {}
    while not done:
        want = np.asarray(obs, np.float32)[lay["goal"]][:88] > 0.5  # keys the score asks for at this step
        act = np.asarray(pol.predict(obs, deterministic=True), np.float32)
        obs, r, term, trunc, info = env.step(act); done = bool(term or trunc)
        dm = RD.inner_dm_env(env); ph, piano = dm.physics, dm.task.piano
        dt = dm.control_timestep(); t += dt
        on = np.asarray(piano.activation, bool).copy(); key_log.append(on)
        vis = ph.model.vis.global_  # offscreen buffer must fit the frame (set before the first render)
        vis.offwidth, vis.offheight = max(vis.offwidth, a.width), max(vis.offheight, a.height)
        saved = {}
        for k in range(88):
            col = GREEN if (on[k] and want[k]) else RED if on[k] else BLUE if want[k] else None
            if col is None: continue
            g = ph.bind(piano.keys[k].geom[0]); saved[k] = g.rgba.copy(); g.rgba = col
        img = ph.render(height=a.height, width=a.width, camera_id=a.camera)
        for k, rgba in saved.items(): ph.bind(piano.keys[k].geom[0]).rgba = rgba
        counts[0] += int((on & want).sum()); counts[1] += int((on & ~want).sum()); counts[2] += int((~on & want).sum())
        frames.append(caption(Image.fromarray(img), a.title, t, counts, fb, fs))
    f1 = info.get("episode_task/f1", float("nan")); env.close()
    # final card: hold the last frame 2 s with the official score
    last = Image.fromarray(frames[-1]); d = ImageDraw.Draw(last)
    d.text((a.width - 380, a.height + 12), f"官方评分 F1 = {f1:.2f}", font=fb, fill=(255, 214, 102))
    frames += [np.asarray(last)] * int(2 / dt)
    tmp = tempfile.mkdtemp(); wav = os.path.join(tmp, "a.wav"); raw = os.path.join(tmp, "v.mp4")
    audio = synth(np.stack(key_log), dt)
    with wave.open(wav, "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(audio.tobytes())
    import imageio
    imageio.mimsave(raw, frames, fps=round(1 / dt), codec="libx264", quality=8, macro_block_size=8)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-i", wav, "-c:v", "copy", "-c:a", "aac", a.out], check=True)
    print(f"{a.out}  steps={len(key_log)}  F1={f1:.3f}")


if __name__ == "__main__":
    main()

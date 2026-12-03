"""Checks of the human-hand piano scene: hands hold their pose, collide with keys (not with themselves),
and a lowered hand with a flexed index finger presses a key.  run: python test_scene.py"""
import numpy as np, mujoco
import scene


def step(ph, n):
    for _ in range(n):
        mujoco.mj_step(ph.model.ptr, ph.data.ptr)


def main():
    ph, root, hands = scene.physics(); m = ph.model
    acts = [m.id2name(i, "actuator") for i in range(m.nu)]
    assert m.nu == 54, m.nu
    keys = [j for j in range(m.njnt) if m.id2name(j, "joint").startswith("piano/")]
    tip0 = ph.named.data.site_xpos["rh_human_hand/rh_ff_tip"].copy()
    step(ph, 500)
    drift = np.linalg.norm(ph.named.data.site_xpos["rh_human_hand/rh_ff_tip"] - tip0)
    assert drift < 0.01, f"hand sags {drift:.3f} m with zero commands"
    # hand-hand contacts must never exist; hand-key contacts must exist after pressing
    ph.data.ctrl[acts.index("rh_human_hand/rh_tz")] = -0.075; step(ph, 400)
    ph.data.ctrl[acts.index("rh_human_hand/rh_ff_mcp_flex")] = 0.9; step(ph, 400)
    pairs = set()
    for c in ph.data.contact[:ph.data.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        pairs.add((m.id2name(b1, "body").split("/")[0], m.id2name(b2, "body").split("/")[0]))
    assert not any(a == b and a.endswith("hand") for a, b in pairs), f"hand self-contacts: {pairs}"
    assert any("piano" in a + b for a, b in pairs), f"no hand-key contact: {pairs}"
    kq = np.array([ph.data.qpos[m.jnt_qposadr[j]] for j in keys])
    assert (np.abs(kq) > 0.004).any(), "no key pressed"
    print("ok: drift %.4f m, keys pressed %s" % (drift, np.where(np.abs(kq) > 0.004)[0].tolist()))


if __name__ == "__main__":
    main()

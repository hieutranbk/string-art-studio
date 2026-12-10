from pathlib import Path

import numpy as np
import pytest

from stringart.config import PinNumbering, SceneConfig, load_scene_config
from stringart.render.hand import HandAnimator, HandMotion, LineGesture, _hermite, load_hand_set
from stringart.render.scene import scene_geometry

ROOT = Path(__file__).resolve().parents[1]
SET_DIR = ROOT / "assets" / "hands" / "young_female"
SEQ = np.array([0, 97, 14, 120, 40, 160, 75, 190, 3, 110, 55])


@pytest.fixture(scope="module")
def scene() -> SceneConfig:
    cfg = load_scene_config(ROOT / "configs" / "scene" / "topdown_wood_vertical.yaml")
    return cfg.model_copy(
        update={"hands": cfg.hands.model_copy(update={"sprites_dir": ROOT / "assets/hands"})}
    )


def _motion(scene: SceneConfig, dur: float = 1.0, noise: bool = False, seed: int = 0) -> HandMotion:
    geo = scene_geometry(scene, 200, PinNumbering())
    k = len(SEQ) - 1
    start = 0.5 + dur * np.arange(k)
    cfg = scene.hands.model_copy(update={"seed": seed})
    return HandMotion(cfg, geo, SEQ, start, start + dur, noise=noise)


def test_hermite_endpoints() -> None:
    assert _hermite(0, 0, 10, 4, 2.0, 0.0) == pytest.approx((0, 0))
    assert _hermite(0, 0, 10, 4, 2.0, 2.0) == pytest.approx((10, 4))
    p, v = _hermite(0, 1, 10, 4, 2.0, 1.0)
    assert 0 < p < 10 and v > 0


def test_path_and_velocity_are_continuous(scene: SceneConfig) -> None:
    m = _motion(scene)
    fps = 240.0
    ts = np.arange(0.0, m.line_end[-1] + 0.5, 1 / fps)
    xy = np.array([m.state(t).xy for t in ts])
    v = np.diff(xy, axis=0) * fps
    speed = np.hypot(*v.T)
    # no teleport: per-sample step bounded (a carry crosses the board in ~0.6 s at most)
    assert speed.max() < 4 * 2 * m.center[0] / 0.6
    # velocity continuity: no large change of velocity between consecutive samples
    dv = np.hypot(*np.diff(v, axis=0).T)
    assert dv.max() < 0.12 * speed.max()
    # and in particular around every phase boundary of every line
    for k in range(m.k):
        g = m.gesture(k)
        for tb in (g.t_tug, g.t_carry, g.t1):
            a, b = np.array(m.state(tb - 1e-4).xy), np.array(m.state(tb + 1e-4).xy)
            assert np.hypot(*(b - a)) < 1.0, (k, tb)


def test_wrap_goes_around_the_outside_of_the_pin(scene: SceneConfig) -> None:
    m = _motion(scene)
    for k in range(m.k - 1):
        g = m.gesture(k)
        a, b, c = m.points[k], m.points[k + 1], m.points[k + 2]
        ts = np.linspace(g.t_carry, g.t1, 50)
        pts = np.array([m.state(t).xy for t in ts])
        r = np.hypot(*(pts - b).T)
        assert np.allclose(r, g.r, atol=1e-6)  # on the circle around pin b
        assert abs(g.sweep) > np.pi / 2
        # consistent with tangent_offset: the thread arrives on one flank, wraps the outer side and
        # leaves from the other flank (offset away from the incoming direction); the fingertip leads
        # the thread round, so it heads for the departure flank
        u_in = (b - a) / np.linalg.norm(b - a)
        u_out = (c - b) / np.linalg.norm(c - b)
        perp = -u_in - np.dot(-u_in, u_out) * u_out
        depart_side = -perp / np.linalg.norm(perp)
        early = pts[len(pts) // 3] - b
        assert np.dot(early, depart_side) > 0, k
        # the arc never cuts through the inside of the V
        inner = (-u_in + u_out) / np.linalg.norm(-u_in + u_out)
        d = (pts - b) / g.r
        assert (d @ inner).max() < 0.999


def test_wrap_ends_at_commit_time_and_poses_follow_the_phases(scene: SceneConfig) -> None:
    m = _motion(scene)
    for k in range(m.k):
        g = m.gesture(k)
        assert g.t0 == m.line_start[k] and g.t1 == m.line_end[k]
        st = m.state(m.line_end[k] - 1e-6)
        assert st.line == k and st.phase == "wrap"
        assert st.xy == pytest.approx(tuple(g.end_xy), abs=1e-3)
        at = m.state(m.line_end[k])  # at the commit time the next gesture starts, from the same point
        assert at.line == k + 1 or at.phase == "after"
        assert at.xy == pytest.approx(tuple(g.end_xy), abs=1e-6)
        after = m.state(m.line_end[k] + 1e-3)
        assert (after.line, after.phase) == ((k + 1, "tug") if k + 1 < m.k else (m.k, "after"))
        poses = [m.state(t).pose for t in np.linspace(g.t0 + 1e-4, g.t1 - 1e-6, 200)]
        order = [p for i, p in enumerate(poses) if i == 0 or p != poses[i - 1]]
        assert (
            order[0] == "tug" and order[1] in ("pinch", "pinch_reach") and order[2:] == ["wrap_a", "wrap_b"]
        )
        shares = np.array([g.t_tug - g.t0, g.t_carry - g.t_tug, g.t1 - g.t_carry]) / (g.t1 - g.t0)
        base = np.array([0.15, 0.60, 0.25])
        assert np.all(np.abs(shares / base - 1) < 0.25)
    assert m.state(0.0).pose == "rest" and m.state(0.0).phase == "before"
    assert m.state(1e6).pose == "rest" and m.state(1e6).phase == "after"


def test_height_lifts_during_the_carry_only(scene: SceneConfig) -> None:
    m = _motion(scene)
    g = m.gesture(2)
    mid = m.state((g.t_tug + g.t_carry) / 2)
    assert mid.phase == "carry" and mid.height > 0.9
    assert m.state((g.t_carry + g.t1) / 2).height == 0.0
    assert m.state(g.t0 + 1e-3).height < 0.2


def test_crossfade_between_poses(scene: SceneConfig) -> None:
    m = _motion(scene)
    g = m.gesture(1)
    st = m.state(g.t_tug + 0.02)
    assert st.prev_pose == "tug" and 0 < st.blend < 1
    st = m.state(g.t_tug + 0.2)
    assert st.prev_pose is None and st.blend == 1.0
    st = m.state(g.t0 + 0.01)
    assert st.prev_pose == "wrap_b" and st.pose == "tug"


def test_variation_is_seeded(scene: SceneConfig) -> None:
    a, b, c = _motion(scene, noise=True), _motion(scene, noise=True), _motion(scene, noise=True, seed=3)
    ts = np.linspace(0.6, 9.0, 40)
    pa = [a.state(t).xy for t in ts]
    assert pa == [b.state(t).xy for t in ts]
    assert pa != [c.state(t).xy for t in ts]
    # tremor stays small: compare with the noise-free path
    q = _motion(scene, noise=False)
    dev = np.hypot(*(np.array(pa) - np.array([q.state(t).xy for t in ts])).T)
    assert dev.max() < 2.0 * a.px_unit * 1.5


def test_last_line_wraps_back_towards_the_board(scene: SceneConfig) -> None:
    m = _motion(scene)
    g = m.gesture(m.k - 1)
    assert isinstance(g, LineGesture)
    assert np.hypot(*(g.end_xy - m.center)) < np.hypot(*(g.b - m.center))


def test_animator_draws_with_crossfade(scene: SceneConfig) -> None:
    geo = scene_geometry(scene, 200, PinNumbering())
    k = len(SEQ) - 1
    start = 0.5 + np.arange(k) * 1.0
    anim = HandAnimator(
        scene.hands,
        geo,
        (scene.output.width, scene.output.height),
        SEQ,
        start,
        start + 1.0,
        sprites=load_hand_set(SET_DIR),
    )
    frames = []
    for t in np.arange(0.0, 4.0, 1 / 30):
        frame = np.zeros((scene.output.height, scene.output.width, 4), np.uint8)
        frame[..., 3] = 255
        st, pl = anim.draw(frame, float(t))
        assert pl.fingertip == pytest.approx(st.xy)
        frames.append(frame[..., :3].max())
    assert min(frames) > 0  # the hand is visible in every frame
    # fingertip of the drawn sprite sits on the planned point
    spr = anim.rig.sprite(pl.side, pl.pose)
    from stringart.render.hand import apply_affine

    assert apply_affine(pl.matrix, spr.fingertip) == pytest.approx(st.xy, abs=1e-6)

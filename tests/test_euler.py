"""Task 5.4: bridges (odd pins, components) + Hierholzer -> one continuous thread."""

from collections import Counter

import cv2
import numpy as np
import pytest

from stringart.config import GeneratorConfig
from stringart.generator.darkness import render_brightness
from stringart.generator.euler import components, degrees, euler_path, hierholzer, plan_bridges
from stringart.generator.linear import matrix_for_config
from stringart.generator.preprocess import PIN_MARGIN_PX, Target, circle_mask
from stringart.generator.refine import line_error, refine
from stringart.geometry.pins import pin_positions_for_image


def _multiset(edges) -> Counter:
    return Counter((min(int(a), int(b)), max(int(a), int(b))) for a, b in edges)


def _walked(seq: list[int]) -> Counter:
    return _multiset(zip(seq[:-1], seq[1:], strict=True))


def _random_graph(n: int, m: int, comps: int, seed: int) -> np.ndarray:
    """m random edges spread over `comps` disjoint pin blocks (duplicates allowed)."""
    rng = np.random.default_rng(seed)
    blocks = np.array_split(rng.permutation(n), comps)
    out = []
    for k in range(m):
        b = blocks[k % comps]
        u, v = rng.choice(b, 2, replace=False)
        out.append((u, v))
    return np.asarray(out)


def _ring_cost(n: int, min_d: int, seed: int):
    rng = np.random.default_rng(seed)
    table = rng.random((n, n))
    table = table + table.T

    def cost(u, v):
        d = np.abs(np.asarray(u) - np.asarray(v))
        ring = np.minimum(d, n - d)
        return np.where(ring >= min_d, table[u, v], np.inf)

    return cost


def test_hierholzer_walks_every_edge_once() -> None:
    edges = np.array([(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0), (1, 2), (2, 5)])
    seq = hierholzer(6, edges)
    assert _walked(seq) == _multiset(edges)
    assert {seq[0], seq[-1]} == {1, 5}  # the two odd pins
    with pytest.raises(ValueError, match="odd"):
        hierholzer(6, np.array([(0, 1), (2, 3), (1, 2), (4, 5), (3, 4), (0, 5), (0, 3), (1, 4)]))
    with pytest.raises(ValueError, match="connected"):
        hierholzer(6, np.array([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]))
    circuit = hierholzer(4, np.array([(0, 1), (1, 2), (2, 3), (3, 0)]), start=2)
    assert circuit[0] == circuit[-1] == 2


@pytest.mark.parametrize("seed", range(6))
def test_bridges_make_any_multigraph_one_thread(seed: int) -> None:
    n = 60
    comps = 1 + seed % 4
    edges = _random_graph(n, 150, comps, seed)
    odd0 = int(np.sum(degrees(n, edges) % 2))
    lab = components(n, edges)
    c0 = len(np.unique(lab[lab >= 0]))
    bridges = plan_bridges(n, edges, _ring_cost(n, 1, seed))
    assert len(bridges) <= odd0 // 2 + c0
    all_edges = np.concatenate([edges, np.asarray(bridges).reshape(-1, 2)])
    seq = hierholzer(n, all_edges)
    assert _walked(seq) == _multiset(all_edges)  # every line, bridges included, exactly once


def test_forbidden_short_chords_are_respected() -> None:
    n, min_d = 40, 8
    edges = _random_graph(n, 90, 3, 7)
    edges = edges[np.minimum(abs(edges[:, 0] - edges[:, 1]), n - abs(edges[:, 0] - edges[:, 1])) >= min_d]
    bridges = plan_bridges(n, edges, _ring_cost(n, min_d, 7))
    for a, b in bridges:
        assert min(abs(a - b), n - abs(a - b)) >= min_d
    seq = hierholzer(n, np.concatenate([edges, np.asarray(bridges).reshape(-1, 2)]))
    assert len(seq) - 1 == len(edges) + len(bridges)


def test_euler_path_on_refined_lines() -> None:
    R, N = 64, 40
    cfg = GeneratorConfig(num_pins=N, resolution=R, min_distance=5, max_lines=150)
    rng = np.random.default_rng(0)
    d = cv2.GaussianBlur(rng.random((R, R)).astype(np.float32), (0, 0), 4)
    d = (d - d.min()) / (d.max() - d.min())
    mask = circle_mask(R)
    target = Target(np.where(mask, d, 0).astype(np.float32), mask.astype(np.float32), mask, (0, 0, R))
    lm = matrix_for_config(cfg, target)
    dd, w = target.darkness.astype(np.float64).ravel(), target.importance.astype(np.float64).ravel()
    x0 = np.zeros(lm.num_lines, dtype=np.int64)
    x0[rng.choice(lm.num_lines, 120, replace=False)] = 1
    x = refine(lm, x0, dd, w, max_lines=150, max_rounds=5).x
    res = euler_path(lm, x, dd, w, start_pin=0)
    assert res.num_lines == int(x.sum()) + len(res.bridges)
    assert len(res.bridges) <= res.odd_before // 2 + res.components_before
    assert np.array_equal(res.x, lm.counts_from_sequence(np.asarray(res.sequence)))
    assert res.error_after == pytest.approx(line_error(lm, res.x, dd, w), rel=1e-9)
    xy = pin_positions_for_image(N, R, cfg.board.pin_numbering, PIN_MARGIN_PX)
    b = render_brightness(xy, res.sequence, R, cfg.thread_opacity)
    assert np.allclose(b, lm.brightness(res.x), atol=1e-6)
    for a, c in zip(res.sequence[:-1], res.sequence[1:], strict=True):
        assert min(abs(a - c), N - abs(a - c)) >= cfg.min_distance


def test_clustered_leftover_odd_pins_are_re_paired_not_detoured() -> None:
    n, min_d = 40, 8
    edges = np.array([(15, p) for p in (0, 1, 2, 3, 20, 30)])  # odd pins 0, 1, 2, 3, 20, 30

    def cost(u, v):
        u, v = np.asarray(u), np.asarray(v)
        d = np.abs(u - v)
        ring = np.minimum(d, n - d)
        c = np.where(np.minimum(u, v) * 100 + np.maximum(u, v) == 2030, 0.0, 1.0)  # (20, 30) first
        return np.where(ring >= min_d, c, np.inf)

    bridges = plan_bridges(n, edges, cost)
    assert len(bridges) == 2  # greedy leaves 0..3 (mutually forbidden); 2-opt avoids a detour
    seq = hierholzer(n, np.concatenate([edges, np.asarray(bridges)]))
    assert len(seq) - 1 == 8

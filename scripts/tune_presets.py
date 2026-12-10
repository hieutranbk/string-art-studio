"""Tune generator presets per pin count by coordinate search (roadmap task 1.9).

Usage (from repo root):
    python scripts/tune_presets.py                       # all pin counts, tests/data images
    python scripts/tune_presets.py --pins 200 240 --passes 1

Score per image = (SSIM + face SSIM) / 2 (SSIM alone when no face is detected), measured on
a uniform-importance target so runs with different importance_strength are comparable.
The preset score is the mean over images. Among values within TIE_TOL of the best score, the
cheapest one is kept (fewer lines, then the value closest to the current one).
Writes configs/generator/portrait_{N}.yaml and outputs/tune/report_{N}.json.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from stringart.config import GeneratorConfig, load_generator_config
from stringart.generator.greedy import solve_greedy
from stringart.generator.metrics import compute_metrics
from stringart.generator.preprocess import Target, load_image, preprocess

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TIE_TOL = 0.002

# search space per pin count; max_lines brackets docs/03 §4.6
MAX_LINES = {
    200: [3000, 3500, 4000, 4500],
    240: [3500, 4000, 4500, 5000],
    300: [4000, 4500, 5000, 5500],
    360: [4500, 5000, 5500, 6000],
    400: [5000, 5500, 6000, 6500],
}
LINE_WEIGHT = [25, 32, 40, 46, 55, 65]
MIN_DISTANCE_FRAC = [0.05, 0.075, 0.125]
IMPORTANCE = [1.0, 2.0, 4.0, 6.0]


class Evaluator:
    """Runs (config, image) pairs with caching of targets and scores."""

    def __init__(self, images: list[Path], base: GeneratorConfig) -> None:
        self.images = images
        self.rgb = {p: load_image(p) for p in images}
        self.base = base
        self._targets: dict[tuple[Path, float], Target] = {}
        self._eval: dict[Path, Target] = {}
        self._scores: dict[str, tuple[float, list[dict]]] = {}

    def _target(self, p: Path, cfg: GeneratorConfig) -> Target:
        key = (p, cfg.preprocess.importance_strength)
        if key not in self._targets:
            self._targets[key] = preprocess(self.rgb[p], cfg)
        if p not in self._eval:
            t = self._targets[key]
            self._eval[p] = replace(t, importance=t.mask.astype(np.float32))
        return self._targets[key]

    def score(self, cfg: GeneratorConfig) -> tuple[float, list[dict]]:
        key = cfg.model_dump_json()
        if key in self._scores:
            return self._scores[key]
        rows = []
        for p in self.images:
            target = self._target(p, cfg)
            res = solve_greedy(target, cfg)
            m = compute_metrics(self._eval[p], res.brightness)
            s = m.ssim if m.face_ssim is None else 0.5 * (m.ssim + m.face_ssim)
            rows.append(
                {
                    "image": p.name,
                    "score": s,
                    "ssim": m.ssim,
                    "face_ssim": m.face_ssim,
                    "mse": m.mse,
                    "lines": res.num_lines,
                    "elapsed_s": res.elapsed_s,
                }
            )
        total = float(np.mean([r["score"] for r in rows]))
        self._scores[key] = (total, rows)
        return total, rows


def with_param(cfg: GeneratorConfig, name: str, value: float) -> GeneratorConfig:
    if name == "importance_strength":
        return cfg.model_copy(update={"preprocess": cfg.preprocess.model_copy(update={name: value})})
    return cfg.model_copy(update={name: value})


def get_param(cfg: GeneratorConfig, name: str) -> float:
    return cfg.preprocess.importance_strength if name == "importance_strength" else getattr(cfg, name)


def tune(n: int, ev: Evaluator, passes: int, log: list[str]) -> tuple[GeneratorConfig, float, list[dict]]:
    space = {
        "line_weight": LINE_WEIGHT,
        "max_lines": MAX_LINES[n],
        "min_distance": sorted({max(2, round(f * n)) for f in MIN_DISTANCE_FRAC}),
        "importance_strength": IMPORTANCE,
    }
    cfg = ev.base.model_copy(
        update={
            "num_pins": n,
            "max_lines": MAX_LINES[n][len(MAX_LINES[n]) // 2],
            "min_distance": round(0.075 * n),
        }
    )
    best, _ = ev.score(cfg)
    for k in range(passes):
        for name, values in space.items():
            current = get_param(cfg, name)
            results = []
            for v in values:
                s, _ = ev.score(with_param(cfg, name, v))
                results.append((v, s))
            top = max(s for _, s in results)
            ok = [(v, s) for v, s in results if s >= top - TIE_TOL]
            if name == "max_lines":
                v_best, s_best = min(ok, key=lambda vs: vs[0])
            else:
                v_best, s_best = min(ok, key=lambda vs, c=current: abs(vs[0] - c))
            cfg, best = with_param(cfg, name, v_best), s_best
            msg = f"N={n} pass {k + 1} {name}: " + ", ".join(f"{v}->{s:.4f}" for v, s in results)
            msg += f" | pick {v_best} ({best:.4f})"
            print(msg, flush=True)
            log.append(msg)
    total, rows = ev.score(cfg)
    return cfg, total, rows


def write_preset(
    cfg: GeneratorConfig, score: float, rows: list[dict], images: list[Path], path: Path
) -> None:
    header = [
        f"# Portrait preset for {cfg.num_pins} pins: tuned by scripts/tune_presets.py (roadmap task 1.9)",
        f"# Images: {', '.join(p.name for p in images)}",
        f"# Mean score (SSIM + face SSIM)/2 = {score:.4f}; "
        f"mean SSIM = {np.mean([r['ssim'] for r in rows]):.4f}",
        "# Re-tune when the test image set changes. See docs/benchmarks.md.",
    ]
    body = yaml.safe_dump(cfg.model_dump(), sort_keys=False, allow_unicode=True)
    path.write_text("\n".join(header) + "\n" + body, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pins", type=int, nargs="+", default=sorted(MAX_LINES))
    ap.add_argument("--images", type=Path, default=ROOT / "tests" / "data")
    ap.add_argument("--base", type=Path, default=ROOT / "configs" / "generator" / "default.yaml")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "configs" / "generator")
    ap.add_argument("--report", type=Path, default=ROOT / "outputs" / "tune")
    args = ap.parse_args()

    images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    base = load_generator_config(args.base)
    base = base.model_copy(update={"preprocess": base.preprocess.model_copy(update={"auto_crop": "face"})})
    args.report.mkdir(parents=True, exist_ok=True)
    ev = Evaluator(images, base)
    for n in args.pins:
        t0 = time.perf_counter()
        log: list[str] = []
        cfg, score, rows = tune(n, ev, args.passes, log)
        write_preset(cfg, score, rows, images, args.out / f"portrait_{n}.yaml")
        report = {
            "num_pins": n,
            "score": score,
            "config": cfg.model_dump(),
            "per_image": rows,
            "log": log,
            "elapsed_s": time.perf_counter() - t0,
        }
        (args.report / f"report_{n}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"N={n}: score {score:.4f} in {report['elapsed_s']:.0f}s -> portrait_{n}.yaml", flush=True)


if __name__ == "__main__":
    main()

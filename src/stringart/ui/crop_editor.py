"""Manual square crop editor (task 4.1 feedback): a fixed square frame (with the board circle) over the
image; mouse wheel zooms around the pointer, dragging moves the image under the frame.

A `gr.HTML` component with a canvas. Both directions use its value (custom props do not reach the
template in Gradio 6.33): Python sends `image_value(rgb)` = JSON {"img": data URL}; the editor answers
with "cx,cy,size" (frame centre in 0..1 of the image width / height, frame side in 0..1 of the image's
shorter side), the same fractions as `logic.manual_crop_box`.
"""

from __future__ import annotations

import base64
import io

import numpy as np

EDITOR_PX = 480  # canvas resolution (CSS scales it to the column width)
FRAME_SHARE = 0.84  # frame side / canvas side
MAX_ZOOM = 20.0  # x the zoom where the frame spans the image's shorter side
DATA_URL_SIDE = 1280  # the image is downscaled to this longest side for the browser

HTML_TEMPLATE = """
<div class="sa-crop">
  <canvas width="EDITOR_PX" height="EDITOR_PX" tabindex="0"></canvas>
  <div class="sa-hint">Lăn chuột: phóng to / thu nhỏ · Kéo: di chuyển ảnh · Nhấp đúp: vừa khung</div>
</div>
"""

CSS_TEMPLATE = """
.sa-crop { display: flex; flex-direction: column; align-items: center; gap: 6px; }
.sa-crop canvas { width: 100%; max-width: EDITOR_PXpx; aspect-ratio: 1; border-radius: 8px;
  background: #1f1f1f; cursor: grab; touch-action: none; }
.sa-crop canvas.dragging { cursor: grabbing; }
.sa-hint { font-size: 12px; opacity: 0.75; text-align: center; }
"""

JS_ON_LOAD = """
const canvas = element.querySelector('canvas');
const ctx = canvas.getContext('2d');
const S = canvas.width, F = S * FRAME_SHARE, f0 = (S - F) / 2;
let img = null, W = 0, H = 0, scale = 1, ox = 0, oy = 0, src = null, timer = null, drag = null;

const minScale = () => F / Math.min(W, H);
function clamp() {
  scale = Math.min(Math.max(scale, minScale()), minScale() * MAX_ZOOM);
  ox = Math.min(f0, Math.max(f0 + F - W * scale, ox));  // the image always covers the frame
  oy = Math.min(f0, Math.max(f0 + F - H * scale, oy));
}
function draw() {
  ctx.fillStyle = '#1f1f1f';
  ctx.fillRect(0, 0, S, S);
  if (!img) {
    ctx.fillStyle = '#aaa'; ctx.font = '16px sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('Tải ảnh lên để chỉnh khung crop', S / 2, S / 2);
    return;
  }
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, ox, oy, W * scale, H * scale);
  ctx.save();
  ctx.fillStyle = 'rgba(0, 0, 0, 0.55)';  // dim everything outside the board circle
  ctx.beginPath(); ctx.rect(0, 0, S, S); ctx.arc(S / 2, S / 2, F / 2, 0, 2 * Math.PI);
  ctx.fill('evenodd');
  ctx.restore();
  ctx.lineWidth = 2;
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)'; ctx.strokeRect(f0, f0, F, F);
  ctx.strokeStyle = '#f0c850'; ctx.beginPath(); ctx.arc(S / 2, S / 2, F / 2, 0, 2 * Math.PI); ctx.stroke();
}
function value() {
  const cx = (S / 2 - ox) / scale / W, cy = (S / 2 - oy) / scale / H;
  const size = F / scale / Math.min(W, H);
  return cx.toFixed(5) + ',' + cy.toFixed(5) + ',' + size.toFixed(5);
}
function emit(now) {
  clearTimeout(timer);
  const send = () => { props.value = value(); trigger('change'); };
  if (now) send(); else timer = setTimeout(send, 200);
}
function fit() {  // largest centred square
  scale = minScale(); ox = (S - W * scale) / 2; oy = (S - H * scale) / 2; clamp();
}
function fromValue(v) {
  const p = String(v || '').split(',').map(Number);
  if (p.length !== 3 || p.some(x => !isFinite(x)) || p[2] <= 0) return false;
  scale = F / (p[2] * Math.min(W, H));
  ox = S / 2 - p[0] * W * scale; oy = S / 2 - p[1] * H * scale;
  clamp();
  return true;
}
function load() {
  const v = String(props.value || '');
  if (!v.startsWith('{')) {  // our own crop echo, or cleared
    if (!v && src !== null) { img = null; src = null; draw(); }
    return;
  }
  let msg;
  try { msg = JSON.parse(v); } catch (err) { return; }
  if (!msg.img) { img = null; src = null; draw(); return; }
  if (msg.img === src) return;
  src = msg.img;
  const im = new Image();
  im.onload = () => {
    img = im; W = im.naturalWidth; H = im.naturalHeight;
    if (!fromValue(msg.crop)) fit();
    draw(); emit(true);
  };
  im.src = src;
}
function point(e) {
  const r = canvas.getBoundingClientRect();
  return [(e.clientX - r.left) * S / r.width, (e.clientY - r.top) * S / r.height];
}
canvas.addEventListener('wheel', e => {
  if (!img) return;
  e.preventDefault();
  const [px, py] = point(e);
  const old = scale;
  scale = scale * Math.exp(-e.deltaY * 0.0015);
  clamp();
  const k = scale / old;  // zoom around the pointer
  ox = px - (px - ox) * k; oy = py - (py - oy) * k;
  clamp(); draw(); emit(false);
}, { passive: false });
canvas.addEventListener('pointerdown', e => {
  if (!img) return;
  canvas.setPointerCapture(e.pointerId);
  canvas.classList.add('dragging');
  drag = point(e);
});
canvas.addEventListener('pointermove', e => {
  if (!drag) return;
  const [px, py] = point(e);
  ox += px - drag[0]; oy += py - drag[1]; drag = [px, py];
  clamp(); draw();
});
const end = e => {
  if (!drag) return;
  drag = null; canvas.classList.remove('dragging'); emit(true);
};
canvas.addEventListener('pointerup', end);
canvas.addEventListener('pointercancel', end);
canvas.addEventListener('dblclick', () => { if (img) { fit(); draw(); emit(true); } });
watch('value', load);
load();
"""


def html_template() -> str:
    """Component HTML with the canvas size filled in."""
    return HTML_TEMPLATE.replace("EDITOR_PX", str(EDITOR_PX))


def css_template() -> str:
    """Component CSS with the canvas size filled in."""
    return CSS_TEMPLATE.replace("EDITOR_PX", str(EDITOR_PX))


def editor_js() -> str:
    """The component's js_on_load with the module constants filled in."""
    return JS_ON_LOAD.replace("FRAME_SHARE", repr(FRAME_SHARE)).replace("MAX_ZOOM", repr(MAX_ZOOM))


def image_data_url(rgb: np.ndarray, max_side: int = DATA_URL_SIDE) -> str:
    """uint8 RGB -> JPEG data URL, downscaled to `max_side` (the crop fractions do not depend on it)."""
    from PIL import Image

    im = Image.fromarray(np.asarray(rgb, np.uint8)[..., :3])
    k = max_side / max(im.size)
    if k < 1:
        im = im.resize((max(round(im.width * k), 1), max(round(im.height * k), 1)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def image_value(rgb: np.ndarray | None) -> str:
    """Editor value that loads `rgb` (empty string clears the editor)."""
    import json

    return "" if rgb is None else json.dumps({"img": image_data_url(rgb)})


def parse_value(value: object) -> tuple[float, float, float] | None:
    """Editor value "cx,cy,size" -> fractions (None when empty / invalid)."""
    try:
        cx, cy, size = (float(v) for v in str(value or "").split(","))
    except ValueError:
        return None
    if not (np.isfinite([cx, cy, size]).all() and size > 0):
        return None
    return cx, cy, size

"""Genera una página HTML autocontenida para anotar el centro de cada cruz en las
60 imágenes del piloto (sin metadatos visibles). Las anotaciones se guardan en el
navegador y se exportan a JSON (`cross_points.json`), que lee el piloto 1B.
"""

from __future__ import annotations

import base64
import json

import pandas as pd

from .labels import PILOT_DIR
from .sample import SAMPLE_CSV

HTML_PATH = PILOT_DIR / "anotar_cruces.html"

TEMPLATE = r"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><title>Anotar cruces · piloto BUS-BRA</title>
<style>
body{font-family:sans-serif;margin:10px;background:#222;color:#eee}
#bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:8px}
button{padding:4px 10px} canvas{border:1px solid #666;cursor:crosshair;image-rendering:pixelated}
.k{color:#9cf} #status{color:#cf9}
</style></head><body>
<div id="bar">
<button id="prev">&larr; Anterior</button><b id="title"></b><button id="next">Siguiente &rarr;</button>
Zoom <input id="zoom" type="range" min="1" max="4" step="0.5" value="2">
<label><input type="checkbox" id="doubt"> dudosa</label>
<button id="export">Exportar JSON</button> <input type="file" id="import" accept=".json">
<span id="status"></span>
</div>
<div class="k">Clic: centro de una <b>cruz</b> (rojo) · Mayús+clic: otro símbolo junto a la lesión, p. ej. dígito
o asterisco (amarillo) · Clic derecho: borrar el punto más cercano · Teclas: &larr;/&rarr; navegar, Z deshacer.
Si una imagen no tiene cruces, no marques nada y pasa a la siguiente (cuenta como revisada).</div>
<canvas id="cv"></canvas>
<script>
const IMAGES = __IMAGES__;
const KEY = "bus_bra_pilot_cross_points_v1";
let state = JSON.parse(localStorage.getItem(KEY) || "{}");
let idx = 0; const cv = document.getElementById("cv"), ctx = cv.getContext("2d"); let img = new Image();
function cur(){ const id = IMAGES[idx].id; state[id] = state[id] || {points:[], doubt:false, seen:false}; return state[id]; }
function save(){ localStorage.setItem(KEY, JSON.stringify(state));
  const seen = IMAGES.filter(i => state[i.id] && state[i.id].seen).length;
  document.getElementById("status").textContent = `revisadas ${seen}/${IMAGES.length}`; }
function draw(){ const z = +document.getElementById("zoom").value; cv.width = img.width*z; cv.height = img.height*z;
  ctx.imageSmoothingEnabled = false; ctx.drawImage(img,0,0,cv.width,cv.height);
  for (const p of cur().points){ ctx.strokeStyle = p.kind==="cruz" ? "#f33" : "#fd0"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(p.x*z, p.y*z, 7, 0, 7); ctx.stroke(); } }
function show(){ const r = cur(); r.seen = true; save();
  document.getElementById("title").textContent = `${IMAGES[idx].id}  (${idx+1}/${IMAGES.length})`;
  document.getElementById("doubt").checked = r.doubt; img = new Image(); img.onload = draw; img.src = IMAGES[idx].src; }
cv.addEventListener("click", e => { const z = +document.getElementById("zoom").value, b = cv.getBoundingClientRect();
  cur().points.push({x:(e.clientX-b.left)/z, y:(e.clientY-b.top)/z, kind: e.shiftKey ? "otro" : "cruz"}); save(); draw(); });
cv.addEventListener("contextmenu", e => { e.preventDefault(); const z = +document.getElementById("zoom").value,
  b = cv.getBoundingClientRect(), x = (e.clientX-b.left)/z, y = (e.clientY-b.top)/z, pts = cur().points;
  if (!pts.length) return; let k = 0; pts.forEach((p,i)=>{ if ((p.x-x)**2+(p.y-y)**2 < (pts[k].x-x)**2+(pts[k].y-y)**2) k=i; });
  pts.splice(k,1); save(); draw(); });
document.getElementById("doubt").onchange = e => { cur().doubt = e.target.checked; save(); };
document.getElementById("zoom").oninput = draw;
document.getElementById("prev").onclick = () => { if (idx>0){ idx--; show(); } };
document.getElementById("next").onclick = () => { if (idx<IMAGES.length-1){ idx++; show(); } };
document.addEventListener("keydown", e => { if (e.key==="ArrowRight") document.getElementById("next").click();
  if (e.key==="ArrowLeft") document.getElementById("prev").click();
  if (e.key==="z"||e.key==="Z"){ cur().points.pop(); save(); draw(); } });
document.getElementById("export").onclick = () => { const blob = new Blob([JSON.stringify(state,null,1)], {type:"application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "cross_points.json"; a.click(); };
document.getElementById("import").onchange = e => { const f = e.target.files[0]; if (!f) return; const rd = new FileReader();
  rd.onload = () => { state = JSON.parse(rd.result); save(); show(); }; rd.readAsText(f); };
show();
</script></body></html>
"""


def main() -> None:
    sample = pd.read_csv(SAMPLE_CSV)
    images = []
    for pilot_id in sample["pilot_id"]:
        data = (PILOT_DIR / "images_original" / f"{pilot_id}.png").read_bytes()
        images.append({"id": pilot_id, "src": "data:image/png;base64," + base64.b64encode(data).decode("ascii")})
    HTML_PATH.write_text(TEMPLATE.replace("__IMAGES__", json.dumps(images)), encoding="utf-8")
    print(f"-> {HTML_PATH}")


if __name__ == "__main__":
    main()

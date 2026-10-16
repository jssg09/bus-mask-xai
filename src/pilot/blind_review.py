"""Revisión visual a ciego del residuo (piloto 1B, partición de desarrollo).

Muestra el tratamiento desplegable completo, T+R con telea: imágenes con cruces
(borradas con los puntos anotados + ediciones de relleno aleatorias) mezcladas con
imágenes sin cruces que solo reciben R. Orden aleatorio y sin original: el revisor
no puede saber dónde había cruces. Por imagen se registra residuo de cruz, residuo
de otros símbolos y artefacto visible. La clave queda aparte.
"""

from __future__ import annotations

import base64
import json
import zlib

import cv2
import numpy as np
import pandas as pd

from src.data import busbra_io

from .cross_treatment import mark_mask_from_points, treat_with_random_edits
from .labels import PILOT_DIR
from .real_treatment import POINTS_JSON
from .sample import SAMPLE_CSV

SEED = 20261016
METHOD = "telea"
OUT_DIR = PILOT_DIR / "blind_review"

TEMPLATE = r"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><title>Revisión ciega de residuo · piloto BUS-BRA</title>
<style>
body{font-family:sans-serif;margin:10px;background:#222;color:#eee} #bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.q{margin:6px 0} .q button{margin-right:4px} .on{background:#3a7;color:#fff} canvas{border:1px solid #666;image-rendering:pixelated}
#status{color:#cf9}
</style></head><body>
<div id="bar"><button id="prev">&larr;</button><b id="title"></b><button id="next">&rarr;</button>
Zoom <input id="zoom" type="range" min="1" max="4" step="0.5" value="2">
<button id="export">Exportar JSON</button><input type="file" id="import" accept=".json"><span id="status"></span></div>
<div class="q">¿Queda alguna <b>cruz</b> o parte de una cruz? <span data-q="cruz"></span></div>
<div class="q">¿Quedan <b>dígitos/asteriscos</b> de medida junto a la lesión? <span data-q="simbolo"></span></div>
<div class="q">¿Ves algún <b>artefacto de edición</b> (mancha lisa, halo, borde raro)? <span data-q="artefacto"></span></div>
<div>Clic en la imagen: marca dónde está el residuo o artefacto (opcional). Clic derecho borra.</div>
<canvas id="cv"></canvas>
<script>
const IMAGES = __IMAGES__; const KEY = "bus_bra_pilot_blind_review_v1"; const OPTS = ["sí","no","dudoso"];
let state = JSON.parse(localStorage.getItem(KEY) || "{}"), idx = 0, img = new Image();
const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
function cur(){ const id = IMAGES[idx].id; state[id] = state[id] || {cruz:null, simbolo:null, artefacto:null, points:[]}; return state[id]; }
function save(){ localStorage.setItem(KEY, JSON.stringify(state));
  const done = IMAGES.filter(i => state[i.id] && state[i.id].cruz && state[i.id].simbolo && state[i.id].artefacto).length;
  document.getElementById("status").textContent = `completas ${done}/${IMAGES.length}`; }
function buttons(){ document.querySelectorAll("[data-q]").forEach(sp => { sp.innerHTML = ""; const q = sp.dataset.q;
  OPTS.forEach(o => { const b = document.createElement("button"); b.textContent = o; if (cur()[q] === o) b.className = "on";
    b.onclick = () => { cur()[q] = o; save(); buttons(); }; sp.appendChild(b); }); }); }
function draw(){ const z = +document.getElementById("zoom").value; cv.width = img.width*z; cv.height = img.height*z;
  ctx.imageSmoothingEnabled = false; ctx.drawImage(img,0,0,cv.width,cv.height); ctx.strokeStyle = "#0cf";
  for (const p of cur().points){ ctx.beginPath(); ctx.arc(p.x*z,p.y*z,8,0,7); ctx.stroke(); } }
function show(){ document.getElementById("title").textContent = `${IMAGES[idx].id} (${idx+1}/${IMAGES.length})`;
  buttons(); save(); img = new Image(); img.onload = draw; img.src = IMAGES[idx].src; }
cv.addEventListener("click", e => { const z = +document.getElementById("zoom").value, b = cv.getBoundingClientRect();
  cur().points.push({x:(e.clientX-b.left)/z, y:(e.clientY-b.top)/z}); save(); draw(); });
cv.addEventListener("contextmenu", e => { e.preventDefault(); cur().points.pop(); save(); draw(); });
document.getElementById("zoom").oninput = draw;
document.getElementById("prev").onclick = () => { if (idx>0){ idx--; show(); } };
document.getElementById("next").onclick = () => { if (idx<IMAGES.length-1){ idx++; show(); } };
document.addEventListener("keydown", e => { if (e.key==="ArrowRight") document.getElementById("next").click();
  if (e.key==="ArrowLeft") document.getElementById("prev").click(); });
document.getElementById("export").onclick = () => { const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(state,null,1)], {type:"application/json"}));
  a.download = "blind_review.json"; a.click(); };
document.getElementById("import").onchange = e => { const rd = new FileReader();
  rd.onload = () => { state = JSON.parse(rd.result); save(); show(); }; rd.readAsText(e.target.files[0]); };
show();
</script></body></html>
"""


def main() -> None:
    root = busbra_io.default_busbra_root()
    annotations = json.loads(POINTS_JSON.read_text(encoding="utf-8"))
    sample = pd.read_csv(SAMPLE_CSV).query("split == 'desarrollo'").reset_index(drop=True)
    order = np.random.default_rng(SEED).permutation(len(sample))
    images_dir = OUT_DIR / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    key_rows, embedded = [], []
    for k, i in enumerate(order):
        row = sample.loc[i]
        review_id = f"R{k + 1:02d}"
        image = cv2.imread(str(root / "Images" / f"{row['ID']}.png"), cv2.IMREAD_GRAYSCALE)
        ann = annotations[row["pilot_id"]]["points"]
        marks, _ = mark_mask_from_points(image, [(a["x"], a["y"]) for a in ann], kinds=[a["kind"] for a in ann])
        rng = np.random.default_rng(zlib.crc32(f"{row['ID']}|R|{SEED}".encode()))
        treated, edits = treat_with_random_edits(image, marks, rng, METHOD)
        cv2.imwrite(str(images_dir / f"{review_id}.png"), treated)
        cv2.imwrite(str(images_dir / f"{review_id}_mascara_editada.png"), edits.astype(np.uint8) * 255)
        key_rows.append({"review_id": review_id, "pilot_id": row["pilot_id"], "ID": row["ID"], "Device": row["Device"],
                         "Pathology": row["Pathology"], "cruces": row["cruces"], "n_puntos": len(ann),
                         "px_marcas": int(marks.sum()), "px_editados": int(edits.sum())})
        data = (images_dir / f"{review_id}.png").read_bytes()
        embedded.append({"id": review_id, "src": "data:image/png;base64," + base64.b64encode(data).decode("ascii")})

    pd.DataFrame(key_rows).to_csv(OUT_DIR / "key_NO_ABRIR_hasta_revisar.csv", index=False)
    (OUT_DIR / "revisar_residuo.html").write_text(TEMPLATE.replace("__IMAGES__", json.dumps(embedded)), encoding="utf-8")
    print(f"{len(key_rows)} imágenes -> {OUT_DIR / 'revisar_residuo.html'}")


if __name__ == "__main__":
    main()

"""Verificación manual a ciego de las etiquetas de cruces asistidas por IA.

Pedida por la directora: revisar a mano todas las imágenes que la IA clasificó «sin
cruces» (221) o «ambiguas» (14). Para que el revisor no conozca la etiqueta de la IA,
se mezclan con imágenes clasificadas «con cruces» (señuelos), emparejadas por
dispositivo con las anteriores salvo U-Systems, que no tiene ninguna con cruces.
El revisor aplica el mismo criterio que se dio a la IA. Las imágenes son las
originales, sin máscara ni metadatos, con nombre anónimo y en orden aleatorio.

    python -m src.pilot.label_verification prepare
    python -m src.pilot.label_verification analyze <verificacion_cruces.csv>
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import busbra_io
from src.data.hashing import sha256_of_file

from .labels import PILOT_DIR, load_labeled_metadata

SEED = 20261116
N_DECOYS = 65
OUT_DIR = PILOT_DIR / "label_verification"
KEY_CSV = OUT_DIR / "key_NO_ABRIR_hasta_verificar.csv"
HTML_DIR = busbra_io.REPO_ROOT.parent / "outputs" / "verificacion_cruces"
HTML_NAME = "verificacion_cruces.html"
STORAGE_KEY = "verificacion_cruces_v1"
OPTIONS = ["si", "no", "ambiguo"]


def select_sample(meta: pd.DataFrame, n_decoys: int = N_DECOYS, seed: int = SEED) -> pd.DataFrame:
    """Todas las «no» y «ambiguo» de la IA más señuelos «si» emparejados por dispositivo."""
    target = meta[meta["cruces"].isin(["no", "ambiguo"])]
    pool = meta[meta["cruces"] == "si"]
    rng = np.random.default_rng(seed)
    weights = target[target["Device"].isin(pool["Device"].unique())]["Device"].value_counts()
    quota = (weights / weights.sum() * n_decoys).round().astype(int)
    quota.iloc[0] += n_decoys - quota.sum()
    decoys = [pool[pool["Device"] == device].sample(n=int(n), random_state=int(rng.integers(2**31)))
              for device, n in quota.items()]
    sample = pd.concat([target.assign(senuelo=False), *(d.assign(senuelo=True) for d in decoys)])
    sample = sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    sample.insert(0, "verify_id", [f"V{i + 1:03d}" for i in range(len(sample))])
    return sample[["verify_id", "ID", "Case", "Device", "Pathology", "cruces", "senuelo"]].rename(columns={"cruces": "cruces_ia"})


TEMPLATE = r"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><title>Verificación ciega de cruces · BUS-BRA</title>
<style>
body{font-family:sans-serif;margin:10px;background:#1e1e1e;color:#eee}
#bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:6px}
.crit{background:#2b2b2b;padding:6px 10px;border-radius:4px;font-size:14px;max-width:1100px}
.ans button{font-size:16px;padding:6px 14px;margin-right:6px} .on{background:#3a7;color:#fff}
#status{color:#cf9} #wrap{overflow:auto;max-height:78vh;border:1px solid #555;display:inline-block}
img{display:block;image-rendering:pixelated} textarea{width:420px;height:34px;vertical-align:middle}
</style></head><body>
<div class="crit"><b>Criterio.</b> <b>Sí</b>: hay al menos una cruz de delimitación reconocible (+, X o asterisco),
aunque sea tenue o esté parcialmente cortada. <b>No</b>: no se ve ninguna cruz; el texto, las flechas o las marcas de
escala no cuentan por sí solos. <b>Ambiguo</b>: no puedes confirmar si hay cruz o qué forma tiene.
Valora solo la presencia visible de cruces, no la lesión ni el diagnóstico.
Atajos: <b>1</b> Sí · <b>2</b> No · <b>3</b> Ambiguo · flechas para moverte. Se guarda solo en este navegador:
exporta el CSV al terminar (y de vez en cuando como copia).</div>
<div id="bar"><button id="prev">&larr;</button><b id="title"></b><button id="next">&rarr;</button>
<button id="pending">Siguiente sin responder</button>
Zoom <input id="zoom" type="range" min="1" max="4" step="0.5" value="1">
<label><input type="checkbox" id="enh"> Realzar contraste</label>
<button id="csv">Exportar CSV</button><button id="json">Exportar copia</button>
<label>Cargar copia <input type="file" id="import" accept=".json"></label><span id="status"></span></div>
<div class="ans" id="ans"></div>
<div style="margin:6px 0">Nota (opcional): <textarea id="note"></textarea></div>
<div id="wrap"><img id="im"></div>
<script>
const IMAGES = __IMAGES__, KEY = "__STORAGE_KEY__", OPTS = __OPTIONS__, LABEL = {si:"Sí", no:"No", ambiguo:"Ambiguo"};
let state = JSON.parse(localStorage.getItem(KEY) || "{}"), idx = 0;
const im = document.getElementById("im");
function cur(){ const id = IMAGES[idx].id; state[id] = state[id] || {clasificacion:null, nota:"", t:null}; return state[id]; }
function save(){ localStorage.setItem(KEY, JSON.stringify(state));
  const done = IMAGES.filter(i => state[i.id] && state[i.id].clasificacion).length;
  document.getElementById("status").textContent = `respondidas ${done}/${IMAGES.length}`; }
function buttons(){ const sp = document.getElementById("ans"); sp.innerHTML = "";
  OPTS.forEach((o, k) => { const b = document.createElement("button"); b.textContent = `${k+1} · ${LABEL[o]}`;
    if (cur().clasificacion === o) b.className = "on"; b.onclick = () => answer(o); sp.appendChild(b); }); }
function answer(o){ cur().clasificacion = o; cur().t = new Date().toISOString(); save(); buttons();
  if (idx < IMAGES.length - 1) { idx++; show(); } }
function zoom(){ const z = +document.getElementById("zoom").value; im.style.width = (im.naturalWidth * z) + "px";
  im.style.filter = document.getElementById("enh").checked ? "contrast(1.8) brightness(1.15)" : "none"; }
function show(){ document.getElementById("title").textContent = `${IMAGES[idx].id} (${idx+1}/${IMAGES.length})`;
  document.getElementById("note").value = cur().nota || ""; buttons(); save(); im.onload = zoom; im.src = IMAGES[idx].src; }
document.getElementById("note").oninput = e => { cur().nota = e.target.value; save(); };
document.getElementById("zoom").oninput = zoom; document.getElementById("enh").onchange = zoom;
document.getElementById("prev").onclick = () => { if (idx > 0) { idx--; show(); } };
document.getElementById("next").onclick = () => { if (idx < IMAGES.length - 1) { idx++; show(); } };
document.getElementById("pending").onclick = () => { const k = IMAGES.findIndex(i => !(state[i.id] && state[i.id].clasificacion));
  if (k >= 0) { idx = k; show(); } };
document.addEventListener("keydown", e => { if (e.target.tagName === "TEXTAREA") return;
  if (e.key === "ArrowRight") document.getElementById("next").click();
  if (e.key === "ArrowLeft") document.getElementById("prev").click();
  if (["1","2","3"].includes(e.key)) answer(OPTS[+e.key - 1]); });
function download(name, text, type){ const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], {type})); a.download = name; a.click(); }
document.getElementById("csv").onclick = () => { const rows = ["verify_id,clasificacion,nota,fecha"];
  IMAGES.forEach(i => { const s = state[i.id] || {}; const nota = (s.nota || "").replace(/"/g, '""');
    rows.push(`${i.id},${s.clasificacion || ""},"${nota}",${s.t || ""}`); });
  download("verificacion_cruces.csv", rows.join("\n"), "text/csv"); };
document.getElementById("json").onclick = () => download("verificacion_cruces_copia.json", JSON.stringify(state, null, 1), "application/json");
document.getElementById("import").onchange = e => { const rd = new FileReader();
  rd.onload = () => { state = JSON.parse(rd.result); save(); show(); }; rd.readAsText(e.target.files[0]); };
show();
</script></body></html>
"""


def build_html(images: list[tuple[str, bytes]]) -> str:
    embedded = [{"id": vid, "src": "data:image/png;base64," + base64.b64encode(data).decode("ascii")} for vid, data in images]
    return (TEMPLATE.replace("__IMAGES__", json.dumps(embedded))
            .replace("__STORAGE_KEY__", STORAGE_KEY).replace("__OPTIONS__", json.dumps(OPTIONS)))


def prepare() -> None:
    root = busbra_io.default_busbra_root()
    sample = select_sample(load_labeled_metadata())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HTML_DIR.mkdir(parents=True, exist_ok=True)
    sample.to_csv(KEY_CSV, index=False)
    images = [(row.verify_id, (root / "Images" / f"{row.ID}.png").read_bytes()) for row in sample.itertuples()]
    html_path = HTML_DIR / HTML_NAME
    html_path.write_text(build_html(images), encoding="utf-8")
    (OUT_DIR / "provenance.json").write_text(json.dumps({
        "seed": SEED, "n_imagenes": len(sample), "n_senuelos": int(sample["senuelo"].sum()),
        "por_etiqueta_ia": sample["cruces_ia"].value_counts().to_dict(),
        "cross_labels_sha256": sha256_of_file(PILOT_DIR / "cross_labels.csv"),
        "html": html_path.name, "html_sha256": sha256_of_file(html_path),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(sample)} imágenes ({int(sample['senuelo'].sum())} señuelos) -> {html_path}")
    print(pd.crosstab(sample["Device"], sample["cruces_ia"]))


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    """IC 95 % de Wilson para una proporción."""
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return [float(centre - half), float(centre + half)]


def analyze(review_csv: Path) -> dict:
    key = pd.read_csv(KEY_CSV)
    review = pd.read_csv(review_csv, dtype={"clasificacion": str}, keep_default_na=False)
    merged = key.merge(review, on="verify_id", how="left", validate="one_to_one")
    missing = merged["clasificacion"].isin(["", np.nan]).sum()
    if missing:
        raise ValueError(f"Faltan {missing} respuestas en {review_csv}")
    merged.to_csv(OUT_DIR / "resultado_por_imagen.csv", index=False)
    table = pd.crosstab(merged["cruces_ia"], merged["clasificacion"])
    by_device = pd.crosstab([merged["Device"], merged["cruces_ia"]], merged["clasificacion"])
    by_device.to_csv(OUT_DIR / "tabla_por_dispositivo.csv")
    discord = merged[merged["cruces_ia"] != merged["clasificacion"]]
    discord[["verify_id", "ID", "Case", "Device", "Pathology", "cruces_ia", "clasificacion", "nota"]].to_csv(
        OUT_DIR / "discordancias.csv", index=False)
    no_ia = merged["cruces_ia"] == "no"
    n_no, k_no = int(no_ia.sum()), int((no_ia & (merged["clasificacion"] == "no")).sum())
    n_dec, k_dec = int(merged["senuelo"].sum()), int((merged["senuelo"] & (merged["clasificacion"] == "si")).sum())
    dates = pd.to_datetime(merged["fecha"], utc=True)
    out = {
        "tabla_ia_vs_humano": {k: {c: int(v) for c, v in row.items()} for k, row in table.to_dict("index").items()},
        "sin_cruces_ia_confirmadas_sin_cruces": k_no,
        "sin_cruces_ia_total": n_no,
        "sin_cruces_ia_confirmadas_ic95": wilson(k_no, n_no),
        "ambiguas_ia_resueltas": merged.loc[merged["cruces_ia"] == "ambiguo", "clasificacion"].value_counts().to_dict(),
        "senuelos_confirmados_con_cruces": k_dec,
        "senuelos_total": n_dec,
        "senuelos_confirmados_ic95": wilson(k_dec, n_dec),
        "discordancias": len(discord),
        "revision_utc": [dates.min().isoformat(), dates.max().isoformat()],
        "fuente_revision": review_csv.name, "fuente_revision_sha256": sha256_of_file(review_csv),
    }
    (OUT_DIR / "resultados.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(table)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    a = sub.add_parser("analyze")
    a.add_argument("review_csv", type=Path)
    args = parser.parse_args(argv)
    if args.cmd == "prepare":
        prepare()
    else:
        analyze(args.review_csv)


if __name__ == "__main__":
    main(sys.argv[1:])

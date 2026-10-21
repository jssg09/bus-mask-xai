"""Diagrama del flujo de entrenamiento (Q1) con la imagen real en cada nodo.

    streamlit run src/viewer.py

Ejecuta el codigo real de src/data/bus_bra. Se genera un lote de muestras y el navegador las
reproduce a la velocidad elegida (sin pasar por el servidor en cada muestra). El modelo aun no esta
entrenado: ese nodo muestra solo formas y configuracion.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # streamlit solo añade src/ al path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.data import busbra_io
from src.data.bus_bra.dataset import MANIFEST_CSV
from src.data.bus_bra.transforms import DARK_MAX, MEAN, MIN_MARGIN_FRAC, STD, crop_box, letterbox_image, letterbox_mask, normalize

SPLIT_CSV = busbra_io.REPO_ROOT / "reports" / "splits" / "reference_split.csv"
AUDIT_CSV = busbra_io.REPO_ROOT / "reports" / "preprocessing" / "black_border_audit.csv"
SIZE, THUMB = 224, 224

st.set_page_config(page_title="Flujo de entrenamiento BUS-BRA", layout="wide")


@st.cache_data
def load_tables():
    m = pd.read_csv(MANIFEST_CSV, dtype={"Case": str})
    s = pd.read_csv(SPLIT_CSV, dtype={"Case": str}) if SPLIT_CSV.exists() else pd.DataFrame(columns=["ID", "split", "Case"])
    return m, s


def read(rel: str) -> np.ndarray:
    return cv2.imread(str(busbra_io.default_busbra_root() / rel), cv2.IMREAD_GRAYSCALE)


def overlay(img: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if mask is not None:
        u = mask.astype(np.uint8)
        rgb[(u - cv2.erode(u, np.ones((3, 3), np.uint8))) > 0] = (255, 70, 70)
    return rgb


def jpg(rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def fit(img: np.ndarray, mask: np.ndarray, side: int = THUMB):
    """Reduce imagen y mascara (vecino mas cercano) para la miniatura; la mascara no se difumina."""
    s = side / max(img.shape)
    if s >= 1:
        return img, mask
    size = (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA), cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)


def make_frame(row, split_row, do_crop, dark_max, min_frac, flip, counts) -> dict:
    raw, mask0 = read(row.calc_image_relpath), read(row.calc_mask_relpath) > 127
    h, w = raw.shape
    t = b = l = r = 0
    img, mask = raw, mask0
    if do_crop:
        t, b, l, r = crop_box(raw, dark_max, min_frac)
        img, mask = raw[t:h - b, l:w - r], mask0[t:h - b, l:w - r]
    lb, info = letterbox_image(img, SIZE)
    lm = letterbox_mask(mask.astype(np.uint8), info)
    sp = split_row if split_row else "fuera"
    train = sp == "train"
    flipped = bool(flip and train)
    aug, am = (lb[:, ::-1], lm[:, ::-1]) if flipped else (lb, lm)
    x = normalize(np.ascontiguousarray(aug))
    vis = (np.clip(x.transpose(1, 2, 0) * STD + MEAN, 0, 1) * 255).astype(np.uint8)
    label = int(row.Pathology == "malignant")
    ri, rm = fit(raw, mask0)
    ci, cm = fit(img, mask)
    if not do_crop:
        crop_txt = "Desactivado"
    elif t or b or l or r:
        crop_txt = f"Margen eliminado: arriba {t}, abajo {b}, izq. {l}, der. {r} px"
    else:
        crop_txt = "Activo: sin margen recortable"
    return {
        "id": row.ID,
        "imgs": [jpg(overlay(ri, rm)), jpg(overlay(ci, cm)), jpg(overlay(lb, lm)),
                 jpg(overlay(np.ascontiguousarray(aug), np.ascontiguousarray(am))), jpg(vis)],
        "cap0": f"<b>{row.ID}</b> · paciente {row.Case}<br>{row.Device}<br>{w}×{h} px · {'maligno' if label else 'benigno'}",
        "split": f'<span class="tag {"" if train else ("y" if sp == "val" else "r")}">{sp.upper()}</span><br>Paciente <b>{row.Case}</b>'
                 f'<br><span class="small">{counts}</span>',
        "cap2": crop_txt,
        "cap3": f"Proporción conservada ({info.new_w}×{info.new_h}) con relleno negro. Misma transformación en la máscara.",
        "cap4": "<b>Flip horizontal</b> aplicado a imagen y máscara" if flipped else ("Sin flip en esta muestra" if train else "No se aplica fuera de entrenamiento"),
        "cap5": f"Escala /255 → 3 canales → media y desviación de ImageNet. Rango {x.min():.2f} … {x.max():.2f}. Sin ajuste de contraste.",
        "loss": f'Etiqueta real<br><b class="lbl {"m" if label else "b"}">{"MALIGNO (1)" if label else "BENIGNO (0)"}</b>BCE con logits',
    }


CSS = """
*{box-sizing:border-box}body{margin:0;background:#0b1220;font-family:-apple-system,Segoe UI,Roboto,sans-serif;color:#e8edf5}
.bar{display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;padding:8px 12px;font-size:13px}
.bar button{background:#1c2433;color:#e8edf5;border:1px solid #33405a;border-radius:8px;padding:5px 12px;cursor:pointer;font-size:13px}
.bar button:hover{border-color:#4da3ff}.bar input[type=range]{width:150px}.bar .id{font-family:ui-monospace,Menlo,monospace;color:#7dffc0}
.bar .leg{margin-left:auto;opacity:.75;font-size:12px}
svg{display:block;width:100%;height:auto}
.node{width:214px;height:264px;border-radius:14px;padding:10px 10px 8px;overflow:hidden;box-shadow:0 8px 24px #0008}
.dark{background:#1c2433;border:1px solid #33405a}.light{background:#e9edf3;color:#10192b}
.green{background:#1d4d3b;border:1px solid #2fd38a}.dash{background:#1c2433;border:1px dashed #6b7a99;opacity:.9}
.title{font-weight:650;font-size:14px;display:flex;justify-content:space-between;align-items:center;gap:6px}
.step{font-size:11px;opacity:.7;border-radius:8px;padding:1px 7px;background:#ffffff22;white-space:nowrap}.light .step{background:#10192b22}
.thumb{margin:8px 0 6px;height:166px;display:flex;align-items:center;justify-content:center;background:#05080f;border-radius:8px;overflow:hidden}
.light .thumb{background:#cfd6e2}.thumb img{max-width:100%;max-height:166px}
.cap{font-size:11.5px;line-height:1.35;opacity:.92}.big{font-size:13px;padding:8px 2px;text-align:center;line-height:1.5}
.small{font-size:11px;opacity:.8}.lbl{display:block;font-size:19px;margin:4px 0}.lbl.m{color:#ffb3b3}.lbl.b{color:#9ff0c6}
.tag{display:inline-block;font-size:10.5px;padding:1px 7px;border-radius:8px;background:#2fd38a33;color:#7dffc0}
.tag.r{background:#ff6b6b33;color:#ffb3b3}.tag.y{background:#ffd16633;color:#ffe29a}
.flow{stroke-dasharray:7 6;animation:dash .9s linear infinite}@keyframes dash{to{stroke-dashoffset:-26}}
"""

JS = """
const F=__FRAMES__;let i=0,playing=__PLAY__,fps=__FPS__,last=0;
const $=s=>document.querySelector(s);
function show(k){const f=F[k];
 f.imgs.forEach((src,j)=>{$('#im'+j).src=src});
 for(const key of ['cap0','split','cap2','cap3','cap4','cap5','loss']){const el=$('#'+key);if(el)el.innerHTML=f[key]}
 $('#cnt').textContent=(k+1)+' / '+F.length;$('#cid').textContent=f.id}
function tick(t){if(playing&&F.length>1&&t-last>=1000/fps){last=t;i=(i+1)%F.length;show(i)}requestAnimationFrame(tick)}
$('#play').onclick=()=>{playing=!playing;$('#play').textContent=playing?'⏸ Pausa':'▶ Reproducir'};
$('#next').onclick=()=>{i=(i+1)%F.length;show(i)};$('#prev').onclick=()=>{i=(i-1+F.length)%F.length;show(i)};
$('#fps').oninput=e=>{fps=+e.target.value;$('#fpsv').textContent=fps+' img/s'};
$('#fps').value=fps;$('#fpsv').textContent=fps+' img/s';$('#play').textContent=playing?'⏸ Pausa':'▶ Reproducir';
show(0);requestAnimationFrame(tick);
"""


def node(x, y, kind, title, step, inner, cap_html) -> str:
    return (f'<foreignObject x="{x}" y="{y}" width="214" height="264"><div xmlns="http://www.w3.org/1999/xhtml" class="node {kind}">'
            f'<div class="title">{title}<span class="step">{step}</span></div>{inner}{cap_html}</div></foreignObject>')


def thumb(j: int) -> str:
    return f'<div class="thumb"><img id="im{j}" alt=""></div>'


def arrow(points, grey=False) -> str:
    d = "M" + " L".join(f"{x},{y}" for x, y in points)
    col = "#8a96b3" if grey else "#4da3ff"
    return f'<path class="flow" d="{d}" fill="none" stroke="{col}" stroke-width="2.4" marker-end="url(#{"hg" if grey else "h"})"/>'


def build_html(frames: list[dict], playing: bool, fps: float) -> str:
    X = [i * 266 for i in range(5)]
    y1, y2, H, W = 10, 340, 264, 214
    cap = lambda idc, extra="": f'<div class="cap" id="{idc}">{extra}</div>' if idc else f'<div class="cap">{extra}</div>'
    nodes = [
        node(X[0], y1, "dark", "Imagen de origen", "1", thumb(0), cap("cap0")),
        node(X[1], y1, "dark", "Partición por paciente", "2", '<div class="big" id="split"></div>',
             cap(None, "Cada paciente pertenece a una única partición (entrenamiento, validación o prueba).")),
        node(X[2], y1, "light", "Recorte de bordes", "3", thumb(1), cap("cap2")),
        node(X[3], y1, "light", f"Letterbox {SIZE}×{SIZE}", "4", thumb(2), cap("cap3")),
        node(X[0], y2, "light", "Aumento (solo entrenamiento)", "5", thumb(3), cap("cap4")),
        node(X[1], y2, "light", "Normalización", "6", thumb(4), cap("cap5")),
        node(X[2], y2, "green", "ResNet18 (ImageNet)", "7",
             '<div class="big"><b>3×224×224</b><br>↓ encoder<br><b>512</b> (vector)<br>↓ cabeza de clasificación<br><b>1 logit</b> (maligno)</div>',
             cap(None, "Pesos iniciales de ImageNet. Modelo de referencia pendiente de entrenamiento.")),
        node(X[3], y2, "green", "Pérdida", "8", '<div class="big" id="loss"></div>',
             cap(None, "L = L<sub>clasificación</sub> + λ·L<sub>segmentación</sub>. La máscara es objetivo auxiliar, nunca entrada.")),
        node(X[4], y2, "dash", "Decoder auxiliar", "Q1", '<div class="big"><span class="tag y">pendiente</span><br>máscara predicha<br>solo en entrenamiento</div>',
             cap(None, "Pérdida de segmentación solo en pacientes con máscara disponible (0 / 10 / 25 / 100 %).")),
    ]
    xm = lambda i: X[i] + W // 2
    m1, m2, hb1, hb2 = y1 + 150, y2 + 150, y1 + H, y2 + H
    a = [arrow([(X[i] + W + 2, m1), (X[i + 1] - 6, m1)]) for i in range(3)]
    a += [arrow([(X[i] + W + 2, m2), (X[i + 1] - 6, m2)]) for i in range(3)]
    a += [arrow([(xm(3), hb1 + 2), (xm(3), hb1 + 36), (xm(0), hb1 + 36), (xm(0), y2 - 6)])]
    a += [arrow([(xm(2) + 40, hb2 + 2), (xm(2) + 40, hb2 + 28), (xm(4), hb2 + 28), (xm(4), hb2 + 2)], grey=True)]
    a += [arrow([(X[4] - 2, m2), (X[3] + W + 6, m2)], grey=True)]
    defs = ('<defs><marker id="h" markerWidth="9" markerHeight="9" refX="7" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#4da3ff"/></marker>'
            '<marker id="hg" markerWidth="9" markerHeight="9" refX="7" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#8a96b3"/></marker></defs>')
    svg = f'<svg viewBox="0 0 1280 650" preserveAspectRatio="xMidYMin meet">{defs}{"".join(a)}{"".join(nodes)}</svg>'
    bar = ('<div class="bar"><button id="prev">⏮</button><button id="play"></button><button id="next">⏭</button>'
           '<label>Velocidad <input id="fps" type="range" min="0.5" max="30" step="0.5"> <span id="fpsv"></span></label>'
           '<span>Muestra <b id="cnt"></b></span><span class="id" id="cid"></span>'
           '<span class="leg"><span class="tag r">rojo</span> contorno de máscara · <span class="tag">azul</span> flujo de datos · gris: pendiente</span></div>')
    js = JS.replace("__FRAMES__", json.dumps(frames).replace("</", "<\\/")).replace("__PLAY__", "true" if playing else "false").replace("__FPS__", str(fps))
    return f"<style>{CSS}</style>{bar}{svg}<script>{js}</script>"


@st.cache_data(show_spinner="Generando lote…")
def build_batch(ids: tuple, do_crop: bool, dark_max: int, min_frac: float, seed: int, force_flip: bool = False) -> list[dict]:
    m, split = load_tables()
    by_id = m.set_index("ID")
    sp = split.set_index("ID")["split"].to_dict()
    cnt = split.groupby("split").agg(img=("ID", "size"), pac=("Case", "nunique"))
    counts = " · ".join(f"{k} {v.pac} pac." for k, v in cnt.iterrows())
    rng = np.random.default_rng(seed)
    out = []
    for i in ids:
        row = by_id.loc[i]
        row = row.copy()
        row["ID"] = i
        out.append(make_frame(row, sp.get(i), do_crop, dark_max, min_frac, force_flip or bool(rng.random() < 0.5), counts))
    return out


# ---------------- controles ----------------
m, split = load_tables()
st.title("Flujo de entrenamiento · BUS-BRA")
st.sidebar.header("Imágenes")
mode = st.sidebar.radio("Origen", ["Lote de entrenamiento", "Imagen concreta"])
st.sidebar.header("Preprocesamiento")
do_crop = st.sidebar.checkbox("Recorte de bordes negros", value=True)
dark_max = st.sidebar.slider("Umbral de 'negro'", 0, 40, DARK_MAX)
min_frac = st.sidebar.slider("Margen mínimo (%)", 0.0, 10.0, MIN_MARGIN_FRAC * 100) / 100

if mode == "Lote de entrenamiento":
    part = st.sidebar.selectbox("Partición", ["train", "val", "test"])
    n = st.sidebar.slider("Muestras del lote", 10, 300, 120, step=10)
    fps = st.sidebar.slider("Velocidad inicial (img/s)", 0.5, 30.0, 8.0, step=0.5)
    seed = st.sidebar.number_input("Semilla del lote", 0, 10**6, 0)
    if st.sidebar.button("Nuevo lote aleatorio"):
        st.session_state["seed_bump"] = st.session_state.get("seed_bump", 0) + 1
    seed = int(seed) + st.session_state.get("seed_bump", 0)
    pool = split[split.split == part].ID.tolist()
    ids = tuple(np.random.default_rng(seed).permutation(pool)[:n])
    playing, force_flip = True, False
else:
    device = st.sidebar.selectbox("Dispositivo", ["(todos)"] + sorted(m.Device.unique()))
    patho = st.sidebar.selectbox("Patología", ["(todas)", "benign", "malignant"])
    sub = m if device == "(todos)" else m[m.Device == device]
    sub = sub if patho == "(todas)" else sub[sub.Pathology == patho]
    if st.sidebar.checkbox("Solo imágenes con borde negro recortable") and AUDIT_CSV.exists():
        au = pd.read_csv(AUDIT_CSV)
        sub = sub[sub.ID.isin(au[au[["top", "bottom", "left", "right"]].sum(axis=1) > 0].ID)]
    ids = (st.sidebar.selectbox(f"Imagen ({len(sub)})", list(sub.ID)),)
    seed, fps, playing = 0, 8.0, False
    force_flip = st.sidebar.checkbox("Forzar flip horizontal")

frames = build_batch(tuple(ids), do_crop, dark_max, min_frac, seed, force_flip)
st.iframe(build_html(frames, playing, fps), height=680)

# ---------------- verificaciones ----------------
CHECKS_JSON = busbra_io.REPO_ROOT / "reports" / "preprocessing" / "checks.json"
st.subheader("Verificaciones del preprocesamiento")
st.caption("Se evalúan sobre las 1.875 imágenes de BUS-BRA. Indican si el preprocesamiento hace lo esperado, no si el modelo es bueno.")
if st.button("Recalcular verificaciones") or not CHECKS_JSON.exists():
    from src.data.bus_bra.checks import run_checks
    with st.spinner("Calculando sobre todo el dataset…"):
        run_checks()
c = json.loads(CHECKS_JSON.read_text(encoding="utf-8"))
p = c["pasan_pct"]
cols = st.columns(5)
cols[0].metric("Proporción conservada", f"{p['proporcion']:.1f} %", help="Imágenes cuyo letterbox mantiene la relación ancho/alto (±3 %).")
cols[1].metric("Máscara no vacía", f"{p['mascara_no_vacia']:.1f} %", help="La lesión no desaparece al reducir a 224×224.")
cols[2].metric("Área de lesión coherente", f"{p['area_lesion']:.1f} %", help="Área de la máscara tras letterbox = área original × escala² (±15 %).")
cols[3].metric("Alineación imagen–máscara", f"{p['iou_ida_vuelta']:.1f} %", help=f"IoU de ida y vuelta ≥ 0,85. IoU medio {c['iou_medio']:.3f}; el 5 % peor, {c['iou_p5']:.3f}.")
cols[4].metric("Tensores válidos", f"{p['tensor_finito']:.1f} %", help="Sin NaN ni infinitos tras normalizar.")
pa = c.get("particiones")
if pa:
    cols = st.columns(4)
    cols[0].metric("Pacientes en 2+ particiones", pa["pacientes_compartidos"], help="Debe ser 0.")
    for col, (k, v) in zip(cols[1:], pa["por_particion"].items()):
        col.metric(f"{k}: malignos", f"{v['malignos_pct']} %", help=f"{v['imagenes']} imágenes, {v['pacientes']} pacientes. Las tres deberían ser parecidas.")
st.caption(f"Tensor normalizado (media por canal {c['tensor_media_canal']}, desviación {c['tensor_std_canal']}): no se centra en 0 porque las ecografías son oscuras; es esperable y no es un error.")

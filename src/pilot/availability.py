"""Piloto 0: disponibilidad y asociación de las cruces REALES (etiqueta visual)
con clase, dispositivo y BI-RADS. Sustituye a las cifras del detector de brillo,
que mezclaba cruces, texto y speckle.

Solo lectura: tablas en reports/pilot_crosses/.
"""

from __future__ import annotations

import pandas as pd
from scipy import stats

from .labels import PILOT_DIR, load_labeled_metadata


def cmh_by_device(df: pd.DataFrame, exposure: str, outcome: str) -> dict:
    """Mantel-Haenszel 2x2 estratificado por Device (omite estratos sin variación)."""
    tables = []
    for _, g in df.groupby("Device"):
        t = pd.crosstab(g[exposure], g[outcome]).reindex(index=[False, True], columns=[False, True], fill_value=0)
        if (t.sum(axis=0) > 0).all() and (t.sum(axis=1) > 0).all():
            tables.append(t.to_numpy())
    if not tables:
        return {"n_strata": 0}
    num = sum(t[1, 1] * t[0, 0] / t.sum() for t in tables)
    den = sum(t[1, 0] * t[0, 1] / t.sum() for t in tables)
    a = sum(t[1, 1] for t in tables)
    ea = sum(t[1].sum() * t[:, 1].sum() / t.sum() for t in tables)
    va = sum(
        t[1].sum() * t[0].sum() * t[:, 1].sum() * t[:, 0].sum() / (t.sum() ** 2 * (t.sum() - 1)) for t in tables
    )
    chi2 = (abs(a - ea) - 0.5) ** 2 / va
    return {"n_strata": len(tables), "or_mh": num / den if den else float("inf"), "chi2_mh": chi2,
            "p_mh": float(stats.chi2.sf(chi2, 1))}


def main() -> None:
    df = load_labeled_metadata()
    df["con_cruces"] = df["cruces"].eq("si")
    df["maligno"] = df["Pathology"].eq("malignant")
    definite = df[df["cruces"] != "ambiguo"]

    image_table = pd.crosstab([df["Device"], df["Pathology"]], df["cruces"], margins=True)
    image_table.to_csv(PILOT_DIR / "availability_images.csv")

    patients = df.groupby("Case").agg(
        Device=("Device", "first"), Pathology=("Pathology", "first"),
        n_si=("cruces", lambda s: int((s == "si").sum())),
        n_no=("cruces", lambda s: int((s == "no").sum())),
        n_amb=("cruces", lambda s: int((s == "ambiguo").sum())),
    )
    patients["tipo"] = patients.apply(
        lambda r: "solo_si" if r.n_si and not r.n_no else ("solo_no" if r.n_no and not r.n_si else
                                                            ("mixto" if r.n_si and r.n_no else "solo_ambiguo")),
        axis=1,
    )
    patient_table = pd.crosstab([patients["Device"], patients["Pathology"]], patients["tipo"], margins=True)
    patient_table.to_csv(PILOT_DIR / "availability_patients.csv")

    print("=== Imágenes por Device x Pathology x cruces ===")
    print(image_table)
    print("\n=== Pacientes por tipo (solo_si / solo_no / mixto / solo_ambiguo) ===")
    print(patient_table)

    rows = []
    for var in ["Pathology", "Device", "BIRADS"]:
        ct = pd.crosstab(definite[var], definite["con_cruces"])
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        pct = definite.groupby(var)["con_cruces"].mean()
        rows.append({"variable": var, "chi2": chi2, "dof": dof, "p": p,
                     "pct_con_cruces": "; ".join(f"{k}={v:.1%}" for k, v in pct.items())})
    mh = cmh_by_device(definite, "con_cruces", "maligno")
    rows.append({"variable": "Pathology | Device (Mantel-Haenszel)", "chi2": mh.get("chi2_mh"), "dof": 1,
                 "p": mh.get("p_mh"), "pct_con_cruces": f"OR_MH={mh.get('or_mh', float('nan')):.2f} "
                                                       f"(estratos={mh['n_strata']})"})
    assoc = pd.DataFrame(rows)
    assoc.to_csv(PILOT_DIR / "association_true_labels.csv", index=False)
    print("\n=== Asociación de cruces reales (excluye ambiguos) ===")
    print(assoc.to_string(index=False))


if __name__ == "__main__":
    main()

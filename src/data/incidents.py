"""Registro estructurado de incidencias detectadas durante la auditoria.

Una incidencia documenta una anomalia (archivo faltante, dimension que no
coincide, valor de mascara inesperado, etc.). Nunca excluye ni corrige la
muestra afectada: eso es una decision que corresponde al equipo, no al
script de auditoria. El estado por defecto es siempre "pendiente de
revision"; cambiarlo es una accion humana posterior, no automatica.
"""

from __future__ import annotations

from typing import Iterable, Union

import pandas as pd

INCIDENT_COLUMNS = ["incident_type", "affected_ids", "description", "status"]


def make_incident(
    incident_type: str,
    affected_ids: Union[str, Iterable[str]],
    description: str,
) -> dict:
    if isinstance(affected_ids, str):
        ids_field = affected_ids
    else:
        ids_field = ";".join(affected_ids)
    return {
        "incident_type": incident_type,
        "affected_ids": ids_field,
        "description": description,
        "status": "pendiente de revision",
    }


def incidents_to_frame(incidents: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(incidents, columns=INCIDENT_COLUMNS)

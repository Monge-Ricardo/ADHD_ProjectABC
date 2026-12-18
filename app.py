r"""Interfaz web local para el modelo de cribado TDAH (SVM - Escenario A).

Ejecución:
    .\.venv\Scripts\python.exe app.py

Sirve la interfaz en http://127.0.0.1:8000 sin depender de frameworks web externos.
"""

from __future__ import annotations

import json
import mimetypes
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
UI_DIR = BASE_DIR / "ui"

MODEL_PATH = MODELS_DIR / "best_model_overall.joblib"
METADATA_PATH = MODELS_DIR / "best_model_overall_metadata.json"

ETHICAL_NOTICE = (
    "Cribar no es diagnosticar. Este resultado proviene de un sistema de apoyo "
    "basado en métricas psicomotoras continuas (CPT-II). NO constituye un diagnóstico "
    "médico ni psicológico y NO sustituye el criterio ni la evaluación clínica integral "
    "del profesional especialista."
)

# Definición estructurada de las 22 variables exactas del modelo (sin datos personales)
FEATURE_GROUPS: List[Dict[str, Any]] = [
    {
        "id": "base",
        "title": "Parámetros base del modelo",
        "subtitle": "Variables categóricas requeridas por el pipeline para ajuste de línea base (sin datos personales).",
        "fields": [
            {
                "name": "SEX",
                "label": "Sexo biológico (codificado)",
                "type": "select",
                "options": [
                    {"value": 0, "label": "0 — Femenino"},
                    {"value": 1, "label": "1 — Masculino"},
                ],
                "default": 0,
                "hint": "Requerido por el modelo (0 o 1)",
            },
            {
                "name": "AGE",
                "label": "Grupo etario (codificado)",
                "type": "select",
                "options": [
                    {"value": 1, "label": "1 — 17 a 29 años (universitario)"},
                    {"value": 2, "label": "2 — 30 a 39 años"},
                    {"value": 3, "label": "3 — 40 a 49 años"},
                    {"value": 4, "label": "4 — 50 a 67 años"},
                ],
                "default": 1,
                "hint": "Rango etario codificado (1 a 4)",
            },
        ],
    },
    {
        "id": "errors_sdt",
        "title": "Errores y detección de señales",
        "subtitle": "Omisiones, sensibilidad discriminativa (d'), estilo de respuesta y perseveraciones.",
        "fields": [
            {
                "name": "cpt_raw_omissions",
                "label": "Omisiones brutas",
                "type": "number",
                "step": "1",
                "min": 0.0,
                "max": 200.0,
                "median": 3.0,
                "ref": "0 – 86",
            },
            {
                "name": "cpt_raw_dprime",
                "label": "Sensibilidad discriminativa (d')",
                "type": "number",
                "step": "0.001",
                "min": -3.0,
                "max": 5.0,
                "median": 0.5042,
                "ref": "-0.16 – 1.88",
            },
            {
                "name": "cpt_raw_beta",
                "label": "Estilo de respuesta (Beta)",
                "type": "number",
                "step": "0.001",
                "min": 0.0,
                "max": 20.0,
                "median": 0.5021,
                "ref": "0.00 – 5.73",
            },
            {
                "name": "cpt_criterion_c",
                "label": "Criterio de respuesta (c)",
                "type": "number",
                "step": "0.001",
                "min": -5.0,
                "max": 5.0,
                "median": -1.0549,
                "ref": "-1.93 – -0.22",
            },
            {
                "name": "cpt_raw_perseverations",
                "label": "Perseveraciones brutas",
                "type": "number",
                "step": "1",
                "min": 0.0,
                "max": 100.0,
                "median": 0.0,
                "ref": "0 – 18",
            },
            {
                "name": "cpt_omission_block6_vs_block1",
                "label": "Cambio de omisiones (Bloque 6 vs 1)",
                "type": "number",
                "step": "0.001",
                "min": -1.0,
                "max": 1.0,
                "median": 0.0,
                "ref": "-0.41 – 0.19",
            },
        ],
    },
    {
        "id": "rt_variability",
        "title": "Tiempo de reacción y variabilidad",
        "subtitle": "Velocidad media de respuesta (ms) e inestabilidad intra-individual.",
        "fields": [
            {
                "name": "cpt_raw_hit_rt",
                "label": "Tiempo de reacción medio (ms)",
                "type": "number",
                "step": "0.1",
                "min": 100.0,
                "max": 1500.0,
                "median": 360.7806,
                "ref": "259 – 769 ms",
            },
            {
                "name": "cpt_raw_hit_se",
                "label": "Error estándar del RT (Hit SE)",
                "type": "number",
                "step": "0.01",
                "min": 0.0,
                "max": 100.0,
                "median": 5.6235,
                "ref": "2.79 – 28.33",
            },
            {
                "name": "cpt_raw_var_se",
                "label": "Variabilidad del error estándar",
                "type": "number",
                "step": "0.01",
                "min": 0.0,
                "max": 150.0,
                "median": 7.4638,
                "ref": "2.63 – 83.60",
            },
            {
                "name": "cpt_hit_rt_iqr",
                "label": "Rango intercuartílico RT (IQR, ms)",
                "type": "number",
                "step": "0.5",
                "min": 0.0,
                "max": 800.0,
                "median": 106.5,
                "ref": "47.5 – 377.0 ms",
            },
            {
                "name": "cpt_hit_rt_cv",
                "label": "Coeficiente de variación RT (CV)",
                "type": "number",
                "step": "0.001",
                "min": 0.0,
                "max": 2.0,
                "median": 0.2674,
                "ref": "0.15 – 0.79",
            },
            {
                "name": "cpt_hit_rt_kurtosis",
                "label": "Curtosis del RT",
                "type": "number",
                "step": "0.01",
                "min": -5.0,
                "max": 300.0,
                "median": 4.8713,
                "ref": "-0.73 – 169.47",
            },
            {
                "name": "cpt_hit_rt_p10",
                "label": "Percentil 10 del RT (ms)",
                "type": "number",
                "step": "0.5",
                "min": 50.0,
                "max": 1000.0,
                "median": 267.8,
                "ref": "183 – 545 ms",
            },
        ],
    },
    {
        "id": "lapses_isi",
        "title": "Lapsos, ritmo (ISI) y control post-error",
        "subtitle": "Fatiga por bloques, adaptación al intervalo entre estímulos y ajuste tras cometer error.",
        "fields": [
            {
                "name": "cpt_lapse_rate_750ms",
                "label": "Tasa de lapsos (>750 ms)",
                "type": "number",
                "step": "0.001",
                "min": 0.0,
                "max": 1.0,
                "median": 0.0068,
                "ref": "0.00 – 0.52",
            },
            {
                "name": "cpt_rt_comm_hit_ratio",
                "label": "Razón RT comisión / acierto",
                "type": "number",
                "step": "0.001",
                "min": 0.1,
                "max": 3.0,
                "median": 0.8806,
                "ref": "0.54 – 1.58",
            },
            {
                "name": "cpt_rt_block_slope",
                "label": "Pendiente de RT por bloque",
                "type": "number",
                "step": "0.01",
                "min": -150.0,
                "max": 150.0,
                "median": -0.8286,
                "ref": "-57.14 – 33.46",
            },
            {
                "name": "cpt_raw_hit_se_block",
                "label": "Cambio de Hit SE por bloque",
                "type": "number",
                "step": "0.001",
                "min": -1.0,
                "max": 1.0,
                "median": 0.0012,
                "ref": "-0.26 – 0.36",
            },
            {
                "name": "cpt_raw_hit_rt_isi",
                "label": "Cambio de RT por ISI",
                "type": "number",
                "step": "0.001",
                "min": -0.5,
                "max": 0.5,
                "median": 0.0528,
                "ref": "-0.04 – 0.11",
            },
            {
                "name": "cpt_raw_hit_se_isi",
                "label": "Cambio de Hit SE por ISI",
                "type": "number",
                "step": "0.001",
                "min": -1.0,
                "max": 1.0,
                "median": -0.0076,
                "ref": "-0.26 – 0.41",
            },
            {
                "name": "cpt_post_error_slowing",
                "label": "Enlentecimiento post-error (ms)",
                "type": "number",
                "step": "0.1",
                "min": -400.0,
                "max": 500.0,
                "median": 18.9203,
                "ref": "-182.6 – 254.5 ms",
            },
        ],
    },
]

# Casos anónimos representativos para prueba rápida en la interfaz
PRESETS: Dict[str, Dict[str, Any]] = {
    "control": {
        "label": "Ejemplo: Riesgo bajo",
        "values": {
            "SEX": 0,
            "AGE": 1,
            "cpt_raw_omissions": 6.0,
            "cpt_raw_hit_rt": 449.7129,
            "cpt_raw_hit_se": 5.6235,
            "cpt_raw_var_se": 9.8724,
            "cpt_raw_dprime": 1.2491,
            "cpt_raw_beta": 0.0038,
            "cpt_raw_perseverations": 0.0,
            "cpt_raw_hit_se_block": 0.0486,
            "cpt_raw_hit_rt_isi": 0.0016,
            "cpt_raw_hit_se_isi": -0.1762,
            "cpt_criterion_c": -0.5609,
            "cpt_hit_rt_iqr": 107.5,
            "cpt_hit_rt_cv": 0.2233,
            "cpt_hit_rt_kurtosis": 4.0991,
            "cpt_hit_rt_p10": 347.0,
            "cpt_lapse_rate_750ms": 0.0126,
            "cpt_rt_comm_hit_ratio": 0.844,
            "cpt_rt_block_slope": -6.9571,
            "cpt_omission_block6_vs_block1": 0.0,
            "cpt_post_error_slowing": -53.3868,
        },
    },
    "elevado": {
        "label": "Ejemplo: Riesgo elevado",
        "values": {
            "SEX": 1,
            "AGE": 1,
            "cpt_raw_omissions": 16.0,
            "cpt_raw_hit_rt": 343.9673,
            "cpt_raw_hit_se": 8.3489,
            "cpt_raw_var_se": 13.3829,
            "cpt_raw_dprime": 0.7735,
            "cpt_raw_beta": 0.4013,
            "cpt_raw_perseverations": 1.0,
            "cpt_raw_hit_se_block": -0.081,
            "cpt_raw_hit_rt_isi": 0.0902,
            "cpt_raw_hit_se_isi": 0.1475,
            "cpt_criterion_c": -0.9771,
            "cpt_hit_rt_iqr": 144.5,
            "cpt_hit_rt_cv": 0.4243,
            "cpt_hit_rt_kurtosis": 9.751,
            "cpt_hit_rt_p10": 225.0,
            "cpt_lapse_rate_750ms": 0.0229,
            "cpt_rt_comm_hit_ratio": 1.0756,
            "cpt_rt_block_slope": -4.6714,
            "cpt_omission_block6_vs_block1": -0.0185,
            "cpt_post_error_slowing": 117.0327,
        },
    },
    "medianas": {
        "label": "Restablecer medianas",
        "values": {
            f["name"]: f.get("default", f.get("median", 0.0))
            for g in FEATURE_GROUPS
            for f in g["fields"]
        },
    },
}


def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"No se encontró el modelo en {MODEL_PATH}")
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"No se encontró el archivo de metadatos en {METADATA_PATH}")
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


MODEL, METADATA = load_artifacts()
FEATURE_COLUMNS: List[str] = METADATA["feature_columns"]
RECOMMENDED_THRESHOLD: float = float(METADATA.get("recommended_threshold", 0.30))


def run_prediction(payload: Dict[str, Any]) -> Dict[str, Any]:
    features = payload.get("features")
    if not isinstance(features, dict):
        raise ValueError("El cuerpo debe incluir un objeto 'features'.")

    threshold = float(payload.get("threshold", RECOMMENDED_THRESHOLD))
    if not (0.05 <= threshold <= 0.95):
        raise ValueError("El umbral clínico debe estar entre 0.05 y 0.95.")

    row: Dict[str, Any] = {}
    missing: List[str] = []
    for col in FEATURE_COLUMNS:
        if col not in features or features[col] is None or str(features[col]).strip() == "":
            missing.append(col)
            continue
        try:
            val = float(features[col])
            if np.isnan(val) or np.isinf(val):
                raise ValueError
            row[col] = int(val) if col in ("SEX", "AGE") else val
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Valor numérico inválido en '{col}'.") from exc

    if missing:
        raise ValueError(f"Faltan métricas requeridas: {', '.join(missing)}")

    X_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    prob = float(MODEL.predict_proba(X_df)[0, 1])
    pred = int(prob >= threshold)

    if pred == 1:
        classification = "RIESGO ELEVADO — Priorizar evaluación clínica"
        level = "elevated"
    else:
        classification = "RIESGO BAJO / DESEMPEÑO TÍPICO"
        level = "low"

    return {
        "probability": prob,
        "probability_pct": round(prob * 100.0, 2),
        "threshold": threshold,
        "threshold_pct": round(threshold * 100.0, 1),
        "prediction": pred,
        "classification": classification,
        "level": level,
        "model_name": METADATA.get("model_name", "SVM (SVC)"),
        "scenario": METADATA.get("scenario", "Escenario A"),
        "ethical_notice": ETHICAL_NOTICE,
    }


class ScreeningHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        print(f"[HTTP] {self.address_string()} - {format % args}")

    def _send_json(self, data: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, file_path: Path) -> None:
        if not file_path.exists() or not file_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Archivo no encontrado")
            return
        content = file_path.read_bytes()
        mime, _ = mimetypes.guess_type(str(file_path))
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/" or path == "/index.html":
            self._serve_file(UI_DIR / "index.html")
        elif path == "/styles.css":
            self._serve_file(UI_DIR / "styles.css")
        elif path == "/app.js":
            self._serve_file(UI_DIR / "app.js")
        elif path == "/api/schema":
            self._send_json(
                {
                    "model_name": METADATA.get("model_name", "SVM (SVC)"),
                    "scenario": METADATA.get("scenario", "Escenario A"),
                    "recommended_threshold": RECOMMENDED_THRESHOLD,
                    "feature_count": len(FEATURE_COLUMNS),
                    "groups": FEATURE_GROUPS,
                    "presets": PRESETS,
                    "ethical_notice": ETHICAL_NOTICE,
                }
            )
        else:
            self.send_error(HTTPStatus.NOT_FOUND, "Ruta no encontrada")

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path != "/api/predict":
            self.send_error(HTTPStatus.NOT_FOUND, "Ruta no encontrada")
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            result = run_prediction(payload)
            self._send_json(result, HTTPStatus.OK)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"error": f"Error interno al predecir: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)


def main(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = False) -> None:
    server = ThreadingHTTPServer((host, port), ScreeningHandler)
    url = f"http://{host}:{port}"
    print("=" * 68)
    print(f"Interfaz de Cribado TDAH (SVM) activa en: {url}")
    print(f"Modelo cargado : {MODEL_PATH.name} ({METADATA.get('model_name')})")
    print(f"Escenario      : {METADATA.get('scenario')} | Umbral: {RECOMMENDED_THRESHOLD:.2f}")
    print("Presiona Ctrl+C para detener el servidor.")
    print("=" * 68)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")
    finally:
        server.server_close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Servidor web para el modelo SVM de cribado TDAH.")
    parser.add_argument("--host", default="127.0.0.1", help="Dirección de enlace (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Puerto HTTP (default: 8000)")
    parser.add_argument("--open", action="store_true", help="Abrir automáticamente en el navegador")
    args = parser.parse_args()
    main(host=args.host, port=args.port, open_browser=args.open)

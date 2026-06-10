
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import sqlite3, os, warnings
import pandas as pd
import numpy as np
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="API — Violencia Intrafamiliar Colombia",
    description="Análisis y predicción de casos 2015-2024 | datos.gov.co",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# ── Estado global (se llena en startup) ───────────────────────────────────────
_st = {
    "df": None, "modelo": None, "encoders": {},
    "features": [], "metricas": {}, "listo": False,
}

DATASET_ID = "ers2-kerr"
CSV_PATH   = "Violencia_intrafamiliar._Colombia,_años_2015_a_2024._Cifras_definitivas_20260601.csv"
DB_PATH    = "violencia_intrafamiliar.db"
TABLE      = "casos_colombia"


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATOS
# ══════════════════════════════════════════════════════════════════════════════

def _cargar_csv() -> pd.DataFrame:
    if not os.path.exists(CSV_PATH):
        return pd.DataFrame()
    try:
        return pd.read_csv(CSV_PATH, encoding="utf-8")
    except Exception as e:
        print(f"Error leyendo CSV local: {e}")
        return pd.DataFrame()


def _cargar_sqlite() -> pd.DataFrame:
    if not os.path.exists(DB_PATH):
        return pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql(f"SELECT * FROM {TABLE}", conn)
    except Exception:
        df = pd.DataFrame()
    conn.close()
    return df


def _guardar_sqlite(df: pd.DataFrame):
    conn = sqlite3.connect(DB_PATH)
    df.to_sql(TABLE, conn, if_exists="replace", index=False)
    conn.close()


def _descargar_api(limite: int = 50_000) -> pd.DataFrame:
    url = f"https://www.datos.gov.co/resource/{DATASET_ID}.json"
    todos, offset, batch = [], 0, 5_000
    while True:
        try:
            r = requests.get(url, params={"$limit": batch, "$offset": offset}, timeout=30)
            r.raise_for_status()
            lote = r.json()
        except Exception as e:
            print(f"  API no disponible: {e}")
            return pd.DataFrame()
        if not lote:
            break
        todos.extend(lote)
        offset += batch
        print(f"  {len(todos)} registros...", end="\r")
        if len(todos) >= limite or len(lote) < batch:
            break
    return pd.DataFrame(todos) if todos else pd.DataFrame()


def _sinteticos() -> pd.DataFrame:
    """Datos de demo cuando la API no está disponible."""
    np.random.seed(42)
    deptos  = ["BOGOTÁ D.C.","ANTIOQUIA","VALLE DEL CAUCA","CUNDINAMARCA",
               "ATLÁNTICO","SANTANDER","BOLÍVAR","NARIÑO","TOLIMA","CAUCA",
               "HUILA","CESAR","CÓRDOBA","META","RISARALDA"]
    sexos   = ["FEMENINO","MASCULINO"]
    edades  = ["0-4","5-9","10-14","15-17","18-24","25-34","35-44","45-54","55-64","65 y más"]
    agresores = ["PAREJA","EX PAREJA","PADRE","MADRE","HIJO/A","HERMANO/A","OTRO FAMILIAR"]
    rows = []
    for anio in range(2015, 2025):
        for dep in deptos:
            for sexo in sexos:
                for edad in edades:
                    base   = np.random.randint(30, 600)
                    factor = 1 + (anio - 2015) * 0.025
                    fs     = 1.9 if sexo == "FEMENINO" else 1.0
                    casos  = max(0, int(base * factor * fs + np.random.normal(0, 25)))
                    rows.append({"a_o": str(anio), "departamento": dep,
                                 "sexo_victima": sexo, "grupo_edad": edad,
                                 "presunto_agresor": np.random.choice(agresores),
                                 "casos": str(casos)})
    print(f"  {len(rows)} registros sintéticos generados (modo demo).")
    return pd.DataFrame(rows)


def obtener_datos() -> pd.DataFrame:
    # 1) CSV local
    df = _cargar_csv()
    if len(df) > 0:
        print(f"Cargando datos desde CSV local: {len(df)} registros.")
        return df
    # 2) SQLite cache
    df = _cargar_sqlite()
    if len(df) > 100:
        print(f"Datos desde SQLite: {len(df)} registros.")
        return df
    # 3) API datos.gov.co
    print("Descargando desde datos.gov.co...")
    df = _descargar_api()
    if not df.empty:
        _guardar_sqlite(df)
        print(f"  Guardados {len(df)} registros en SQLite.")
        return df
    # 4) Sintéticos
    print("Usando datos sintéticos de demo.")
    df = _sinteticos()
    _guardar_sqlite(df)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. PREPROCESAMIENTO Y ENTRENAMIENTO
# ══════════════════════════════════════════════════════════════════════════════

def _detectar(df: pd.DataFrame, palabras: list) -> Optional[str]:
    cols = df.columns.str.lower()
    for kw in palabras:
        hits = [df.columns[i] for i, c in enumerate(cols) if kw in c]
        if hits:
            return hits[0]
    return None


def preparar_y_entrenar(df: pd.DataFrame):
    df = df.copy()
    df.columns = df.columns.str.strip()

    col_anio  = _detectar(df, ["a_o", "año", "anio", "year"])
    col_casos = _detectar(df, ["casos", "total", "cantidad", "numero"])
    col_dep   = _detectar(df, ["departamento", "depto"])
    col_sexo  = _detectar(df, ["sexo", "genero"])
    col_edad  = _detectar(df, ["edad", "grupo"])

    if not col_anio:
        raise ValueError(f"No se detectó año. Columnas: {list(df.columns)}")
    if not col_casos and not (col_dep and col_sexo and col_edad):
        raise ValueError(f"No se detectó año o casos y faltan campos categóricos. Columnas: {list(df.columns)}")

    df["anio"] = pd.to_numeric(df[col_anio],  errors="coerce")

    if not col_casos:
        # Si el CSV no trae columna de casos, usamos el conteo de incidentes por grupo.
        if not (col_dep and col_sexo and col_edad):
            raise ValueError(f"No hay columna de casos ni suficientes campos categóricos. Columnas: {list(df.columns)}")
        df = df[[col_anio, col_dep, col_sexo, col_edad]].copy()
        df.columns = ["anio", "departamento", "sexo_victima", "grupo_edad"]
        df["anio"] = pd.to_numeric(df["anio"], errors="coerce")
        df = df.dropna(subset=["anio", "departamento", "sexo_victima", "grupo_edad"]).copy()
        df["target"] = 1
        df = df.groupby(["anio", "departamento", "sexo_victima", "grupo_edad"], dropna=False, observed=False).size().reset_index(name="target")
        col_dep = "departamento"
        col_sexo = "sexo_victima"
        col_edad = "grupo_edad"
    else:
        df["target"] = pd.to_numeric(df[col_casos], errors="coerce").clip(lower=0)
        df = df.dropna(subset=["anio", "target"]).copy()

    encoders  = {}
    features  = ["anio"]
    opciones  = {}

    for col_orig, col_nueva, nombre in [
        (col_dep,  "dep_enc",  "departamentos"),
        (col_sexo, "sexo_enc", "sexos"),
        (col_edad, "edad_enc", "grupos_edad"),
    ]:
        if col_orig and col_orig in df.columns:
            df[col_nueva] = df[col_orig].astype(str).str.upper().str.strip()
            le = LabelEncoder()
            df[col_nueva] = le.fit_transform(df[col_nueva])
            encoders[col_nueva] = le
            features.append(col_nueva)
            opciones[nombre] = sorted(le.classes_.tolist())

    # Agresor opcional
    col_agr = _detectar(df, ["agresor", "presunto"])
    if col_agr:
        df["agresor_enc"] = df[col_agr].astype(str).str.upper().str.strip()
        le = LabelEncoder()
        df["agresor_enc"] = le.fit_transform(df["agresor_enc"])
        encoders["agresor_enc"] = le
        features.append("agresor_enc")
        opciones["agresores"] = sorted(le.classes_.tolist())

    df = df.dropna(subset=features + ["target"]).reset_index(drop=True)

    X = df[features].values
    y = df["target"].values

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    modelo = RandomForestRegressor(n_estimators=200, max_depth=12,
                                   min_samples_leaf=5, n_jobs=-1, random_state=42)
    modelo.fit(X_tr, y_tr)
    y_pred = modelo.predict(X_te)

    metricas = {
        "mae":    round(float(mean_absolute_error(y_te, y_pred)),  2),
        "rmse":   round(float(np.sqrt(mean_squared_error(y_te, y_pred))), 2),
        "r2":     round(float(r2_score(y_te, y_pred)), 4),
        "modelo": "Random Forest Regressor",
        "n_estimadores": 200,
        "registros_entrenamiento": len(X_tr),
        "features": features,
    }

    # Importancia de variables
    metricas["importancia"] = {
        features[i]: round(float(v), 4)
        for i, v in enumerate(modelo.feature_importances_)
    }

    return df, modelo, encoders, features, metricas, opciones


# ══════════════════════════════════════════════════════════════════════════════
# 3. STARTUP
# ══════════════════════════════════════════════════════════════════════════════

@app.on_event("startup")
async def startup():
    print("\n[API] Inicializando...")
    df = obtener_datos()
    df_c, modelo, enc, feat, met, opc = preparar_y_entrenar(df)
    _st.update({"df": df_c, "modelo": modelo, "encoders": enc,
                "features": feat, "metricas": met, "opciones": opc, "listo": True})
    print(f"[API] Listo — R²={met['r2']}  MAE={met['mae']}  registros={len(df_c)}\n")


# ══════════════════════════════════════════════════════════════════════════════
# 4. ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

def _check():
    if not _st["listo"]:
        raise HTTPException(503, "Modelo aún cargando, intenta en unos segundos.")


def _decode(df, col_enc, col_nom):
    """Agrega columna con nombre legible usando el LabelEncoder."""
    if col_enc in df.columns and col_enc in _st["encoders"]:
        le = _st["encoders"][col_enc]
        df[col_nom] = le.inverse_transform(df[col_enc])
    return df


@app.get("/api/estado")
def estado():
    return {"listo": _st["listo"], "metricas": _st.get("metricas", {})}


@app.get("/api/resumen")
def resumen():
    _check()
    df = _st["df"]
    total  = int(df["target"].sum())
    x_anio = df.groupby("anio")["target"].sum()
    anio_p = int(x_anio.idxmax())
    var    = round((x_anio.iloc[-1] - x_anio.iloc[0]) / x_anio.iloc[0] * 100, 1) if len(x_anio) > 1 else 0

    dept_p = "N/A"
    if "dep_enc" in _st["encoders"]:
        df2 = _decode(df.copy(), "dep_enc", "dep_nom")
        dept_p = df2.groupby("dep_nom")["target"].sum().idxmax()

    return {
        "total_casos": total,
        "anio_pico": anio_p,
        "departamento_mas_afectado": dept_p,
        "variacion_pct": var,
        "periodo": f"{int(df['anio'].min())}–{int(df['anio'].max())}",
        "total_registros": len(df),
    }


@app.get("/api/por-anio")
def por_anio():
    _check()
    r = _st["df"].groupby("anio")["target"].sum().reset_index()
    r.columns = ["anio", "casos"]
    return r.astype({"anio": int, "casos": int}).to_dict(orient="records")


@app.get("/api/por-departamento")
def por_departamento(top: int = 15):
    _check()
    df = _decode(_st["df"].copy(), "dep_enc", "departamento")
    col = "departamento" if "departamento" in df.columns else "dep_enc"
    r   = df.groupby(col)["target"].sum().reset_index()
    r.columns = ["departamento", "casos"]
    r = r.sort_values("casos", ascending=False).head(top)
    return r.astype({"casos": int}).to_dict(orient="records")


@app.get("/api/por-sexo")
def por_sexo():
    _check()
    df = _decode(_st["df"].copy(), "sexo_enc", "sexo")
    col = "sexo" if "sexo" in df.columns else "sexo_enc"
    r   = df.groupby(col)["target"].sum().reset_index()
    r.columns = ["sexo", "casos"]
    total = r["casos"].sum()
    r["porcentaje"] = (r["casos"] / total * 100).round(1)
    return r.astype({"casos": int}).to_dict(orient="records")


@app.get("/api/por-edad")
def por_edad():
    _check()
    df = _decode(_st["df"].copy(), "edad_enc", "grupo_edad")
    col = "grupo_edad" if "grupo_edad" in df.columns else "edad_enc"
    r   = df.groupby(col)["target"].sum().reset_index()
    r.columns = ["grupo_edad", "casos"]
    orden = ["0-4","5-9","10-14","15-17","18-24","25-34","35-44","45-54","55-64","65 y más"]
    r["_ord"] = r["grupo_edad"].apply(lambda x: orden.index(x) if x in orden else 99)
    r = r.sort_values("_ord").drop("_ord", axis=1)
    return r.astype({"casos": int}).to_dict(orient="records")


@app.get("/api/tendencia/{departamento}")
def tendencia(departamento: str):
    _check()
    df = _decode(_st["df"].copy(), "dep_enc", "dep_nom")
    if "dep_nom" in df.columns:
        sub = df[df["dep_nom"].str.upper() == departamento.upper()]
    else:
        raise HTTPException(404, "No hay datos de departamento.")
    if sub.empty:
        raise HTTPException(404, f"'{departamento}' no encontrado.")
    r = sub.groupby("anio")["target"].sum().reset_index()
    r.columns = ["anio", "casos"]
    return r.astype({"anio": int, "casos": int}).to_dict(orient="records")


@app.get("/api/metricas")
def metricas():
    _check()
    return _st["metricas"]


@app.get("/api/opciones")
def opciones():
    _check()
    return _st.get("opciones", {})


class PredReq(BaseModel):
    anio: int = 2025
    departamento: Optional[str] = None
    sexo: Optional[str] = None
    grupo_edad: Optional[str] = None


@app.post("/api/predecir")
def predecir(req: PredReq):
    _check()
    df, modelo, enc, features = (
        _st["df"], _st["modelo"], _st["encoders"], _st["features"]
    )

    vals = {"anio": req.anio}

    def encode_val(col_enc, raw, fallback_col):
        if col_enc in features and col_enc in enc and raw:
            le = enc[col_enc]
            u  = raw.upper().strip()
            if u in le.classes_:
                return int(le.transform([u])[0])
        return int(df[fallback_col].mode()[0]) if fallback_col in df.columns else 0

    vals["dep_enc"]  = encode_val("dep_enc",  req.departamento, "dep_enc")
    vals["sexo_enc"] = encode_val("sexo_enc", req.sexo,         "sexo_enc")
    vals["edad_enc"] = encode_val("edad_enc", req.grupo_edad,   "edad_enc")

    for f in features:
        if f not in vals:
            vals[f] = int(df[f].mode()[0])

    X    = np.array([[vals[f] for f in features]])
    pred = max(0.0, float(modelo.predict(X)[0]))

    return {
        "prediccion": round(pred, 1),
        "anio": req.anio,
        "departamento": req.departamento or "Promedio nacional",
        "sexo": req.sexo or "Todos",
        "grupo_edad": req.grupo_edad or "Todos",
        "confianza": f"± {_st['metricas']['mae']} casos (MAE del modelo)",
        "modelo": "Random Forest Regressor",
    }

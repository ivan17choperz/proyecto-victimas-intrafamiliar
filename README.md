# Proyecto Violencia Intrafamiliar Colombia

Este proyecto incluye un backend en Python con FastAPI y un frontend estático en Vue 3 integrado en `index.html`.

## Archivos clave

- `api_violencia.py`: backend FastAPI que carga el CSV local, entrena un modelo y expone endpoints de análisis y predicción.
- `requirements.txt`: dependencias de Python.
- `index.html`: frontend Vue 3 que consume la API y muestra métricas, gráficos y el predictor.
- `Violencia_intrafamiliar._Colombia,_años_2015_a_2024._Cifras_definitivas_20260601.csv`: datos base.

## Cómo ejecutar

1. Instala las dependencias:

```bash
python -m pip install -r requirements.txt
```

2. Inicia la API:

```bash
uvicorn api_violencia:app --reload --port 8000
```

3. Abre `index.html` en el navegador.

> Si usas un servidor local para el frontend, también funciona con `python -m http.server` desde la carpeta del proyecto.

## Endpoints disponibles

- `GET /api/estado`
- `GET /api/resumen`
- `GET /api/por-anio`
- `GET /api/por-departamento`
- `GET /api/por-sexo`
- `GET /api/por-edad`
- `GET /api/tendencia/{departamento}`
- `GET /api/metricas`
- `GET /api/opciones`
- `POST /api/predecir`

## Notas

- El backend admite datos del CSV local y también intenta usar la API pública si no encuentra el CSV.
- El frontend usa `axios` para conectarse a `http://localhost:8000/api`.

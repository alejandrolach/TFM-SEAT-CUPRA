# TFM — Asistente Virtual para Venta de Vehículos de Ocasión (SEAT/CUPRA)

Trabajo Final de Máster del **Máster Universitario en Ingeniería de Datos Masivos** (La Salle — Universidad Ramon Llull), en colaboración con **SEAT Code**.

Sistema end-to-end que permite buscar y recomendar vehículos de ocasión SEAT y CUPRA mediante consultas en lenguaje natural, usando RAG + LLM multiagente sobre datos curados de [dasweltauto.es](https://www.dasweltauto.es/esp/seat).

## Arquitectura en una mirada

```
Scraping (Playwright, ECS Fargate cron lunes y jueves)
    → Bronze (S3, parquet histórico)
    → Silver (S3, 6 tablas SCD2 + event-log + lifecycle)
    → Gold (S3, 4 tablas curadas SEAT+CUPRA)
    → FAISS (índice vectorial; embeddings bge-m3 local o Amazon Titan)
    → 5 agentes LangGraph (Conversador con perfilado, Interpretador, Buscador, Recomendador, Validador)
    → Streamlit (chat conversacional)
```

La cadena de datos (scraping → bronze → silver → gold → reindexado) está **automatizada en AWS** (event-driven). El índice FAISS se refresca solo: en local por tarea programada y en cloud con un **indexer event-driven** (`tfm-rag-indexer`) que reindexa con Titan al actualizarse gold. El chatbot funciona **en local** para el día a día, pero **también está desplegado en cloud** (Docker → ECR → **ECS Service `tfm-chatbot-svc`**, Fargate): se mantiene **apagado por defecto** (`desired_count=0`) y se enciende solo para demos, para no incurrir en coste 24/7.

## Arrancar el chatbot

Requisitos: Python 3.13, Ollama instalado y daemon en `localhost:11434`, modelo `bge-m3` descargado.

```powershell
venv\Scripts\activate
$env:PYTHONIOENCODING="utf-8"
venv\Scripts\streamlit.exe run frontend/app.py --server.headless true
# → http://localhost:8501
```

Embeddings por defecto: `bge-m3` local (Ollama). Para usar Amazon Titan (Bedrock):
`$env:EMBED_PROVIDER="bedrock"` (requiere credenciales AWS e índice generado con Titan).

> ⚠️ **Al cambiar código en `agents/`, hay que parar Streamlit (Ctrl+C) y relanzarlo**:
> `@st.cache_resource` cachea el grafo, así que recargar el navegador no aplica los cambios.
> Liberar el puerto si queda un proceso colgado: `Get-Process streamlit | Stop-Process -Force`.

## Evaluación cuantitativa

Comparación de **7 estrategias de retrieval (A–G)** —Buscador estructural, FAISS semántico, híbrido secuencial, *late fusion* (RRF simétrico y ponderado) y enrutado condicional (duro y suave)— sobre un *golden set* de **100 consultas** anotadas (P@1/3/5, MRR):

```powershell
$env:PYTHONIOENCODING="utf-8"
venv\Scripts\python.exe -m scripts.evaluar_recomendador
```

**Hallazgo clave:** ninguna intervención del lado del retrieval supera al Buscador estructural → el cuello de botella es el **Interpretador (NLU)**.

## Tests

```powershell
venv\Scripts\python.exe -m pytest tests/ -q
```

**85 tests** de las piezas deterministas (guardrail anti-scrape, fusión RRF, Buscador, Validador, y toda la lógica de **perfilado y gestión de estado conversacional**: reglas necesidad→filtro, cambios/eliminaciones/reinicio de filtros, refinamientos relativos, exclusión de carácter, plazas). Complementados por un **banco E2E con aserciones** (`scripts/banco_conversacional.py`, tabla PASA/FALLA) y una **evaluación de NLU** del Interpretador (`scripts/evaluar_nlu.py`, *golden set* de 40 casos, F1 0,98).

## Estructura del proyecto (vista rápida)

```
.
├── scraping/         Playwright + upload S3
├── processing/       bronze→silver y silver→gold
├── rag/              indexer FAISS + retriever bge-m3
├── agents/           5 agentes + grafo LangGraph
├── frontend/         Streamlit
├── evaluation/       golden set (100 consultas) + script de métricas
├── tests/            suite pytest (piezas deterministas)
├── infrastructure/   Terraform + recursos AWS
└── scripts/          QA, evaluación, refresh_chatbot, utilidades
```

## Mentores

- **Jonathan Del Campo** — Senior Data Scientist, SEAT Code
- **Dr. Marc Rocas Alonso** — Technical Director of Data & Analytics, SEAT Code

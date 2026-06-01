"""
app.py — Interfaz Streamlit del asistente virtual SEAT/CUPRA.

Ejecutar:
    cd C:\\TFM\\TFM\\TFM
    streamlit run frontend/app.py
"""
import html
import itertools
import sys
import traceback
from pathlib import Path

# Asegura que el root del proyecto está en el path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from agents.grafo import DEFAULT_GOLD_DIR, DEFAULT_INDEX_DIR, GrafoConversacion

# ─── Configuración de página ──────────────────────────────────────────────────

st.set_page_config(
    page_title="Asistente SEAT · CUPRA",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─── CSS personalizado ────────────────────────────────────────────────────────

CUSTOM_CSS = """
<style>
    /* === Layout general === */
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 5rem;
        max-width: 1100px;
    }

    /* Oculta el menú de hamburguesa de Streamlit y el footer */
    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }

    /* === Hero banner === */
    .hero {
        background: linear-gradient(135deg, #0E1014 0%, #2A2A2C 70%, #3A2A1F 100%);
        color: #FFFFFF;
        padding: 2rem 2rem 1.5rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        position: relative;
        overflow: hidden;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.08);
    }
    .hero::before {
        content: '';
        position: absolute;
        right: -60px;
        top: -60px;
        width: 240px;
        height: 240px;
        background: radial-gradient(circle, rgba(184, 111, 45, 0.45) 0%, transparent 70%);
        border-radius: 50%;
        pointer-events: none;
    }
    .hero h1 {
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .hero p.tagline {
        color: #BDBDBD;
        margin: 0.4rem 0 1rem;
        font-size: 1.02rem;
    }
    .brand-badges {
        display: flex;
        gap: 0.6rem;
        flex-wrap: wrap;
    }
    .brand-badge {
        display: inline-block;
        font-family: 'Arial Narrow', 'Roboto Condensed', Arial, sans-serif;
        letter-spacing: 0.25em;
        font-weight: 800;
        font-size: 0.78rem;
        padding: 0.4rem 0.9rem 0.35rem;
        border-radius: 4px;
        text-transform: uppercase;
    }
    .brand-seat  { background: #FFFFFF; color: #E2231A; }
    .brand-cupra { background: #B86F2D; color: #FFFFFF; }

    /* === Tarjeta de vehículo === */
    .veh-card {
        background: #FFFFFF;
        border: 1px solid #E8E5E0;
        border-left: 4px solid #B86F2D;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin: 0.65rem 0;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .veh-card:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.07);
    }
    .veh-head {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1rem;
    }
    .veh-title { flex: 1; min-width: 0; }
    .veh-model {
        font-weight: 700;
        font-size: 1.05rem;
        margin: 0;
        color: #0E1014;
        line-height: 1.25;
    }
    .veh-sub {
        color: #6B6B6B;
        font-size: 0.85rem;
        margin-top: 0.2rem;
    }
    .veh-price {
        color: #B86F2D;
        font-weight: 800;
        font-size: 1.55rem;
        white-space: nowrap;
        line-height: 1;
        padding-top: 0.15rem;
    }
    .veh-meta {
        display: flex;
        gap: 1.25rem;
        margin-top: 0.7rem;
        color: #4A4A4A;
        font-size: 0.88rem;
        flex-wrap: wrap;
    }
    .veh-meta .pill {
        background: #F5F2EE;
        padding: 0.18rem 0.55rem;
        border-radius: 4px;
        font-weight: 500;
    }
    .veh-fin {
        margin-top: 0.55rem;
        color: #6B6B6B;
        font-size: 0.85rem;
    }
    .veh-link {
        margin-top: 0.5rem;
    }
    .veh-link a {
        color: #B86F2D;
        font-weight: 600;
        font-size: 0.88rem;
        text-decoration: none;
    }
    .veh-link a:hover { text-decoration: underline; }

    /* === Sidebar === */
    [data-testid="stSidebar"] {
        background: #F8F6F2;
        border-right: 1px solid #EAE5DE;
    }
    [data-testid="stSidebar"] .stMetric {
        background: #FFFFFF;
        padding: 0.5rem 0.75rem;
        border-radius: 8px;
        border: 1px solid #EAE5DE;
    }
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        margin: 0.25rem 0 0.5rem;
    }
    .sidebar-logo {
        width: 38px;
        height: 38px;
        border-radius: 9px;
        background: linear-gradient(135deg, #0E1014 0%, #B86F2D 100%);
        color: white;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.2rem;
        font-weight: 800;
    }
    .sidebar-title {
        font-weight: 800;
        font-size: 1.05rem;
        line-height: 1.2;
        color: #0E1014;
    }
    .sidebar-sub {
        font-size: 0.78rem;
        color: #6B6B6B;
        letter-spacing: 0.06em;
    }
    .filter-chip {
        display: inline-block;
        background: #FFFFFF;
        border: 1px solid #E0DBD2;
        border-left: 3px solid #B86F2D;
        padding: 0.3rem 0.6rem;
        margin: 0.18rem 0.18rem 0.18rem 0;
        border-radius: 6px;
        font-size: 0.82rem;
        color: #2A2A2A;
    }
    .filter-chip b { color: #B86F2D; }

    /* === Chat === */
    [data-testid="stChatMessage"] {
        padding: 1rem 1.15rem;
        border-radius: 12px;
    }
    [data-testid="stChatMessage"][data-testid*="user"] {
        background: #F5F2EE;
    }

    /* === Botones === */
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
"""


# ─── Recursos cacheados ───────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Cargando catálogo, taxonomía e índice FAISS…")
def _cargar_grafo() -> GrafoConversacion:
    return GrafoConversacion()


@st.cache_data
def _cargar_metricas() -> dict:
    path = Path(DEFAULT_GOLD_DIR) / "gold_metricas_mercado.parquet"
    return pd.read_parquet(path).iloc[0].to_dict()


def _fmt(v) -> str:
    try:
        return f"{int(v):,}".replace(",", ".")
    except Exception:
        return str(v)


def _safe(v, default: str = "—") -> str:
    return html.escape(str(v)) if pd.notna(v) and str(v) else default


def _render_vehicle_card(row: pd.Series) -> str:
    """HTML para una tarjeta de vehículo individual."""
    modelo      = _safe(row.get("modelo"), "Vehículo")
    anio        = int(row["anio_modelo"]) if pd.notna(row.get("anio_modelo")) else "—"
    km          = _fmt(row["km"]) if pd.notna(row.get("km")) else "—"
    precio      = (_fmt(row["precio_eur"]) + " €") if pd.notna(row.get("precio_eur")) else "—"
    combustible = _safe(row.get("combustible"), "")
    transmision = _safe(row.get("transmision_tipo"), "")
    ciudad      = row.get("ciudad")
    conces      = row.get("concesionario")
    url         = row.get("url")

    # Subtítulo: año + combustible + transmisión
    subparts = [f"{anio}"]
    if combustible: subparts.append(combustible)
    if transmision: subparts.append(transmision)
    subtitle = " • ".join(subparts)

    # Pills
    pills_html = f'<span class="pill">{km} km</span>'
    if pd.notna(ciudad):
        loc = html.escape(str(ciudad))
        if pd.notna(conces):
            loc += f" · {html.escape(str(conces))}"
        pills_html += f'<span class="pill">{loc}</span>'

    # Financiación
    fin_html = ""
    if pd.notna(row.get("cuota_mensual_eur")) and pd.notna(row.get("plazo_meses")):
        cuota = _fmt(row["cuota_mensual_eur"])
        plazo = int(row["plazo_meses"])
        fin_html = f'<div class="veh-fin">Financiación: <b>{cuota} €/mes</b> a {plazo} meses</div>'

    link_html = ""
    if pd.notna(url):
        link_html = f'<div class="veh-link"><a href="{html.escape(str(url))}" target="_blank">Ver detalles ↗</a></div>'

    return f"""
    <div class="veh-card">
      <div class="veh-head">
        <div class="veh-title">
          <p class="veh-model">{modelo}</p>
          <div class="veh-sub">{subtitle}</div>
        </div>
        <div class="veh-price">{precio}</div>
      </div>
      <div class="veh-meta">{pills_html}</div>
      {fin_html}
      {link_html}
    </div>
    """


def _render_vehicle_cards(df: pd.DataFrame) -> str:
    """Renderiza un DataFrame de candidatos como una lista de tarjetas HTML."""
    cards = [_render_vehicle_card(row) for _, row in df.iterrows()]
    return "".join(cards)


# ─── Estado de sesión ────────────────────────────────────────────────────────

if "mensajes" not in st.session_state:
    # Cada mensaje:
    # {"role", "content", "avisos": list[str], "candidatos": DataFrame|None}
    st.session_state.mensajes        = []
    st.session_state.filtros_previos = None


# ─── Carga de recursos ───────────────────────────────────────────────────────

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

grafo    = _cargar_grafo()
metricas = _cargar_metricas()

historial = [
    {"role": m["role"], "content": m["content"]}
    for m in st.session_state.mensajes
]


# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
          <div class="sidebar-logo">🚗</div>
          <div>
            <div class="sidebar-title">Asistente Virtual</div>
            <div class="sidebar-sub">SEAT · CUPRA</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    if st.button("🔄  Nueva conversación", use_container_width=True):
        st.session_state.mensajes        = []
        st.session_state.filtros_previos = None
        st.rerun()

    st.divider()

    # Métricas del catálogo
    st.markdown("##### Catálogo")
    m = metricas
    col1, col2 = st.columns(2)
    col1.metric("Vehículos", _fmt(m["total_coches_activos"]))
    col2.metric("Precio mediana", f"{_fmt(m['precio_mediana_eur'])} €")
    st.caption(
        f"Precio: {_fmt(m['precio_min_eur'])} – {_fmt(m['precio_max_eur'])} €  \n"
        f"Km medianos: {_fmt(m['km_mediana'])}  \n"
        f"Años: {m['anio_modelo_min']} – {m['anio_modelo_max']}  \n"
        f"{m['pct_con_financiacion']}% con financiación"
    )

    # Filtros activos
    if st.session_state.filtros_previos is not None:
        st.divider()
        st.markdown("##### Filtros activos")
        d = st.session_state.filtros_previos.como_dict()
        chips = []
        for k, v in d.items():
            if k in ("advertencias", "texto_libre") or v is None:
                continue
            chips.append(
                f'<span class="filter-chip">{k.replace("_", " ")}: <b>{html.escape(str(v))}</b></span>'
            )
        if chips:
            st.markdown("".join(chips), unsafe_allow_html=True)
        if st.button("✕  Limpiar filtros", use_container_width=True):
            st.session_state.filtros_previos = None
            st.rerun()

    # Estado del índice FAISS
    st.divider()
    index_ready = (Path(DEFAULT_INDEX_DIR) / "index.faiss").exists()
    if index_ready:
        st.success("Búsqueda semántica activa", icon="✅")
    else:
        st.warning("Índice FAISS pendiente  \n(solo filtros estructurales)", icon="⚠️")


# ─── Hero banner ──────────────────────────────────────────────────────────────

st.markdown(
    """
    <div class="hero">
      <h1>Encuentra tu vehículo ideal</h1>
      <p class="tagline">Asistente conversacional de vehículos de ocasión</p>
      <div class="brand-badges">
        <span class="brand-badge brand-seat">SEAT</span>
        <span class="brand-badge brand-cupra">CUPRA</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ─── Bienvenida (cuando el chat está vacío) ──────────────────────────────────

if not st.session_state.mensajes:
    with st.chat_message("assistant"):
        st.markdown(
            "¡Hola! Soy tu asistente virtual de **SEAT** y **CUPRA**. "
            "Puedo ayudarte a encontrar el vehículo de ocasión perfecto para ti.\n\n"
            "Cuéntame qué buscas: modelo, tipo de carrocería, combustible, "
            "presupuesto, kilómetros máximos… ¡lo que necesites! 🚗"
        )


# ─── Historial del chat ──────────────────────────────────────────────────────

for msg in st.session_state.mensajes:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        cands = msg.get("candidatos")
        if cands is not None and not cands.empty:
            with st.expander(f"📋  Ver los {len(cands)} candidatos considerados"):
                st.markdown(_render_vehicle_cards(cands), unsafe_allow_html=True)

        if msg.get("avisos"):
            with st.expander(f"⚠️  {len(msg['avisos'])} aviso(s) de validación"):
                for a in msg["avisos"]:
                    st.caption(f"• {a}")


# ─── Input del usuario ───────────────────────────────────────────────────────

if prompt := st.chat_input("Escribe tu consulta…"):

    with st.chat_message("user"):
        st.markdown(prompt)

    candidatos_usados: pd.DataFrame = pd.DataFrame()
    avisos: list[str]               = []
    filtros                         = None
    respuesta: str                  = ""
    error_detalle: str | None       = None

    with st.chat_message("assistant"):
        try:
            # Streaming token a token: latencia percibida mucho menor.
            stream = grafo.ejecutar_turno_stream(
                consulta=prompt,
                historial=historial,
                filtros_previos=st.session_state.filtros_previos,
            )
            # Spinner durante el TTFB (Interpretador + Buscador + embeddings + 1er token LLM).
            # Forzar la primera iteración para que el spinner cubra toda esa latencia.
            with st.spinner("Pensando…"):
                try:
                    first_chunk = next(stream)
                except StopIteration:
                    first_chunk = ""
            # Ya tenemos el primer token: streamea el resto de forma fluida.
            respuesta = st.write_stream(itertools.chain([first_chunk], stream))
            # Tras consumir el generador, el grafo expone los metadatos del turno.
            avisos            = grafo.last_avisos
            filtros           = grafo.last_filtros
            candidatos_usados = grafo.last_candidatos
        except Exception as e:
            respuesta     = (
                "Lo siento, ha ocurrido un error al procesar tu consulta. "
                "Vuelve a intentarlo o reformula la pregunta."
            )
            avisos        = [f"Error: {type(e).__name__}: {e}"]
            filtros       = None
            error_detalle = traceback.format_exc()
            st.markdown(respuesta)

        if candidatos_usados is not None and not candidatos_usados.empty:
            with st.expander(f"📋  Ver los {len(candidatos_usados)} candidatos considerados"):
                st.markdown(_render_vehicle_cards(candidatos_usados), unsafe_allow_html=True)

        if error_detalle:
            with st.expander("🐞  Detalle del error (debug)"):
                st.code(error_detalle, language="python")

        if avisos:
            with st.expander(f"⚠️  {len(avisos)} aviso(s) de validación"):
                for a in avisos:
                    st.caption(f"• {a}")

    # Persistir en session_state
    st.session_state.mensajes.append({
        "role":       "user",
        "content":    prompt,
        "avisos":     [],
        "candidatos": None,
    })
    st.session_state.mensajes.append({
        "role":       "assistant",
        "content":    respuesta,
        "avisos":     avisos,
        "candidatos": candidatos_usados,
    })

    if filtros is not None and filtros.tiene_filtros():
        st.session_state.filtros_previos = filtros

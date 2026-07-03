"""Interfaz web del asistente virtual de vehículos de ocasión SEAT y CUPRA.

Es la capa de interacción del sistema, construida con Streamlit. Se encarga de
mostrar el catálogo, recoger la consulta del usuario en lenguaje natural y
presentar la respuesta del asistente como una conversación, con una tarjeta por
cada coche recomendado.

La lógica de negocio no vive aquí, sino en el grafo conversacional
(agents.grafo), que coordina los agentes. Este archivo solo se ocupa de la
presentación: el tema visual, la barra lateral con el resumen del catálogo y el
perfil de búsqueda, el hilo de mensajes y los botones de respuesta rápida.

El archivo está organizado en estos bloques:
  - Configuración de la página y estilos (tema oscuro CUPRA).
  - Carga cacheada del grafo conversacional y de las métricas del catálogo.
  - Funciones que generan el HTML de las tarjetas de vehículo.
  - Estado de sesión (mensajes, filtros acumulados y foco de la conversación).
  - Barra lateral, cabecera, hilo de chat y gestión del turno del usuario.
"""

import base64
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


# ─── Assets de marca (logo + foto) ──────────────────────────────────────────────

ASSETS = ROOT / "frontend" / "assets"


def _asset_b64(name: str) -> str:
    try:
        return base64.b64encode((ASSETS / name).read_bytes()).decode()
    except Exception:
        return ""


LOGO_B64 = _asset_b64("cupra_logo_copper.png")
HERO_B64 = _asset_b64("cupra_hero.jpeg")


# ─── CSS personalizado (tema oscuro deportivo CUPRA) ────────────────────────────

CUSTOM_CSS = """
<style>
    :root {
        --copper:      #C8753F;
        --copper-2:    #E0935C;
        --bg:          #0D0E11;
        --surface:     #17191F;
        --surface-2:   #1E2128;
        --border:      #2A2D35;
        --text:        #ECEAE7;
        --muted:       #969BA6;
    }
    .stApp { background: var(--bg); }
    .main .block-container { padding-top: 1.2rem; padding-bottom: 5rem; max-width: 1080px; }
    #MainMenu, footer { visibility: hidden; }

    /* === Hero con foto de fondo === */
    .hero {
        position: relative; overflow: hidden;
        border-radius: 16px; margin-bottom: 1.4rem;
        padding: 2.7rem 2.2rem 2.4rem;
        background:
            linear-gradient(100deg, rgba(13,14,17,0.97) 0%, rgba(13,14,17,0.82) 42%, rgba(13,14,17,0.30) 100%),
            url("data:image/jpeg;base64,__HERO_B64__");
        background-size: cover; background-position: center right;
        border: 1px solid var(--border);
        box-shadow: 0 14px 44px rgba(0,0,0,0.5);
    }
    .hero-logo { height: 36px; margin-bottom: 0.9rem; opacity: 0.98; }
    .hero h1 {
        font-size: 2.4rem; font-weight: 800; margin: 0;
        letter-spacing: -0.025em; color: #FFFFFF; line-height: 1.08;
    }
    .hero p.tagline { color: #C9CDD4; margin: 0.5rem 0 1.15rem; font-size: 1.04rem; }
    .brand-badges { display: flex; gap: 0.5rem; }
    .brand-badge {
        font: 800 0.72rem/1 'Arial Narrow', 'Roboto Condensed', Arial, sans-serif;
        letter-spacing: 0.22em; padding: 0.45rem 0.85rem 0.4rem;
        border-radius: 5px; text-transform: uppercase;
    }
    .brand-seat  { background: #FFFFFF; color: #0D0E11; }
    .brand-cupra { background: var(--copper); color: #0D0E11; }

    /* === Tarjeta de vehículo === */
    .veh-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-left: 3px solid var(--copper);
        border-radius: 12px;
        padding: 1rem 1.25rem; margin: 0.6rem 0;
        transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
    }
    .veh-card:hover {
        transform: translateY(-2px);
        border-left-color: var(--copper-2);
        box-shadow: 0 8px 28px rgba(200, 117, 63, 0.16);
    }
    .veh-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; }
    .veh-title { flex: 1; min-width: 0; }
    .veh-model { font-weight: 700; font-size: 1.05rem; margin: 0; color: var(--text); line-height: 1.25; }
    .veh-sub { color: var(--muted); font-size: 0.84rem; margin-top: 0.2rem; }
    .veh-price { color: var(--copper); font-weight: 800; font-size: 1.5rem; white-space: nowrap; line-height: 1; padding-top: 0.15rem; }
    .veh-meta { display: flex; gap: 0.5rem; margin-top: 0.7rem; flex-wrap: wrap; }
    .veh-meta .pill {
        background: var(--surface-2); border: 1px solid var(--border);
        color: #C9CDD4; padding: 0.2rem 0.6rem; border-radius: 20px;
        font-size: 0.8rem; font-weight: 500;
    }
    .veh-fin { margin-top: 0.55rem; color: var(--muted); font-size: 0.85rem; }
    .veh-fin b { color: var(--copper-2); }
    .veh-fin-muted { font-style: italic; opacity: 0.7; }
    .veh-link { margin-top: 0.5rem; }
    .veh-link a { color: var(--copper); font-weight: 600; font-size: 0.85rem; text-decoration: none; }
    .veh-link a:hover { text-decoration: underline; color: var(--copper-2); }

    /* === Sidebar === */
    [data-testid="stSidebar"] { background: #101216; border-right: 1px solid var(--border); }
    .sidebar-brand { display: flex; align-items: center; gap: 0.7rem; margin: 0.2rem 0 0.4rem; }
    .sidebar-logo-img { height: 34px; }
    .sidebar-title { font-weight: 800; font-size: 1rem; line-height: 1.15; color: var(--text); }
    .sidebar-sub { font-size: 0.72rem; color: var(--copper); letter-spacing: 0.2em; font-weight: 700; }
    section[data-testid="stSidebar"] h5 {
        color: var(--muted); text-transform: uppercase;
        letter-spacing: 0.1em; font-size: 0.74rem; margin-bottom: 0.4rem;
    }
    [data-testid="stSidebar"] .stMetric {
        background: var(--surface); padding: 0.55rem 0.8rem;
        border-radius: 10px; border: 1px solid var(--border);
    }
    [data-testid="stSidebar"] [data-testid="stMetricValue"] { color: var(--copper); font-size: 1.4rem; }
    .filter-chip {
        display: inline-block; background: var(--surface);
        border: 1px solid var(--border); border-left: 3px solid var(--copper);
        padding: 0.3rem 0.6rem; margin: 0.18rem 0.18rem 0.18rem 0;
        border-radius: 7px; font-size: 0.8rem; color: var(--text);
    }
    .filter-chip b { color: var(--copper-2); }

    /* KPIs compactos del catálogo */
    .kpi-row { display: flex; gap: 0.4rem; margin: 0.1rem 0 0.4rem; }
    .kpi {
        flex: 1; background: var(--surface); border: 1px solid var(--border);
        border-radius: 10px; padding: 0.5rem 0.3rem; text-align: center; min-width: 0;
    }
    .kpi-val { color: var(--copper); font-weight: 800; font-size: 0.98rem; line-height: 1.05; white-space: nowrap; }
    .kpi-lab { color: var(--muted); font-size: 0.6rem; text-transform: uppercase; letter-spacing: 0.05em; margin-top: 0.2rem; }
    .cat-ranges { color: var(--muted); font-size: 0.75rem; margin-top: 0.15rem; }

    /* === Chat === */
    [data-testid="stChatMessage"] {
        background: var(--surface); border: 1px solid var(--border);
        border-radius: 14px; padding: 1rem 1.15rem;
    }
    [data-testid="stChatInput"] textarea { background: var(--surface); }

    /* === Botones === */
    .stButton > button {
        border-radius: 9px; font-weight: 600;
        background: var(--surface); color: var(--text); border: 1px solid var(--border);
    }
    .stButton > button:hover { border-color: var(--copper); color: var(--copper-2); }

    /* === Layout conversación: usuario a la derecha, asistente a la izquierda === */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        margin-left: auto;          /* empuja la burbuja a la derecha */
        max-width: 85%;             /* sin ocupar todo el ancho (evita scroll) */
        background: rgba(200,117,63,0.10);
        border-color: var(--copper);
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        margin-right: auto;
        max-width: 92%;
    }
</style>
""".replace("__HERO_B64__", HERO_B64)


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
    carroceria  = _safe(row.get("tipo_carroceria"), "")
    combustible = _safe(row.get("combustible"), "")
    transmision = _safe(row.get("transmision_tipo"), "")
    potencia    = int(row["potencia_cv"])  if pd.notna(row.get("potencia_cv"))  else None
    plazas      = int(row["num_asientos"]) if pd.notna(row.get("num_asientos")) else None
    ciudad      = row.get("ciudad")
    conces      = row.get("concesionario")
    url         = row.get("url")

    # Subtítulo: año • carrocería • combustible • cambio
    subparts = [f"{anio}"]
    if carroceria:  subparts.append(carroceria)
    if combustible: subparts.append(combustible)
    if transmision: subparts.append(transmision)
    subtitle = " • ".join(subparts)

    # Pills: km, potencia y (solo si son más de 5) plazas, más la ubicación.
    pills_html = f'<span class="pill">{km} km</span>'
    if potencia:
        pills_html += f'<span class="pill">{potencia} CV</span>'
    if plazas and plazas > 5:
        pills_html += f'<span class="pill">{plazas} plazas</span>'
    if pd.notna(ciudad):
        loc = html.escape(str(ciudad))
        if pd.notna(conces):
            loc += f" · {html.escape(str(conces))}"
        pills_html += f'<span class="pill">{loc}</span>'

    # Financiación: línea coherente en TODAS las tarjetas (si no hay datos, se indica).
    if pd.notna(row.get("cuota_mensual_eur")) and pd.notna(row.get("plazo_meses")):
        cuota = _fmt(row["cuota_mensual_eur"])
        plazo = int(row["plazo_meses"])
        fin_html = f'<div class="veh-fin">Financiación: <b>{cuota} €/mes</b> a {plazo} meses</div>'
    else:
        fin_html = '<div class="veh-fin veh-fin-muted">Financiación a consultar</div>'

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
    cards = [_render_vehicle_card(row) for _, row in df.iterrows()]
    return "".join(cards)


# ─── Estado de sesión ────────────────────────────────────────────────────────

if "mensajes" not in st.session_state:
    st.session_state.mensajes            = []
    st.session_state.filtros_previos     = None
    st.session_state.ya_preguntados      = set()   # slots de perfilado ya preguntados
    st.session_state.referencia_previa   = None     # agregados de los candidatos del turno anterior
    st.session_state.candidatos_previos  = None     # coches mostrados (para preguntas de seguimiento)
    st.session_state.opciones_pendientes = None     # opciones de respuesta rápida (botones)
    st.session_state.input_pendiente     = None     # texto inyectado al pulsar un botón


# Etiquetas legibles para el perfil del sidebar
ETIQUETAS_PERFIL = {
    "fabricante": "marca", "carline": "modelo", "combustible": "combustible",
    "combustible_in": "combustible", "transmision_tipo": "cambio",
    "tipo_carroceria": "carrocería", "tipo_carroceria_in": "carrocería",
    "color": "color", "ciudad": "ciudad", "linea_equipamiento": "equipamiento",
    "eficiencia": "etiqueta", "precio_min": "precio mín", "precio_max": "precio máx",
    "km_max": "km máx", "anio_min": "año mín", "anio_max": "año máx",
    "potencia_min": "potencia mín (CV)", "potencia_max": "potencia máx (CV)",
    "cuota_max": "cuota máx (€/mes)",
    "plazas_min": "plazas mín", "plazas_max": "plazas máx", "sin_entrada": "sin entrada",
}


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
        f"""
        <div class="sidebar-brand">
          <img class="sidebar-logo-img" src="data:image/png;base64,{LOGO_B64}" alt="CUPRA"/>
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
        st.session_state.mensajes            = []
        st.session_state.filtros_previos     = None
        st.session_state.ya_preguntados      = set()
        st.session_state.referencia_previa   = None
        st.session_state.candidatos_previos  = None
        st.session_state.opciones_pendientes = None
        st.rerun()

    st.divider()

    # Catálogo (incluye financiación) — bloque KPI propio, legible en sidebar estrecho
    st.markdown("##### Catálogo")
    m = metricas
    st.markdown(
        f"""
        <div class="kpi-row">
          <div class="kpi"><div class="kpi-val">{_fmt(m['total_coches_activos'])}</div><div class="kpi-lab">coches</div></div>
          <div class="kpi"><div class="kpi-val">{_fmt(m['precio_mediana_eur'])} €</div><div class="kpi-lab">mediana</div></div>
          <div class="kpi"><div class="kpi-val">{m['pct_con_financiacion']}%</div><div class="kpi-lab">financ.</div></div>
        </div>
        <div class="cat-ranges">Precio {_fmt(m['precio_min_eur'])}–{_fmt(m['precio_max_eur'])} €  ·  Años {m['anio_modelo_min']}–{m['anio_modelo_max']}</div>
        """,
        unsafe_allow_html=True,
    )

    # Perfil de búsqueda capturado (filtros acumulados durante la conversación)
    if st.session_state.filtros_previos is not None:
        st.markdown("##### Tu perfil de búsqueda")
        d = st.session_state.filtros_previos.como_dict()
        chips = []
        for k, v in d.items():
            if k in ("advertencias", "texto_libre") or v is None or v == []:
                continue
            etiqueta = ETIQUETAS_PERFIL.get(k, k.replace("_", " "))
            if isinstance(v, bool):
                valor = "Sí" if v else "No"
            elif isinstance(v, list):
                valor = " / ".join(str(x) for x in v)
            else:
                valor = str(v)
            chips.append(
                f'<span class="filter-chip">{etiqueta}: <b>{html.escape(valor)}</b></span>'
            )
        if chips:
            st.markdown("".join(chips), unsafe_allow_html=True)
        if st.button("✕  Limpiar perfil", use_container_width=True):
            st.session_state.filtros_previos     = None
            st.session_state.ya_preguntados      = set()
            st.session_state.referencia_previa   = None
            st.session_state.candidatos_previos  = None
            st.session_state.opciones_pendientes = None
            st.rerun()

    # Estado del índice FAISS
    st.markdown("##### Motor de búsqueda")
    index_ready = (Path(DEFAULT_INDEX_DIR) / "index.faiss").exists()
    if index_ready:
        st.success("Búsqueda semántica activa", icon="✅")
    else:
        st.warning("Índice FAISS pendiente  \n(solo filtros estructurales)", icon="⚠️")


# ─── Hero banner ──────────────────────────────────────────────────────────────

st.markdown(
    f"""
    <div class="hero">
      <img class="hero-logo" src="data:image/png;base64,{LOGO_B64}" alt="CUPRA"/>
      <h1>Encuentra tu próximo coche</h1>
      <p class="tagline">Asistente conversacional de vehículos de ocasión SEAT y CUPRA</p>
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
            st.markdown(_render_vehicle_cards(cands), unsafe_allow_html=True)

        if msg.get("avisos"):
            with st.expander(f"⚠️  {len(msg['avisos'])} aviso(s) de validación"):
                for a in msg["avisos"]:
                    st.caption(f"• {a}")


# ─── Input del usuario ───────────────────────────────────────────────────────

# Resolver el input: un botón de respuesta rápida tiene prioridad sobre el texto escrito.
typed_prompt   = st.chat_input("Escribe tu consulta…")
clicked_prompt = st.session_state.input_pendiente
st.session_state.input_pendiente = None
prompt = clicked_prompt or typed_prompt

if prompt:
    # Al enviar algo, las opciones rápidas anteriores dejan de aplicar.
    st.session_state.opciones_pendientes = None

    with st.chat_message("user"):
        st.markdown(prompt)

    candidatos_usados: pd.DataFrame = pd.DataFrame()
    avisos: list[str]               = []
    filtros                         = None
    respuesta: str                  = ""
    error_detalle: str | None       = None
    es_pregunta                     = False
    slot_preguntado                 = ""
    opciones                        = []

    with st.chat_message("assistant"):
        try:
            stream = grafo.ejecutar_turno_stream(
                consulta=prompt,
                historial=historial,
                filtros_previos=st.session_state.filtros_previos,
                ya_preguntados=st.session_state.ya_preguntados,
                referencia_previa=st.session_state.referencia_previa,
                candidatos_previos=st.session_state.candidatos_previos,
            )
            with st.spinner("Pensando…"):
                try:
                    first_chunk = next(stream)
                except StopIteration:
                    first_chunk = ""
            respuesta = st.write_stream(itertools.chain([first_chunk], stream))
            avisos            = grafo.last_avisos
            filtros           = grafo.last_filtros
            candidatos_usados = grafo.last_candidatos
            es_pregunta       = grafo.last_es_pregunta
            slot_preguntado   = getattr(grafo, "last_slot", "")
            opciones          = getattr(grafo, "last_opciones", [])
        except Exception as e:
            respuesta     = (
                "Lo siento, ha ocurrido un error al procesar tu consulta. "
                "Vuelve a intentarlo o reformula la pregunta."
            )
            avisos        = [f"Error: {type(e).__name__}: {e}"]
            filtros       = None
            error_detalle = traceback.format_exc()
            st.markdown(respuesta)

        # Tarjetas de los vehículos recomendados (desplegadas, con enlace a la ficha).
        if candidatos_usados is not None and not candidatos_usados.empty:
            st.markdown(_render_vehicle_cards(candidatos_usados), unsafe_allow_html=True)

        if error_detalle:
            with st.expander("🐞  Detalle del error (debug)"):
                st.code(error_detalle, language="python")

        if avisos:
            with st.expander(f"⚠️  {len(avisos)} aviso(s) de validación"):
                for a in avisos:
                    st.caption(f"• {a}")

    st.session_state.mensajes.append({
        "role": "user", "content": prompt, "avisos": [], "candidatos": None,
    })
    st.session_state.mensajes.append({
        "role": "assistant", "content": respuesta,
        "avisos": avisos, "candidatos": candidatos_usados,
    })

    if filtros is not None and filtros.tiene_filtros():
        st.session_state.filtros_previos = filtros

    # Persistir el conjunto de slots ya tratados (preguntados/cambiados/eliminados),
    # tal cual lo devuelve el grafo. Botones solo si el turno fue una pregunta.
    st.session_state.ya_preguntados = set(getattr(grafo, "last_ya_preguntados",
                                                  st.session_state.ya_preguntados))

    # Referencia de los candidatos mostrados → ancla los refinamientos relativos del
    # próximo turno ("más potencia" = más que el más potente recomendado). Solo se
    # actualiza si hubo búsqueda; se conserva si el turno fue pregunta/respuesta general.
    _ref = getattr(grafo, "last_referencia", None)
    if _ref is not None:
        st.session_state.referencia_previa = _ref

    # Coches mostrados → foco para preguntas de seguimiento ("¿se puede financiar?").
    if candidatos_usados is not None and not candidatos_usados.empty:
        st.session_state.candidatos_previos = candidatos_usados

    st.session_state.opciones_pendientes = opciones if es_pregunta else None


# ─── Botones de respuesta rápida (si la última respuesta fue una pregunta) ──────
if st.session_state.opciones_pendientes:
    st.caption("Pulsa una opción o, si lo prefieres, escríbelo tú mismo en el chat de abajo 👇")
    opts = st.session_state.opciones_pendientes
    cols = st.columns(len(opts))
    for i, (label, texto) in enumerate(opts):
        if cols[i].button(label, key=f"qr_{len(st.session_state.mensajes)}_{i}",
                           use_container_width=True):
            st.session_state.input_pendiente     = texto
            st.session_state.opciones_pendientes = None
            st.rerun()

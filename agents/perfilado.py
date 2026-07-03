"""
perfilado.py — Perfilado conversacional del usuario (preference elicitation).

Define las tres piezas del rediseño conversacional:

  1. SLOTS del perfil (críticos) y cuándo se consideran cubiertos.
  2. REGLAS declarativas de traducción necesidad→filtro (uso, ocupantes,
     carácter, forma de pago).
  3. Lógica para decidir qué slot crítico falta y qué preguntar.

Estrategia híbrida: estas reglas declarativas son la base explicable y
testeable; el LLM del Interpretador cubre lo que no esté contemplado aquí.
Las reglas "blandas" producen CONJUNTOS de valores aceptables que se vuelcan
en los campos *_in de Filtros (aplicados con isin por el Buscador).

Uso típico (desde el Conversador / grafo):
    from agents.perfilado import traducir_necesidades, enriquecer_filtros, siguiente_pregunta

    filtros = interpretador.interpretar(consulta)        # filtros explícitos
    derivados, reglas = traducir_necesidades(consulta)   # necesidades blandas
    filtros = enriquecer_filtros(filtros, derivados)     # sin pisar lo explícito
    pregunta = siguiente_pregunta(filtros)               # None si ya hay suficiente
"""

# ╔═══ ÍNDICE DEL ARCHIVO (autogenerado, no editar a mano) ═══
#   Mapa de lo que contiene este archivo. Las líneas (L..) son orientativas.
#   L111  def   _campo_tiene_valor()
#   L116  def   slot_cubierto()  — True si alguno de los campos del slot ya tiene valor en los fi
#   L121  def   siguiente_slot()  — Devuelve el primer slot (en orden) que NO esté cubierto por lo
#   L141  def   siguiente_pregunta()  — Texto de la pregunta del siguiente slot pendiente (o None si h
#   L250  def   traducir_necesidades()  — Detecta necesidades 'blandas' en el texto y las traduce a camp
#   L301  def   _ref_mas_barato()
#   L309  def   _ref_mas_caro()
#   L317  def   _ref_mas_km()
#   L320  def   _ref_menos_km()
#   L329  def   _ref_mas_potente()
#   L338  def   _ref_menos_potente()
#   L348  def   _ref_mas_nuevo()
#   L379  def   aplicar_refinamiento_relativo()  — Detecta peticiones de ajuste RELATIVO en `texto` y muta `filtr
#   L410  def   aplicar_refinamiento_por_nombre()  — Aplica un refinamiento identificado por nombre (p.ej. 'menos_p
#   L429  def   _num_plazas()
#   L442  def   aplicar_cambio_plazas()  — Si el usuario menciona un nº de plazas, RESETEA el filtro de p
#   L483  def   aplicar_cambio_combustible()  — Detecta menciones de combustible y actualiza el filtro (cambio
#   L565  def   es_reinicio()  — True si el usuario pide empezar desde cero (reset total) o 'ma
#   L581  def   sanear_filtros()  — Coherencia interna del estado tras la fase de actualización. U
#   L623  def   aplicar_exclusion_caracter()  — Carácter deportivo y familiar/confort son EXCLUYENTES: si el u
#   L639  def   aplicar_eliminaciones()  — Pone a None los filtros que el usuario descarta ('olvida/quita
#   L653  def   enriquecer_filtros()  — Aplica los campos derivados de reglas sobre `filtros` SIN pisa
# ╚═══ fin del índice ═══

from __future__ import annotations

import re
from typing import Any

# ─── 1. Slots del perfil ────────────────────────────────────────────────────────
# Cada slot: nombre, si es crítico (bloquea la búsqueda), campos de Filtros que lo
# dan por CUBIERTO, texto de la pregunta y OPCIONES (label visible → texto que se
# inyecta como si el usuario lo hubiera escrito; se procesa por el pipeline normal).
# Orden = orden en que se preguntan (críticos primero, luego refinado).

SLOTS: list[dict[str, Any]] = [
    {
        "nombre": "presupuesto",
        "critico": True,
        "cubre": ("precio_max", "precio_min", "cuota_max"),
        "pregunta": "¿Qué presupuesto manejas? Puedes decirme un precio máximo "
                    "(o una cuota mensual si vas a financiar).",
        "opciones": [
            ("Menos de 20.000 €", "hasta 20000 euros"),
            ("20.000 – 30.000 €", "entre 20000 y 30000 euros"),
            ("30.000 – 45.000 €", "entre 30000 y 45000 euros"),
            ("Más de 45.000 €",   "más de 45000 euros"),
        ],
    },
    {
        "nombre": "uso",
        "critico": True,
        "cubre": ("tipo_carroceria", "tipo_carroceria_in",
                  "combustible", "combustible_in", "potencia_min"),
        "pregunta": "¿Para qué lo vas a usar principalmente?",
        "opciones": [
            ("Ciudad",             "sobre todo para ciudad"),
            ("Carretera y viajes", "para viajes largos por carretera"),
            ("Montaña / mixto",    "para montaña"),
            ("Indiferente",        "uso indiferente"),
        ],
    },
    # NOTA (feedback 14/06): NO se pregunta por el nº de ocupantes. En el catálogo el
    # 99% son de 5 plazas y solo hay de 7, así que la respuesta "hasta 5" no fijaría
    # ningún filtro (sería fricción inútil). El único caso que importa —necesitar 7
    # plazas— el usuario lo verbaliza espontáneamente ("familia numerosa", "7 personas",
    # "7 plazas"), y la regla REGLAS_OCUPANTES/familia_numerosa lo traduce a plazas_min=7
    # desde texto libre. Por eso el slot "ocupantes" se eliminó de la entrevista; el nombre
    # se sigue usando en grafo.py (ya_preguntados) de forma inofensiva.
    {
        "nombre": "combustible",
        "critico": False,
        "cubre": ("combustible", "combustible_in"),
        "pregunta": "¿Tienes preferencia de combustible?",
        "opciones": [
            ("Gasolina",    "gasolina"),
            ("Híbrido",     "híbrido"),
            ("Diésel",      "diésel"),
            ("Eléctrico",   "eléctrico"),
            ("Indiferente", "combustible indiferente"),
        ],
    },
    {
        "nombre": "km",
        "critico": False,
        "cubre": ("km_max",),
        "pregunta": "¿Te importa el kilometraje? Dime un máximo si tienes uno en mente.",
        "opciones": [
            ("Hasta 30.000 km",  "menos de 30000 km"),
            ("Hasta 60.000 km",  "menos de 60000 km"),
            ("Hasta 100.000 km", "menos de 100000 km"),
            ("Indiferente",      "kilometraje indiferente"),
        ],
    },
    {
        "nombre": "transmision",
        "critico": False,
        "cubre": ("transmision_tipo",),
        "pregunta": "¿Prefieres cambio automático o manual?",
        "opciones": [
            ("Automático",  "cambio automático"),
            ("Manual",      "cambio manual"),
            ("Indiferente", "transmisión indiferente"),
        ],
    },
]

_SLOTS_POR_NOMBRE: dict[str, dict[str, Any]] = {s["nombre"]: s for s in SLOTS}


def _campo_tiene_valor(filtros: Any, campo: str) -> bool:
    v = getattr(filtros, campo, None)
    return v is not None and v != []


def slot_cubierto(filtros: Any, slot: dict[str, Any]) -> bool:
    """True si alguno de los campos del slot ya tiene valor en los filtros."""
    return any(_campo_tiene_valor(filtros, c) for c in slot["cubre"])


def siguiente_slot(filtros: Any, ya_preguntados: set[str] | None = None) -> dict[str, Any] | None:
    """
    Devuelve el primer slot (en orden) que NO esté cubierto por los filtros y NO
    se haya preguntado ya. Críticos primero, luego refinado. None si no queda
    ninguno → es momento de buscar.

    Cada slot se pregunta como máximo una vez (gracias a `ya_preguntados`), de modo
    que no hay bucles ni límite artificial de preguntas: el tope natural es el nº
    de slots, y "Indiferente" cierra un slot sin añadir filtro.
    """
    ya = ya_preguntados or set()
    for slot in SLOTS:
        if slot["nombre"] in ya:
            continue
        if slot_cubierto(filtros, slot):
            continue
        return slot
    return None


def siguiente_pregunta(filtros: Any, ya_preguntados: set[str] | None = None) -> str | None:
    """Texto de la pregunta del siguiente slot pendiente (o None si hay que buscar)."""
    slot = siguiente_slot(filtros, ya_preguntados)
    return slot["pregunta"] if slot else None


# ─── 2. Reglas declarativas necesidad→filtro ────────────────────────────────────
# Cada regla: nombre, patrones (regex sobre el texto en minúsculas) y los campos
# de Filtros a fijar. Los campos *_in son conjuntos (OR en el Buscador).

REGLAS_USO: list[dict[str, Any]] = [
    {
        "nombre": "ciudad",
        "patrones": [r"\bciudad\b", r"\burban", r"\baparcar\b", r"\bzbe\b",
                     r"centro de la ciudad", r"para moverme por"],
        "filtros": {"combustible_in": ["Eléctrico", "Híbrido"]},
    },
    {
        "nombre": "montana",
        "patrones": [r"montañ", r"\bnieve\b", r"\besqu[ií]", r"esquiar", r"\b4x4\b",
                     r"todo.?terreno", r"off.?road", r"camino", r"sin asfaltar"],
        "filtros": {"tipo_carroceria_in": ["SUV", "Todo Terreno"], "potencia_min": 150},
    },
    {
        "nombre": "viajes",
        "patrones": [r"viaj", r"carretera", r"autopista", r"autov[ií]a",
                     r"kil[óo]metros largos", r"largas distancias"],
        "filtros": {"tipo_carroceria_in": ["SUV", "Berlina", "Familiar"], "potencia_min": 150},
    },
]

REGLAS_OCUPANTES: list[dict[str, Any]] = [
    {
        "nombre": "familia_numerosa",
        "patrones": [r"familia numerosa", r"7 plazas", r"siete plazas", r"6 plazas",
                     r"seis plazas", r"7 personas", r"siete personas", r"6 personas",
                     r"seis personas", r"muchos ni[ñn]os",
                     # "más de 5" SOLO si va seguido de personas/plazas (no "más de 50k €")
                     r"m[áa]s de (5|cinco)\s*(personas|plazas|ocupantes|pasajeros)"],
        "filtros": {"plazas_min": 7,
                    "tipo_carroceria_in": ["SUV", "Todo Terreno", "Familiar", "Monovolumen"]},
    },
    {
        "nombre": "familia",
        "patrones": [r"famili", r"\bni[ñn]o", r"\bhijo", r"\bperro\b", r"sillita"],
        "filtros": {"tipo_carroceria_in": ["Familiar", "SUV", "Todo Terreno"]},
    },
]

REGLAS_TAMANO: list[dict[str, Any]] = [
    {
        # "Coche grande / espacioso" → carrocerías realmente amplias (no un compacto).
        "nombre": "espacioso",
        "patrones": [r"\bgrande\b", r"espacios", r"\bamplio", r"\bmaletero\b",
                     r"mucho sitio", r"mucho espacio", r"capacidad"],
        "filtros": {"tipo_carroceria_in": ["SUV", "Todo Terreno", "Monovolumen"]},
    },
]

REGLAS_CARACTER: list[dict[str, Any]] = [
    {
        "nombre": "deportivo",
        "patrones": [r"deportiv", r"potente", r"\bpegada\b", r"r[áa]pido",
                     r"prestaciones", r"caballos"],
        "filtros": {"fabricante": "CUPRA", "potencia_min": 180},
    },
    {
        # "Premium" / gama alta / marcas alemanas → CUPRA es la submarca premium del
        # catálogo (descarta los SEAT básicos tipo Ibiza Reference).
        "nombre": "premium",
        "patrones": [r"premium", r"\blujo\b", r"lujos", r"gama alta", r"alta gama",
                     r"\bbmw\b", r"\baudi\b", r"mercedes", r"porsche", r"alem[áa]n"],
        "filtros": {"fabricante": "CUPRA"},
    },
    {
        # OJO: SOLO señales de CONSUMO/eficiencia, NO de precio. "barato",
        # "económico" y "sin ahorros" se refieren a DINERO, no a combustible;
        # forzar electrificado en esos casos provoca over-filtering. (Lección del
        # experimento guiada-vs-one-shot, 07/06: era la única causa de regresión,
        # en la categoría filtro_tecnico — q18/q52/q74.)
        "nombre": "economico",
        "patrones": [r"poco consumo", r"bajo consumo", r"consumo bajo",
                     r"poco gasto", r"gast\w* poco", r"\beficiente", r"ahorrador",
                     r"ahorr\w*\s+(de\s+)?(combustible|gasolina|gas[óo]leo|carburante)"],
        "filtros": {"combustible_in": ["Híbrido", "Eléctrico"]},
    },
]

REGLAS_PAGO: list[dict[str, Any]] = [
    {
        "nombre": "sin_entrada",
        "patrones": [r"sin entrada", r"no tengo ahorr", r"financiar el total",
                     r"sin pagar nada", r"sin desembolso"],
        "filtros": {"sin_entrada": True},
    },
]

TODAS_LAS_REGLAS: list[dict[str, Any]] = (
    REGLAS_USO + REGLAS_OCUPANTES + REGLAS_TAMANO + REGLAS_CARACTER + REGLAS_PAGO
)

# Campo de conjunto → su equivalente "duro" (valor único explícito del usuario).
# Si el usuario fijó el valor único, no añadimos el conjunto derivado (evita conflicto).
EQUIV_SINGLE: dict[str, str] = {
    "tipo_carroceria_in": "tipo_carroceria",
    "combustible_in":     "combustible",
}


def traducir_necesidades(texto: str) -> tuple[dict[str, Any], list[str]]:
    """
    Detecta necesidades 'blandas' en el texto y las traduce a campos de Filtros.

    Returns:
        (derivados, reglas_activadas)
        - derivados: dict campo→valor de Filtros sugeridos por las reglas.
        - reglas_activadas: nombres de las reglas que coincidieron (trazabilidad/tests).
    """
    if not texto:
        return {}, []
    t = texto.lower()
    derivados: dict[str, Any] = {}
    activadas: list[str] = []

    for regla in TODAS_LAS_REGLAS:
        if not any(re.search(p, t) for p in regla["patrones"]):
            continue
        activadas.append(regla["nombre"])
        for campo, valor in regla["filtros"].items():
            if isinstance(valor, list):
                # Conjuntos (*_in): unión sin duplicados.
                conjunto = derivados.setdefault(campo, [])
                for v in valor:
                    if v not in conjunto:
                        conjunto.append(v)
            elif campo.endswith("_min") and campo in derivados:
                # Dos reglas piden un mínimo (p.ej. potencia_min montaña=150 y
                # deportivo=180): gana el MÁS RESTRICTIVO (el mayor).
                derivados[campo] = max(derivados[campo], valor)
            elif campo.endswith("_max") and campo in derivados:
                derivados[campo] = min(derivados[campo], valor)
            else:
                # Escalares no numéricos (fabricante, sin_entrada): la primera gana.
                derivados.setdefault(campo, valor)

    return derivados, activadas


# ─── 3. Refinamientos relativos sobre el perfil previo ──────────────────────────
# Cuando el usuario, tras ver resultados, pide un ajuste relativo ("más barato",
# "con más km", "más potente"…), no da un valor absoluto: hay que AJUSTAR el filtro
# previo. Esto evita que el sistema repita la misma búsqueda. Reglas deterministas.

# patrón (regex) → función que muta `filtros` in-place
# Cada _ref_* recibe `ref`: un dict con agregados de los vehículos REALMENTE mostrados
# en el turno anterior ({potencia_max, precio_min, precio_max, km_min, anio_max}). Así
# "más potencia" significa "más que el más potente que me enseñaste" (anclado a la
# realidad), en vez de saltar a una constante ciega. Si `ref` es None (1ª búsqueda o
# turno sin candidatos), se usa el heurístico anterior como fallback.

def _ref_mas_barato(f, ref=None):
    f.precio_min = None                       # quita el suelo de precio
    base = (ref or {}).get("precio_min")
    if base:
        f.precio_max = int(base) - 1          # más barato que el más barato mostrado
    elif f.precio_max:
        f.precio_max = int(f.precio_max * 0.85)

def _ref_mas_caro(f, ref=None):
    f.precio_max = None
    base = (ref or {}).get("precio_max")
    if base:
        f.precio_min = int(base) + 1          # más caro que el más caro mostrado
    elif f.precio_min:
        f.precio_min = int(f.precio_min * 1.15)

def _ref_mas_km(f, ref=None):
    f.km_max = None                           # quita el tope de km

def _ref_menos_km(f, ref=None):
    base = (ref or {}).get("km_min")
    if base is not None and base > 0:
        f.km_max = int(base) - 1              # menos km que el de menos km mostrado
    elif f.km_max:
        f.km_max = int(f.km_max * 0.5)
    else:
        f.km_max = 30000

def _ref_mas_potente(f, ref=None):
    base = (ref or {}).get("potencia_max")
    if base:
        f.potencia_min = int(base) + 1        # más que el más potente mostrado
    else:
        # Fallback sin referencia: 1er salto a un umbral que excluye los motores de
        # acceso (~95-115 CV); saltos sucesivos suben de 60 en 60.
        f.potencia_min = (f.potencia_min + 60) if f.potencia_min else 150

def _ref_menos_potente(f, ref=None):
    base = (ref or {}).get("potencia_max")
    if base:
        f.potencia_max = int(base) - 1        # menos que el más potente mostrado (techo real)
        return
    # Fallback sin referencia: baja el suelo (no conocemos el techo a recortar).
    if f.potencia_min:
        nuevo = f.potencia_min - 60
        f.potencia_min = nuevo if nuevo > 0 else None

def _ref_mas_nuevo(f, ref=None):
    base = (ref or {}).get("anio_max")
    if base:
        f.anio_min = int(base)                # al menos tan nuevo como el más nuevo mostrado
    else:
        f.anio_min = max(f.anio_min or 0, 2025)

# OJO (bug 14/06): los patrones deben cubrir el VOCABULARIO REAL del usuario, no solo
# una variante. "más potente" casaba pero "más potencia" / "más motor" / "más fuerte"
# NO → el refinamiento era un no-op silencioso. Por eso "más barato" funcionaba y "más
# potencia" parecía ignorado. Misma lección para precio (cueste menos) y resto.
# `menos potente` va ANTES que `más potente` (patrones disjuntos, pero el orden deja claro
# que una rebaja explícita gana). _ref_* muta `filtros` in-place.
REFINAMIENTOS_RELATIVOS: list[tuple[str, Any]] = [
    (r"m[áa]s barat|m[áa]s econ[óo]mic|precio menor|m[áa]s asequible|algo m[áa]s baj|"
     r"que cueste menos|cueste menos|menos dinero|menos presupuesto",                  _ref_mas_barato),
    (r"m[áa]s car[oa]|precio mayor|m[áa]s premium|gama m[áa]s alta|gastar m[áa]s|"
     r"sub[ae].{0,12}presupuesto|ampliar.{0,12}presupuesto",                           _ref_mas_caro),
    (r"m[áa]s km|m[áa]s kil[óo]metr|con m[áa]s km",                                     _ref_mas_km),
    (r"menos km|menos kil[óo]metr|pocos kil[óo]metr",                                   _ref_menos_km),
    (r"menos potent|menos potencia|menor potencia|menos cv|menos caball|menos motor|"
     r"no\s+(?:necesito\s+|quiero\s+|hace\s+falta\s+|me\s+hace\s+falta\s+)?tanta?\s+"
     r"(?:potencia|motor|cv|caballos)|no tan potente|menos br[íi]o|menos deportiv|"
     r"demasiad[ao]s?\s+(?:potencia|cv|caballos|motor)",                                _ref_menos_potente),
    (r"m[áa]s potent|m[áa]s potencia|m[áa]s motor|m[áa]s deportiv|m[áa]s cv|"
     r"m[áa]s caball|m[áa]s pegada|m[áa]s fuerte|m[áa]s r[áa]pid|m[áa]s cilindrada|"
     r"m[áa]s br[íi]o|m[áa]s cabayo",                                                   _ref_mas_potente),
    (r"m[áa]s nuev|m[áa]s recient|m[áa]s moderno",                                      _ref_mas_nuevo),
]


def aplicar_refinamiento_relativo(texto: str, filtros: Any,
                                  referencia: dict | None = None) -> tuple[Any, list[str]]:
    """
    Detecta peticiones de ajuste RELATIVO en `texto` y muta `filtros` (ya fusionado
    con el perfil previo) en consecuencia. Devuelve (filtros, refinamientos_aplicados).
    No hace nada si no hay patrón → no interfiere con búsquedas normales.

    `referencia` (opcional): agregados de los vehículos mostrados en el turno anterior,
    para anclar el ajuste a lo que el usuario REALMENTE vio ("más potencia" = más que el
    más potente recomendado). Si es None, cada regla usa su heurístico de fallback.
    """
    if not texto:
        return filtros, []
    t = texto.lower()
    aplicados: list[str] = []
    for patron, fn in REFINAMIENTOS_RELATIVOS:
        if re.search(patron, t):
            fn(filtros, referencia)
            aplicados.append(fn.__name__.replace("_ref_", ""))
    return filtros, aplicados


# Nombre de intención → función de refinamiento. Lo usa el FALLBACK por LLM: cuando el
# regex no reconoce la frase, el clasificador LLM devuelve una de estas etiquetas (conjunto
# CERRADO) y aquí se aplica el MISMO delta anclado. Así se evita mantener vocabulario sin
# perder el determinismo de la aplicación (el LLM solo elige etiqueta, no genera números).
REFINAMIENTOS_POR_NOMBRE: dict[str, Any] = {
    fn.__name__.replace("_ref_", ""): fn for _patron, fn in REFINAMIENTOS_RELATIVOS
}


def aplicar_refinamiento_por_nombre(nombre: str, filtros: Any,
                                    referencia: dict | None = None) -> bool:
    """Aplica un refinamiento identificado por nombre (p.ej. 'menos_potente'), típicamente
    el que devuelve el clasificador LLM. Devuelve True si el nombre era válido y se aplicó."""
    fn = REFINAMIENTOS_POR_NOMBRE.get(nombre)
    if fn is None:
        return False
    fn(filtros, referencia)
    return True


# ─── 4. Cambio de plazas (reset + fija) ─────────────────────────────────────────
# Cualquier mención de "N plazas" CAMBIA el filtro de plazas (no acumula): resetea el
# previo y fija el nuevo. Resuelve "de 5 plazas" tras "2 plazas".

_NUM_PALABRA = {"un": 1, "uno": 1, "dos": 2, "tres": 3, "cuatro": 4,
                "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9}


def _num_plazas(texto: str) -> int | None:
    t = texto.lower()
    m = re.search(r"\b(\d+)\s*plazas?\b", t)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(un|uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve)\s+plazas?\b", t)
    if m:
        return _NUM_PALABRA[m.group(1)]
    if re.search(r"\bbiplaza", t):
        return 2
    return None


def aplicar_cambio_plazas(texto: str, filtros: Any) -> tuple[Any, bool]:
    """
    Si el usuario menciona un nº de plazas, RESETEA el filtro de plazas previo y fija
    el nuevo (cambio, no acumulación):
      - 2-4 → plazas_max (pocas plazas / biplaza; suele no haber stock → bloqueo honesto)
      - >=6 → plazas_min (familia numerosa)
      - 5   → sin restricción (la mayoría del catálogo tiene 5 plazas)
    Distingue "plazas" de "personas" (solo actúa con la palabra "plazas"/"biplaza").
    """
    n = _num_plazas(texto)
    if n is None:
        return filtros, False
    filtros.plazas_min = None
    filtros.plazas_max = None
    if n <= 4:
        filtros.plazas_max = n
    elif n >= 6:
        filtros.plazas_min = n
    return filtros, True


# ─── 4b. Cambio / negación de combustible ───────────────────────────────────────
# El combustible se "pegaba" entre turnos: si el usuario fijaba "eléctrico" y luego
# pedía "que no sea eléctrico" o "de gasolina/diésel", el LLM no lo extraía de forma
# fiable y el merge conservaba el valor previo → el chatbot seguía mostrando eléctricos
# (bug detectado el 14/06). Esta regla determinista lo resuelve sin depender del LLM.

# (valor canónico en gold_taxonomia, patrón) — Diésel antes que Gasolina por solapamiento textual.
_COMBUSTIBLES: list[tuple[str, str]] = [
    ("Eléctrico", r"el[ée]ctric|\bev\b"),
    ("Híbrido",   r"h[íi]brid"),
    ("Diésel",    r"di[ée]sel|gas[oó]le[oa]|gasoil"),
    ("Gasolina",  r"gasolina"),
    ("GNC",       r"\bgnc\b|gas natural"),
]

# Señal de negación que precede al combustible ("que no sea eléctrico", "sin diésel"…).
_NEG_COMB = (r"(?:que\s+no\s+sea|no\s+sea|no\s+quiero|no\s+me\s+(?:interesa|vale|gusta|convence)|"
             r"nada\s+de|sin|\bni\b)\s+(?:que\s+sea\s+|un\s+|coche\s+|de\s+)*")


def aplicar_cambio_combustible(texto: str, filtros: Any) -> tuple[Any, bool]:
    """Detecta menciones de combustible y actualiza el filtro (cambio, no acumulación):
      - negación ("que no sea eléctrico", "sin diésel") → retira ese combustible del estado.
      - mención positiva única ("mejor gasolina") → fija ese combustible (override del previo).
      - varias ("de gasolina/diésel") → conjunto `combustible_in` (OR), borra el escalar.
    Distingue la negación del combustible de la negación de disponibilidad ("no hay X"),
    porque la señal de negación debe ir DELANTE del combustible. Devuelve (filtros, cambió)."""
    if not texto:
        return filtros, False
    t = texto.lower()
    negados, mencionados = [], []
    for val, pat in _COMBUSTIBLES:
        if not re.search(pat, t):
            continue
        mencionados.append(val)
        if re.search(_NEG_COMB + r"(?:" + pat + r")", t):
            negados.append(val)
    positivos = [v for v in mencionados if v not in negados]
    cambio = False

    for val in negados:
        if getattr(filtros, "combustible", None) == val:
            filtros.combustible = None
            cambio = True
        ci = getattr(filtros, "combustible_in", None)
        if ci and val in ci:
            filtros.combustible_in = [x for x in ci if x != val] or None
            cambio = True

    if positivos:
        if len(positivos) == 1:
            if filtros.combustible != positivos[0] or filtros.combustible_in:
                cambio = True
            filtros.combustible = positivos[0]
            filtros.combustible_in = None
        else:
            filtros.combustible = None
            filtros.combustible_in = list(positivos)
            cambio = True
    return filtros, cambio


# ─── 5. Eliminaciones / "olvida, quita, da igual" ───────────────────────────────
# Poner un filtro a None cuando el usuario lo descarta explícitamente.

ELIMINACIONES: list[tuple[str, str, list[str]]] = [
    ("plazas", r"(olvida|quita|elimina)[^.]{0,25}plaza|da igual[^.]{0,20}plaza|"
               r"no[^.]{0,12}import[^.]{0,12}plaza|da igual que no sea de \d+\s*plaza|"
               r"puede(n)? ser de \d+( o \d+)? plaza",
     ["plazas_min", "plazas_max"]),
    ("cambio", r"olvida[^.]{0,18}(cambio|transmisi)|da igual[^.]{0,14}(el cambio|la transmisi|cambio|transmisi)|"
               r"me da igual[^.]{0,15}(autom|manual|cambio)|"
               r"(manual|autom[áa]tic[oa])\s+tambi[ée]n|tambi[ée]n\s+(me\s+vale\s+)?(el\s+)?(manual|autom[áa]tic)|"
               r"puede ser (manual|autom[áa]tic)|no (hace falta|tiene por qu[ée])[^.]{0,12}(autom|manual)",
     ["transmision_tipo"]),
    ("combustible", r"da igual[^.]{0,14}combustible|me da igual[^.]{0,10}(gasolina|di[ée]sel|el combustible)|"
                    r"da igual (gasolina|el combustible|gasolina o di[ée]sel)|"
                    r"(gasolina|di[ée]sel|h[íi]brid[oa]|el[ée]ctric[oa])\s+tambi[ée]n|"
                    r"tambi[ée]n\s+(busca\s+)?(gasolina|di[ée]sel|h[íi]brid|el[ée]ctric)|"
                    r"puede ser (gasolina|di[ée]sel|h[íi]brid|el[ée]ctric)|no (hace falta|tiene por qu[ée])[^.]{0,12}(gasolina|di[ée]sel|el[ée]ctric|h[íi]brid)",
     ["combustible", "combustible_in"]),
    ("km", r"quita[^.]{0,22}(kil[oó]metr|\bkm\b)|kilometraje indiferente|"
           r"da igual[^.]{0,14}(kil[oó]metr|\bkm\b|kilometraje)",
     ["km_max"]),
    ("precio", r"da igual[^.]{0,14}(presupuesto|precio)|me da igual[^.]{0,18}(cueste|gastar|precio|presupuesto)",
     ["precio_min", "precio_max", "cuota_max"]),
    ("potencia", r"no[^.]{0,12}import[^.]{0,12}(potencia|cv|caball)|da igual[^.]{0,12}(potencia|cv|caball)",
     ["potencia_min"]),
    ("deportivo", r"no (hace falta|tiene por qu[ée]|es necesario)[^.]{0,18}deportiv|ya no[^.]{0,10}deportiv",
     ["potencia_min"]),
]


_REINICIO = re.compile(
    r"olvida(lo)?\s+todo|olvida(\s+todo)?\s+lo\s+anterior|empieza de nuevo|"
    r"empecemos de nuevo|empezar de nuevo|volvamos a empezar|cambia completamente|"
    r"borra(lo)?\s+todo|reinicia(r)?\s+(la\s+)?b[úu]squeda|empezar otra vez|"
    # "mantén solo X": el efecto es idéntico — se descarta el estado previo y se
    # reconstruye con lo que diga ESTE mensaje.
    r"mant[ée]n solo|deja solo|qu[ée]date solo|qu[ée]date con solo|solo mant[ée]n")


def es_reinicio(texto: str) -> bool:
    """True si el usuario pide empezar desde cero (reset total) o 'mantén solo X'
    (reset selectivo: se queda con lo que indique el propio mensaje).
    Ojo: 'olvida lo de 2 plazas' NO es reinicio (es una eliminación de un solo filtro)."""
    return bool(texto and _REINICIO.search(texto.lower()))


# SUV y Todo Terreno son el MISMO segmento de mercado para el usuario: el catálogo
# separa rivales directos (CUPRA Formentor='SUV' vs CUPRA Ateca/SEAT Tarraco='Todo
# Terreno') por una arbitrariedad de la taxonomía, pero nadie pide "un todoterreno, no
# un SUV". Tratarlos como uno evita ocultar coches válidos (bug 14/06: un Ateca VZ de
# 300 CV 'Todo Terreno' quedaba fuera al fijarse tipo_carroceria='SUV', y "más caballos"
# devolvía los 150 CV relajando la potencia en vez de el de 300).
_SEGMENTO_SUV = {"SUV", "Todo Terreno"}


def sanear_filtros(filtros: Any) -> Any:
    """Coherencia interna del estado tras la fase de actualización. Un combustible
    EXPLÍCITO anula la preferencia blanda `combustible_in` (p.ej. la regla 'ciudad'
    sugiere eléctrico/híbrido, pero si el usuario dice 'gasolina', manda gasolina)."""
    if getattr(filtros, "combustible", None) and getattr(filtros, "combustible_in", None):
        filtros.combustible_in = None

    # Unificación SUV ≡ Todo Terreno (ver nota arriba). Si el filtro toca uno de los dos
    # (en singular o en el conjunto), se expande a ambos vía tipo_carroceria_in y se limpia
    # el escalar para no aplicar una igualdad estricta que descarte al gemelo.
    tc  = getattr(filtros, "tipo_carroceria", None)
    tin = getattr(filtros, "tipo_carroceria_in", None)
    if tc in _SEGMENTO_SUV or (tin and _SEGMENTO_SUV & set(tin)):
        nuevo = set(tin or [])
        nuevo |= _SEGMENTO_SUV
        if tc in _SEGMENTO_SUV:
            filtros.tipo_carroceria = None
        filtros.tipo_carroceria_in = sorted(nuevo)
    # Ventana de precio degenerada/invertida por arrastre multi-turno (p.ej. el suelo de
    # "entre 30000 y 45000" se queda pegado mientras el techo baja a 30000 por "menos de
    # 30k" → [30000, 30000] no casa con nadie y el chatbot afirma falsamente "no hay").
    # Cuando los límites se cruzan o colapsan, manda el techo reciente: se descarta el suelo.
    pmin = getattr(filtros, "precio_min", None)
    pmax = getattr(filtros, "precio_max", None)
    if pmin is not None and pmax is not None and pmin >= pmax:
        filtros.precio_min = None
    # Potencia: si el suelo supera al techo (tras varios "menos potencia"), manda el techo.
    potmin = getattr(filtros, "potencia_min", None)
    potmax = getattr(filtros, "potencia_max", None)
    if potmin is not None and potmax is not None and potmin > potmax:
        filtros.potencia_min = None
    return filtros


_CAR_DEPORTIVO = re.compile(
    r"deportiv|potente|m[áa]s caballos|muchos caballos|\bgti\b|coup[ée]|biplaza|"
    r"divertid[oa] de conducir|m[áa]s cv|sportiv|altas? prestaciones")
_CAR_TRANQUILO = re.compile(
    r"familiar|para (la|mi) familia|con ni[ñn]os|maletero|espacios|pr[áa]ctic|"
    r"c[óo]mod|tranquil|sea familiar")


def aplicar_exclusion_caracter(texto: str, filtros: Any) -> tuple[Any, bool]:
    """Carácter deportivo y familiar/confort son EXCLUYENTES: si el usuario pide
    explícitamente lo segundo (y no lo primero), se retira la exigencia de potencia
    que caracterizaba al deportivo. Evita recomendar mezclando 'deportivo' y 'familiar'
    (p.ej. 'no hay CUPRA familiar de 180 CV')."""
    if not texto:
        return filtros, False
    t = texto.lower()
    quiere_dep = bool(_CAR_DEPORTIVO.search(t))
    quiere_tranq = bool(_CAR_TRANQUILO.search(t))
    if quiere_tranq and not quiere_dep and getattr(filtros, "potencia_min", None):
        filtros.potencia_min = None
        return filtros, True
    return filtros, False


def aplicar_eliminaciones(texto: str, filtros: Any) -> tuple[Any, list[str]]:
    """Pone a None los filtros que el usuario descarta ('olvida/quita/da igual X')."""
    if not texto:
        return filtros, []
    t = texto.lower()
    elim: list[str] = []
    for nombre, patron, campos in ELIMINACIONES:
        if re.search(patron, t):
            for c in campos:
                setattr(filtros, c, None)
            elim.append(nombre)
    return filtros, elim


def enriquecer_filtros(filtros: Any, derivados: dict[str, Any]) -> Any:
    """
    Aplica los campos derivados de reglas sobre `filtros` SIN pisar los valores
    explícitos del usuario (lo explícito y lo previo tienen prioridad).
    Modifica `filtros` in-place y lo devuelve.
    """
    for campo, valor in derivados.items():
        # Si el usuario ya fijó el valor único equivalente, no añadimos el conjunto.
        single = EQUIV_SINGLE.get(campo)
        if single and _campo_tiene_valor(filtros, single):
            continue

        actual = getattr(filtros, campo, None)
        if actual is None or actual == []:
            setattr(filtros, campo, list(valor) if isinstance(valor, list) else valor)
        elif isinstance(actual, list) and isinstance(valor, list):
            for v in valor:
                if v not in actual:
                    actual.append(v)
        # si `actual` ya es un escalar con valor, se respeta (no se pisa)

    return filtros

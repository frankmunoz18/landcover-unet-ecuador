"""ArcGIS Pro Field Calculator code block: detailed MAG legend -> generalised classes.

Assigns each photo-interpreted polygon (detailed MAG land-cover legend) to one
of the generalised classes used in the reduced-legend experiments
(``legends/generalized_v2.csv``): PASTO, MATORRAL, BOSQUE, PARAMO,
PLANTACION FORESTAL, INFRAESTRUCTURA, VEGETACION HERBACEA, SUELO AEREAL and
CULTIVO. The generalised layer is then rasterised as the training mask.

Field Calculator (Python parser):
    Expression:  reemplazar_campo(!CAMPO1!)     (CAMPO1 = field with the detailed class name)
    Code block:  paste this file

Rules are checked in order and the first keyword found in the (lower-case)
name wins, so the order matters: "pasto con arboles" -> PASTO, and the forest
species come before the generic "planta". Names matching no rule become CULTIVO.

Originally ``codigo_preclasificacion.txt`` (an if/elif chain with the same
rules in the same order).

NOTE: water bodies (e.g. "lago laguna", "rio doble", "albarrada") match no
rule, so they become CULTIVO. ``generalized_v2`` has no water class;
``generalized_v1`` did (cuerpo_agua).
"""

REGLAS = [
    ("pasto", "PASTO"),
    ("matorral", "MATORRAL"),
    ("vegetacion arbustiva", "MATORRAL"),
    ("bosque", "BOSQUE"),
    ("manglar", "BOSQUE"),
    ("herbaceo", "PARAMO"),        # paramo herbaceo
    ("arbustivo", "PARAMO"),       # paramo arbustivo
    # Forest plantations (species)
    ("cipres", "PLANTACION FORESTAL"),
    ("eucalipto", "PLANTACION FORESTAL"),
    ("pino", "PLANTACION FORESTAL"),
    ("pinon", "PLANTACION FORESTAL"),
    ("roble", "PLANTACION FORESTAL"),
    ("saman", "PLANTACION FORESTAL"),
    ("teca", "PLANTACION FORESTAL"),
    ("caoba", "PLANTACION FORESTAL"),
    ("cedro", "PLANTACION FORESTAL"),
    # Infrastructure and built-up areas
    ("urbano", "INFRAESTRUCTURA"),
    ("urbanizacion", "INFRAESTRUCTURA"),
    ("bypass", "INFRAESTRUCTURA"),
    ("campamento", "INFRAESTRUCTURA"),
    ("canal", "INFRAESTRUCTURA"),
    ("cantera", "INFRAESTRUCTURA"),
    ("casa de hacienda", "INFRAESTRUCTURA"),
    ("complejo", "INFRAESTRUCTURA"),
    ("granja", "INFRAESTRUCTURA"),
    ("deposito", "INFRAESTRUCTURA"),
    ("establo", "INFRAESTRUCTURA"),
    ("estacion", "INFRAESTRUCTURA"),
    ("gasolinera", "INFRAESTRUCTURA"),
    ("ladrillera", "INFRAESTRUCTURA"),
    ("piscicola", "INFRAESTRUCTURA"),
    ("piscina", "INFRAESTRUCTURA"),
    ("pista", "INFRAESTRUCTURA"),
    ("planta", "INFRAESTRUCTURA"),
    ("playa", "INFRAESTRUCTURA"),
    ("red", "INFRAESTRUCTURA"),    # red viaria (road network)
    ("hipodromo", "INFRAESTRUCTURA"),
    ("relleno", "INFRAESTRUCTURA"),
    ("subestacion", "INFRAESTRUCTURA"),
    ("vertedero", "INFRAESTRUCTURA"),
    ("centro poblado", "INFRAESTRUCTURA"),
    ("cementerio", "INFRAESTRUCTURA"),
    ("centro", "INFRAESTRUCTURA"),
    ("zona de pesaje", "INFRAESTRUCTURA"),
    ("vegetacion herbacea", "VEGETACION HERBACEA"),
    # Bare soil, rock outcrops and eroded areas
    ("afloramiento", "SUELO AEREAL"),
    ("erosion", "SUELO AEREAL"),
    ("erosionada", "SUELO AEREAL"),
    ("banco de arena", "SUELO AEREAL"),
]


def reemplazar_campo(campo1):
    nombre = campo1.lower()
    for palabra, clase in REGLAS:
        if palabra in nombre:
            return clase
    return "CULTIVO"

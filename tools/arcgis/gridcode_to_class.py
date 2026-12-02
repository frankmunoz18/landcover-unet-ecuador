"""ArcGIS Pro Field Calculator code block: grid code -> class name.

After a predicted class raster is converted to polygons, each polygon has a
``gridcode`` field holding the class id. This code block fills a text field
with the class name.

Field Calculator (Python parser):
    Expression:  label(!gridcode!)
    Code block:  paste this file and set CLASES to the table of the legend used

The tables come from the original ``Código Clasificación.txt``. The legend
CSVs in ``legends/`` are the reference for every class id.
"""

# Zone 1 (Bellavista) - only the classes that appeared in the predictions.
# Ids follow legends/zone1_bellavista.csv, except 3 (bosque_hmea, "medianamente
# alterado", in the CSV) and 27 (platano in the CSV); check them before use.
CLASES_BELLAVISTA = {
    0: 'unlabeled',
    1: 'arroz',
    2: 'Banano',
    3: 'Bosque Humedo Muy Alterado',
    10: 'Cacao Cafe',
    13: 'Centro Poblado',
    19: 'Matorral Humedo Muy Alterado',
    20: 'Matorral Seco Muy Alterado',
    23: 'Miscelaneo Indiferenciado',
    24: 'Pasto Cultivado',
    25: 'Pasto con Arboles',
    27: 'Unlabeled',
    28: 'Rio Doble',
    30: 'Tierra Agricola Sin Cultivo',
    32: 'Vegetación Herbacea Humeda Muy Alterada',
}

# Colta, 66 classes - ids follow legends/colta_t1.csv.
CLASES_COLTA = {
    0: 'unlabeled',
    1: 'acelga',
    2: 'Albarrada Reservorio',
    3: 'Alcachofa',
    4: 'Alfalfa',
    5: 'Alfalfa_maiz',
    6: 'Area proceso Erosion',
    7: 'Area proceso Urbanización',
    8: 'Area Erosionada',
    9: 'Arveja',
    10: 'Avena Forrajera',
    11: 'Banco arena',
    12: 'Bosque humedo mediana mente alterado',
    13: 'Bosque humedo muy alterado',
    14: 'Bosque humedo poco alterado',
    15: 'Brocoli',
    16: 'Cantera',
    17: 'Cebada',
    18: 'Cebolla Blanca',
    19: 'Cebolla Colorada',
    20: 'Cementerio',
    21: 'Centeno',
    22: 'Centro Poblado',
    23: 'Chocho',
    24: 'Cilantro',
    25: 'Col',
    26: 'Coliflor',
    27: 'Complejo Industrial',
    28: 'Complejo Recreacional',
    29: 'Eucalipto',
    30: 'Haba',
    31: 'Lago laguna',
    32: 'Lechuga',
    33: 'Maiz',
    34: 'Maiz Frejol',
    35: 'Manzanilla',
    36: 'Matorral Humedo Mediana mente alterado',
    37: 'Matorral Humedo muy alterado',
    38: 'Matorral Humedo poco alterado',
    39: 'Melloco',
    40: 'Miscelaneo Cereales',
    41: 'Miscelaneo ciclo Corto',
    42: 'Miscelaneo Hortaliza',
    43: 'Miscelaneo Indiferenciado',
    44: 'Nabo',
    45: 'Oca',
    46: 'Papa',
    47: 'Papa Haba',
    48: 'Paramo Herbaceo medianamente alterado',
    49: 'Paramo Herbaceo muy alterado',
    50: 'Paramo Herbaceo poco alterado',
    51: 'Pasto Cultivado',
    52: 'Pasto Cultivado Arboles',
    53: 'Perejil',
    54: 'Pino',
    55: 'Quinua',
    56: 'Red Viaria',
    57: 'Remolacha',
    58: 'Rio Doble',
    59: 'Tierra agricola sin cultivo',
    60: 'Tomate rinon',
    61: 'Urbano',
    62: 'Vegetacion herbacea humedal muy Alterada',
    63: 'vegetacion herbacea humeda muy Alterada',
    64: 'vertedero_basura',
    65: 'zanahoria_amarilla',
}

CLASES = CLASES_COLTA  # table used by label()


def label(gridcode):
    return CLASES.get(gridcode, 'Otro Valor')

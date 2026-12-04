"""MTF de una fuente en el infinito, parabrisas STEP, lente ideal y sensor.

Ejecutar desde esta carpeta con Python 3.10-3.12:
    python -m pip install numpy scipy matplotlib cadquery
    python mtf_parabrisas_camara.py

El menu permite elegir un escenario por ejecucion. Tambien se puede usar
    python mtf_parabrisas_camara.py --escenario 1
    python mtf_parabrisas_camara.py --escenario 7
Los siete escenarios se calculan por separado. Los defectos ondulatorios son
hipotesis sinteticas, no mediciones ni tolerancias certificadas.
El caso multicapa conserva los espesores totales de vidrio y PVB y busca la
primera cantidad impar de capas que reduce la MTF50 al menos un 30% respecto
al laminado plano de tres capas, en cualquiera de los dos ejes. La busqueda
puede terminar sin alcanzar ese objetivo.
El escenario 7 usa el STEP ideal y prueba incidencias crecientes en pasos
configurables, respecto al angulo de referencia. Se gira el parabrisas respecto
al eje de los rayos y la camara; no se mueve el centro local del vidrio. Se
busca una caida de MTF50 en cualquiera de los ejes, no se muestran barridos.
En el laminado esferico, los detalles de curvatura exageran la flecha solo
para visualizarla; el trazado principal y el calculo usan la geometria real.

Se reutilizan las funciones de Fourier y graficas de mtf_optica.py; no se
modifican los archivos originales. Los parametros editables estan abajo.
En el escenario sin vidrio la grafica del frente de onda usa la escala fija
de -1 a 1 ondas. Los demas casos tambien usan esa escala cuando el valor
absoluto maximo es menor o igual a 1e-8 ondas, para evitar amplificar valores
despreciables; esto cambia solo la visualizacion, no los datos calculados.
La PSF y la MTF 2D se muestran en pseudocolor; las franjas, en escala de grises.

El STEP de ejemplo esta en mm: X e Y son coordenadas CAD, y la luz avanza
hacia -Z CAD. Se muestrean cortes a Y constante de los tres solidos y se
ajustan splines a las cuatro interfaces en una zona limitada del parabrisas.
El extremo de mayor X CAD es el superior y queda hacia la camara; el de menor
X queda abajo. La normal exterior en el punto CAD elegido forma el angulo de
incidencia indicado con los rayos paralelos; no hay giro lateral deliberado.
La distancia al vidrio se mide axialmente desde ese punto exterior a la lente.
Las vistas CAD muestran los solidos completos y una seccion real. Las vistas
del sistema optico muestran el CAD completo y un detalle de la zona local
muestreada para el trazado de rayos; el calculo no usa el CAD fuera de ella.
Los nombres y la geometria se leen del STEP. Para este modelo se supone que
la capa intermedia es PVB y las exteriores son vidrio. El STEP suministrado
no contiene indices de refraccion: se usa N-BK7 (Sellmeier) para el vidrio y
el indice constante 1.4734 del modelo PVB de Zemax, no datos medidos del STEP.
La posicion, orientacion, materiales y propiedades de la camara son hipotesis,
no una calibracion. El eje de la lente pasa por el rayo que entro en el
centro del muestreo; el centro del sensor sigue ese rayo. El sensor es ideal,
continuo y sin respuesta de pixel; su diametro en la figura es ilustrativo.

La lente es una pantalla de fase ideal aplanatica para luz axial; se calcula
el camino optico hasta una esfera de referencia, como en el cuaderno original.
La propagacion PSF/MTF usa la aproximacion escalar de Fourier y pupila uniforme.
No se modelan reflexiones, polarizacion, absorcion, dispersion del sensor ni
la distorsion de una lente real. La reconstruccion es local y no se extrapola.
"""

import argparse
from pathlib import Path

import cadquery as cq
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
from OCP.IFSelect import IFSelect_RetDone
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.STEPControl import STEPControl_Reader
from OCP.StepShape import StepShape_ManifoldSolidBrep
from OCP.TColStd import TColStd_SequenceOfAsciiString
from OCP.gp import gp_Dir, gp_Lin, gp_Pln, gp_Pnt
from scipy.interpolate import RectBivariateSpline

from mtf_optica import (
    form_image, make_target, mtf50, optical_transfer, plot_system,
    pupil_grid, refract,
)


PARAMETROS = {
    "step": Path(__file__).with_name("Vidrio - PVB - Vidrio.STEP"),
    # Centro de los cortes en coordenadas CAD. La luz incide hacia -Z CAD.
    "centro_x_cad_mm": 550.0,
    "centro_y_cad_mm": 0.0,
    "semiancho_cortes_mm": 35.0,
    "puntos_por_corte": 31,
    "angulo_incidencia_deg": 15.0,
    "parabrisas_z_mm": -30.0,     # punto exterior elegido respecto a la lente
    "inicio_rayos_z_mm": -100.0,
    "focal_mm": 99.5,
    "diametro_pupila_mm": 20.0,
    "diametro_sensor_visual_mm": 10.0,
    "sensor_desplazamiento_mm": 0.0,
    "radio_esfera_mm": 15.0,
    "longitud_onda_um": 0.55,
    "indice_pvb": 1.4734,
    "espesores_laminado_mm": (2.10, 1.03, 1.60),
    "radio_esferico_mm": 5000.0,
    "ondulacion_pv_um": 0.1,
    "periodo_ondulacion_mm": 20.0,
    "max_capas": 101,
    "caida_mtf50_objetivo": 0.30,
    "angulo_maximo_busqueda_deg": 65.0,
    "paso_angulo_busqueda_deg": 1.0,
    "caida_mtf50_angulo": 0.30,
    "N": 128,
    "M": 1024,
    "frecuencias_objetivo": [0.1, 0.2, 0.35, 0.5],
    "mostrar_barridos": False,
}

ESCENARIOS = {
    "1": ("Sin vidrio", True),
    "2": ("Vidrio laminado plano", True),
    "3": ("Vidrio laminado esferico", True),
    "4": ("Parabrisas STEP ideal", True),
    "5": ("Parabrisas STEP con defecto simulado", True),
    "6": ("Laminado de muchas capas", True),
    "7": ("Parabrisas STEP con mayor incidencia", True),
}

AZUL_HIELO = "#AED5F5"
AZUL_AZURE = "#367ADF"
AZUL_CIELO = "#4FACE5"
AZUL_FRANCES = "#394988"
AZUL_CARBON = "#353A4C"
TOLERANCIA_FRENTE_ONDAS = 1e-8
COLORES_CAPAS = (AZUL_CIELO, AZUL_AZURE, AZUL_FRANCES)
COLOR_RAYOS = AZUL_CARBON
COLOR_LENTE = AZUL_AZURE
COLOR_SENSOR = AZUL_FRANCES
MAPA_INTENSIDAD = LinearSegmentedColormap.from_list(
    "intensidad", [AZUL_CARBON, AZUL_FRANCES, AZUL_AZURE, AZUL_CIELO, AZUL_HIELO], N=257,
)
MAPA_FRENTE = LinearSegmentedColormap.from_list(
    "frente", [AZUL_CARBON, AZUL_FRANCES, AZUL_HIELO, AZUL_CIELO, AZUL_AZURE], N=257,
)
ESTILO_GRAFICAS = {
    "figure.facecolor": "#F4F7FA",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": AZUL_CIELO,
    "axes.labelcolor": AZUL_CARBON,
    "axes.titleweight": "bold",
    "axes.prop_cycle": plt.cycler(color=[AZUL_FRANCES, AZUL_AZURE, AZUL_CIELO, AZUL_CARBON, AZUL_HIELO]),
    "text.color": AZUL_CARBON,
    "xtick.color": AZUL_CARBON,
    "ytick.color": AZUL_CARBON,
    "grid.color": AZUL_CIELO,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "lines.linewidth": 1.8,
    "legend.framealpha": 0.95,
    "legend.edgecolor": AZUL_CIELO,
}


def intersecciones(intersector, x, y, z_inicial):
    linea = gp_Lin(gp_Pnt(float(x), float(y), float(z_inicial)), gp_Dir(0, 0, 1))
    intersector.Perform(linea, 0.0, 5000.0)
    if not intersector.IsDone():
        raise ValueError(f"Fallo el corte CAD en x={x:.3f}, y={y:.3f}.")
    valores = sorted(z_inicial + intersector.WParameter(i)
                     for i in range(1, intersector.NbPnt() + 1))
    unicos = []
    for valor in valores:
        if not unicos or abs(valor - unicos[-1]) > 1e-5:
            unicos.append(valor)
    if len(unicos) != 2:
        raise ValueError(
            f"El corte CAD en x={x:.3f}, y={y:.3f} tiene {len(unicos)} "
            "intersecciones; cambie el centro o reduzca el semiancho."
        )
    return np.array(unicos)


def cargar_cortes(p):
    if not p["step"].is_file():
        raise FileNotFoundError(f"No existe el STEP: {p['step']}")
    lector = STEPControl_Reader()
    if lector.ReadFile(str(p["step"])) != IFSelect_RetDone:
        raise ValueError(f"No se pudo leer el STEP: {p['step']}")
    unidades = TColStd_SequenceOfAsciiString()
    lector.FileUnits(unidades, TColStd_SequenceOfAsciiString(), TColStd_SequenceOfAsciiString())
    nombres_unidades = [unidades.Value(i).ToCString() for i in range(1, unidades.Length() + 1)]
    modelo = lector.StepModel()
    nombres = []
    for i in range(1, modelo.NbEntities() + 1):
        entidad = modelo.Value(i)
        if isinstance(entidad, StepShape_ManifoldSolidBrep):
            nombres.append(entidad.Name().ToCString())
    if lector.TransferRoots() == 0:
        raise ValueError("No se pudieron transferir los solidos del STEP.")
    solidos = cq.Shape.cast(lector.OneShape()).Solids()
    if len(solidos) != 3:
        raise ValueError(f"Se esperaban 3 solidos en el STEP; se encontraron {len(solidos)}.")
    z_inicial = min(s.BoundingBox().zmin for s in solidos) - 10.0
    datos = []
    cx, cy = p["centro_x_cad_mm"], p["centro_y_cad_mm"]
    for solido in solidos:
        intersector = IntCurvesFace_ShapeIntersector()
        intersector.Load(solido.wrapped, 1e-6)
        extremos = intersecciones(intersector, cx, cy, z_inicial)
        datos.append((solido, intersector, extremos))
    # La luz avanza hacia -Z CAD; la capa central se interpreta como PVB.
    datos.sort(key=lambda dato: dato[2].mean(), reverse=True)
    capas = []
    for (solido, _, extremos), material in zip(datos, ("Vidrio exterior", "PVB", "Vidrio interior")):
        caja = solido.BoundingBox()
        capas.append({"material": material, "solido": solido,
                      "espesor_z_mm": float(extremos[1] - extremos[0]),
                      "volumen_mm3": solido.Volume(),
                      "limites_cad_mm": ((caja.xmin, caja.xmax),
                                         (caja.ymin, caja.ymax),
                                         (caja.zmin, caja.zmax))})
    z_centro = datos[0][2][1]
    n = p["puntos_por_corte"]
    ancho = p["semiancho_cortes_mm"]
    if not isinstance(n, int) or n < 5 or n % 2 == 0 or ancho <= 0:
        raise ValueError("Se requiere un numero impar de al menos 5 puntos y semiancho positivo.")
    eje = np.linspace(-ancho, ancho, n)
    nube = np.empty((4, n, n))
    max_separacion = 0.0

    def medir(x, y):
        nonlocal max_separacion
        # Ejes locales: +x=+X CAD, +y=-Y CAD, +z=-Z CAD.
        exterior, film, interior = [
            intersecciones(dato[1], cx + x, cy - y, z_inicial) for dato in datos
        ]
        gap1 = exterior[0] - film[1]
        gap2 = film[0] - interior[1]
        max_separacion = max(max_separacion, abs(gap1), abs(gap2))
        if max(abs(gap1), abs(gap2)) > 0.02:
            raise ValueError("Las interfaces CAD de vidrio y PVB no coinciden dentro de 0.02 mm.")
        z = np.array([exterior[1], (exterior[0] + film[1]) / 2,
                      (film[0] + interior[1]) / 2, interior[0]])
        if np.any(np.diff(z) >= 0):
            raise ValueError("Las cuatro interfaces CAD no estan ordenadas.")
        return z_centro - z

    for j, y in enumerate(eje):
        for i, x in enumerate(eje):
            nube[:, i, j] = medir(x, y)
    splines = [RectBivariateSpline(eje, eje, superficie, kx=3, ky=3, s=0)
               for superficie in nube]
    # Validacion independiente a mitad de celda, no en los puntos de ajuste.
    medios = (eje[:-1] + eje[1:]) / 2
    indices = np.unique(np.linspace(0, len(medios) - 1, 5, dtype=int))
    errores = []
    for i in indices:
        for j in indices:
            x, y = medios[i], medios[j]
            errores.append(np.array([s.ev(x, y) for s in splines]) - medir(x, y))
    errores = np.asarray(errores)
    return {"eje": eje, "nube": nube, "splines": splines,
            "error_rms_mm": np.sqrt(np.mean(errores**2)),
            "error_max_mm": np.max(np.abs(errores)),
            "separacion_mm": max_separacion, "capas": capas,
            "nombres_step": nombres, "unidades_step": nombres_unidades,
            "centro_z_cad_mm": z_centro}


def indice_bk7(longitud_onda_um):
    """Indice de N-BK7 por Sellmeier, con longitud de onda en micrometros."""
    if not 0.3 <= longitud_onda_um <= 2.5:
        raise ValueError("La longitud de onda para N-BK7 debe estar entre 0.3 y 2.5 um.")
    l2 = longitud_onda_um**2
    b = np.array([1.03961212, 0.231792344, 1.01046945])
    c = np.array([0.00600069867, 0.0200179144, 103.560653])
    return float(np.sqrt(1 + np.sum(b * l2 / (l2 - c))))


class SuperficiePlana:
    def __init__(self, z):
        self.z = z

    def ev(self, x, y, dx=0, dy=0):
        x, y = np.broadcast_arrays(x, y)
        if dx == 0 and dy == 0:
            return np.full(x.shape, self.z)
        if (dx, dy) in ((1, 0), (0, 1)):
            return np.zeros(x.shape)
        raise ValueError("Derivada no soportada para la superficie plana.")


class SuperficieEsferica:
    def __init__(self, radio_exterior, profundidad):
        self.centro = radio_exterior
        self.radio = radio_exterior - profundidad
        if not np.isfinite(self.radio) or self.radio <= 0:
            raise ValueError("El radio esferico debe superar el espesor total.")

    def ev(self, x, y, dx=0, dy=0):
        x, y = np.broadcast_arrays(x, y)
        radicando = self.radio**2 - x**2 - y**2
        if np.any(radicando <= 0):
            raise ValueError("La zona muestreada excede la superficie esferica.")
        raiz = np.sqrt(radicando)
        if (dx, dy) == (0, 0):
            return self.centro - raiz
        if (dx, dy) == (1, 0):
            return x / raiz
        if (dx, dy) == (0, 1):
            return y / raiz
        raise ValueError("Derivada no soportada para la superficie esferica.")


class SuperficieOndulada:
    def __init__(self, base, pico_valle_um, periodo_mm):
        if not np.isfinite(pico_valle_um) or pico_valle_um < 0:
            raise ValueError("La ondulacion pico a valle debe ser no negativa y finita.")
        if not np.isfinite(periodo_mm) or periodo_mm <= 0:
            raise ValueError("El periodo de ondulacion debe ser positivo y finito.")
        self.base = base
        self.amplitud_mm = pico_valle_um * 1e-3 / 2
        self.frecuencia = 2 * np.pi / periodo_mm

    def ev(self, x, y, dx=0, dy=0):
        base = self.base.ev(x, y, dx=dx, dy=dy)
        if (dx, dy) == (0, 0):
            return base + self.amplitud_mm * np.sin(self.frecuencia * x)
        if (dx, dy) == (1, 0):
            return base + self.amplitud_mm * self.frecuencia * np.cos(self.frecuencia * x)
        if (dx, dy) == (0, 1):
            return base
        raise ValueError("Derivada no soportada para la ondulacion.")


def crear_laminado(p, tipo="plano", numero_capas=3, ondulado=False):
    espesores = np.asarray(p["espesores_laminado_mm"], dtype=float)
    if espesores.shape != (3,) or np.any(~np.isfinite(espesores)) or np.any(espesores <= 0):
        raise ValueError("Se requieren tres espesores positivos y finitos.")
    if not isinstance(numero_capas, int) or numero_capas < 3 or numero_capas % 2 == 0:
        raise ValueError("El numero de capas debe ser impar y al menos 3.")
    if tipo not in ("plano", "esferico"):
        raise ValueError(f"Geometria de laminado desconocida: {tipo}.")
    n_vidrio = (numero_capas + 1) // 2
    pesos_vidrio = np.linspace(espesores[0], espesores[2], n_vidrio)
    grosores_vidrio = pesos_vidrio * (espesores[0] + espesores[2]) / pesos_vidrio.sum()
    grosor_pvb = espesores[1] / (numero_capas // 2)
    grosores = []
    materiales = []
    for i in range(numero_capas):
        if i % 2 == 0:
            grosores.append(grosores_vidrio[i // 2])
            materiales.append("vidrio")
        else:
            grosores.append(grosor_pvb)
            materiales.append("pvb")
    grosores = np.asarray(grosores)
    pv = p["ondulacion_pv_um"]
    if ondulado:
        if not np.isfinite(pv) or pv < 0:
            raise ValueError("La ondulacion pico a valle debe ser no negativa y finita.")
        if pv * 1e-3 >= np.min(grosores):
            raise ValueError("La ondulacion puede cruzar interfaces; reduzca su amplitud o el numero de capas.")
    profundidades = np.r_[0.0, np.cumsum(grosores)]
    superficies = []
    for i, profundidad in enumerate(profundidades):
        if tipo == "plano":
            actual = SuperficiePlana(profundidad)
        else:
            actual = SuperficieEsferica(p["radio_esferico_mm"], profundidad)
        if ondulado and 0 < i < numero_capas:
            actual = SuperficieOndulada(actual, pv, p["periodo_ondulacion_mm"])
            if i % 2 == 0:
                actual.amplitud_mm *= -1
        superficies.append(actual)
    return {"tipo": "multicapa" if ondulado else tipo, "splines": superficies,
            "materiales": materiales, "grosores_mm": grosores}


def ondular_step(p, superficie):
    # Una sola interfaz compartida se desplaza; el espesor exterior no cambia.
    copia = dict(superficie)
    copia["splines"] = list(superficie["splines"])
    copia["splines"][1] = SuperficieOndulada(
        copia["splines"][1], p["ondulacion_pv_um"], p["periodo_ondulacion_mm"]
    )
    x, y = np.meshgrid(superficie["eje"], superficie["eje"], indexing="ij")
    z = np.stack([s.ev(x.ravel(), y.ravel()) for s in copia["splines"]])
    if np.any(np.diff(z, axis=0) <= 0):
        raise ValueError("El defecto simulado cruza las interfaces del STEP.")
    copia["tipo"] = "step_ondulado"
    return copia


def buscar_multicapa(p):
    maximo = p["max_capas"]
    umbral = p["caida_mtf50_objetivo"]
    if not isinstance(maximo, int) or maximo < 3:
        raise ValueError("El maximo de capas debe ser un entero de al menos 3.")
    if not np.isfinite(umbral) or not 0 < umbral < 1:
        raise ValueError("La caida objetivo de MTF50 debe estar entre 0 y 1.")
    referencia, _ = simular(p, crear_laminado(p), guardar_vertices=False)
    ref = np.array([referencia["mtf50_x"], referencia["mtf50_y"]])
    if np.any(~np.isfinite(ref)) or np.any(ref <= 0):
        raise ValueError("La referencia plana no tiene una MTF50 valida.")
    print(f"Buscando una caida del {umbral * 100:.1f}% con hasta {maximo} capas...")
    for cantidad in range(3, maximo + 1, 2):
        superficie = crear_laminado(p, numero_capas=cantidad, ondulado=True)
        resultado, _ = simular(p, superficie, guardar_vertices=False)
        actual = np.array([resultado["mtf50_x"], resultado["mtf50_y"]])
        if np.any(~np.isfinite(actual)):
            raise ValueError(f"No se pudo determinar la MTF50 para {cantidad} capas.")
        caida = (ref - actual) / ref
        if np.any(caida >= umbral):
            break
    alcanzado = bool(np.any(caida >= umbral))
    superficie["busqueda"] = {
        "alcanzado": alcanzado, "capas": cantidad,
        "referencia_mtf50": ref, "caidas": caida,
    }
    return superficie


def buscar_incidencia(p, superficie):
    inicio = p["angulo_incidencia_deg"]
    maximo = p["angulo_maximo_busqueda_deg"]
    paso = p["paso_angulo_busqueda_deg"]
    umbral = p["caida_mtf50_angulo"]
    if not all(np.isfinite(v) for v in (inicio, maximo, paso, umbral)):
        raise ValueError("Los parametros de busqueda angular deben ser finitos.")
    if not 0 <= inicio < maximo < 90 or paso <= 0 or paso > maximo - inicio:
        raise ValueError("Revise el angulo de referencia, el maximo y el paso de busqueda.")
    if not 0 < umbral < 1:
        raise ValueError("La caida objetivo de MTF50 angular debe estar entre 0 y 1.")
    referencia, _ = simular(p, superficie, guardar_vertices=False)
    ref = np.array([referencia["mtf50_x"], referencia["mtf50_y"]])
    if np.any(~np.isfinite(ref)) or np.any(ref <= 0):
        raise ValueError("La referencia angular no tiene una MTF50 valida.")
    print(f"Buscando una caida del {100 * umbral:.1f}% desde {inicio:g} grados, "
          f"con paso de {paso:g} grados hasta {maximo:g} grados...", flush=True)
    cantidad = int(np.floor((maximo - inicio) / paso + 1e-10))
    for i in range(1, cantidad + 1):
        angulo = inicio + i * paso
        caso = dict(p, angulo_incidencia_deg=angulo)
        try:
            resultado, _ = simular(caso, superficie, guardar_vertices=False)
        except ValueError as error:
            raise ValueError(f"No se pudo evaluar la incidencia de {angulo:g} grados: {error}") from error
        actual = np.array([resultado["mtf50_x"], resultado["mtf50_y"]])
        if np.any(~np.isfinite(actual)):
            raise ValueError(f"No se pudo determinar la MTF50 a {angulo:g} grados.")
        caida = (ref - actual) / ref
        if np.any(caida >= umbral):
            break
    return caso, referencia, {
        "angulo_referencia": inicio,
        "alcanzado": bool(np.any(caida >= umbral)),
        "caidas": caida,
    }


def rotacion(p, superficie):
    angulo = p["angulo_incidencia_deg"]
    if not 0 <= angulo < 90:
        raise ValueError("El angulo de incidencia debe estar entre 0 y 90 grados.")
    spline = superficie["splines"][0]
    normal = np.array([-float(spline.ev(0, 0, dx=1)),
                       -float(spline.ev(0, 0, dy=1)), 1.0])
    a = np.arctan2(normal[1], normal[2])
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)],
                   [0, np.sin(a), np.cos(a)]])
    normal = rx @ normal
    b = -np.deg2rad(angulo) - np.arctan2(normal[0], normal[2])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0],
                   [-np.sin(b), 0, np.cos(b)]])
    return ry @ rx


def trazar_laminado(xy, p, superficie, guardar_vertices=True):
    xy = np.atleast_2d(xy)
    origen = np.column_stack((xy, np.full(len(xy), p["inicio_rayos_z_mm"])))
    direccion = np.tile([0.0, 0.0, 1.0], (len(xy), 1))
    centro = np.array([0.0, 0.0, p["parabrisas_z_mm"]])
    r = rotacion(p, superficie)
    puntos = (origen - centro) @ r
    direcciones = direccion @ r
    camino = np.zeros(len(xy))
    vertices = [origen] if guardar_vertices else None
    ng = indice_bk7(p["longitud_onda_um"])
    npvb = p["indice_pvb"]
    if not np.isfinite(npvb) or npvb <= 0:
        raise ValueError("El indice del PVB debe ser positivo y finito.")
    materiales = superficie.get("materiales", ["vidrio", "pvb", "vidrio"])
    if len(superficie["splines"]) != len(materiales) + 1:
        raise ValueError("El numero de interfaces no coincide con el de capas.")
    if any(material not in ("vidrio", "pvb") for material in materiales):
        raise ValueError("El laminado contiene un material desconocido.")
    indices = [1.0] + [ng if material == "vidrio" else npvb for material in materiales] + [1.0]
    limite = p["semiancho_cortes_mm"]
    for k, spline in enumerate(superficie["splines"]):
        z0 = float(spline.ev(0, 0))
        dx0 = float(spline.ev(0, 0, dx=1))
        dy0 = float(spline.ev(0, 0, dy=1))
        denominador = direcciones[:, 2] - dx0 * direcciones[:, 0] - dy0 * direcciones[:, 1]
        if np.any(np.abs(denominador) < 1e-10):
            raise ValueError("Un rayo es tangente al plano inicial de una interfaz.")
        t = (z0 + dx0 * puntos[:, 0] + dy0 * puntos[:, 1] - puntos[:, 2]) / denominador
        for _ in range(20):
            hit = puntos + t[:, None] * direcciones
            x, y = hit[:, 0], hit[:, 1]
            if np.any(np.abs(x) > limite) or np.any(np.abs(y) > limite):
                raise ValueError("Un rayo sale de la zona muestreada; aumente el semiancho.")
            z = spline.ev(x, y)
            dx = spline.ev(x, y, dx=1)
            dy = spline.ev(x, y, dy=1)
            derivada = direcciones[:, 2] - dx * direcciones[:, 0] - dy * direcciones[:, 1]
            if np.any(np.abs(derivada) < 1e-10):
                raise ValueError("Un rayo es tangente a una interfaz.")
            correccion = (hit[:, 2] - z) / derivada
            t -= correccion
            if np.max(np.abs(correccion)) < 1e-9:
                break
        else:
            raise ValueError(f"No convergio la interseccion con la interfaz {k + 1}.")
        if np.any(t <= 0) or not np.all(np.isfinite(t)):
            raise ValueError("La secuencia de interfaces no es alcanzable por los rayos.")
        puntos += t[:, None] * direcciones
        camino += indices[k] * t
        normales = np.column_stack((-dx, -dy, np.ones(len(x))))
        normales /= np.linalg.norm(normales, axis=1)[:, None]
        direcciones = refract(direcciones, normales, indices[k], indices[k + 1])
        if guardar_vertices:
            vertices.append(puntos @ r.T + centro)
    puntos = puntos @ r.T + centro
    direcciones = direcciones @ r.T
    if np.any(direcciones[:, 2] <= 0):
        raise ValueError("Los rayos emergentes no avanzan hacia la lente.")
    t = -puntos[:, 2] / direcciones[:, 2]
    if np.any(t <= 0):
        raise ValueError("El parabrisas debe estar completamente antes de la lente.")
    camino += t
    puntos += t[:, None] * direcciones
    if guardar_vertices:
        vertices.append(puntos.copy())
        vertices = np.stack(vertices, axis=1)
    return puntos, direcciones, camino, vertices


def rayos_en_pupila(xy_destino, p, superficie, centro_lente, guardar_vertices=True):
    # Inversion del mapeo de rayos paralelos a la pupila real de la lente.
    origen = xy_destino.copy()
    for _ in range(8):
        puntos, direcciones, camino, vertices = trazar_laminado(
            origen, p, superficie, guardar_vertices=guardar_vertices
        )
        error = puntos[:, :2] - centro_lente - xy_destino
        if np.max(np.abs(error)) < 1e-7:
            return puntos, direcciones, camino, vertices
        delta = 1e-3
        px = trazar_laminado(origen + [delta, 0], p, superficie, False)[0][:, :2]
        py = trazar_laminado(origen + [0, delta], p, superficie, False)[0][:, :2]
        jx = (px - puntos[:, :2]) / delta
        jy = (py - puntos[:, :2]) / delta
        det = jx[:, 0] * jy[:, 1] - jy[:, 0] * jx[:, 1]
        if np.any(np.abs(det) < 1e-8):
            raise ValueError("El mapeo de la pupila es singular; revise la geometria.")
        origen[:, 0] -= (jy[:, 1] * error[:, 0] - jy[:, 0] * error[:, 1]) / det
        origen[:, 1] -= (-jx[:, 1] * error[:, 0] + jx[:, 0] * error[:, 1]) / det
    raise ValueError("No convergio el muestreo de la pupila de la lente.")


def simular(p, superficie=None, guardar_vertices=True):
    n, m = p["N"], p["M"]
    f, diametro = p["focal_mm"], p["diametro_pupila_mm"]
    radio = p["radio_esfera_mm"]
    sensor_z = f + p["sensor_desplazamiento_mm"]
    if (not isinstance(n, int) or not isinstance(m, int) or n < 8
            or m < 2 * n or f <= 0 or diametro <= 0 or p["longitud_onda_um"] <= 0
            or not 0 < radio < sensor_z or p["inicio_rayos_z_mm"] >= p["parabrisas_z_mm"]):
        raise ValueError("Revise N, M, foco, pupila, longitud de onda y posiciones.")
    X, Y, mask = pupil_grid(n)
    xy = np.column_stack((X[mask], Y[mask])) * diametro / 2
    xy = np.vstack((xy, [0.0, 0.0]))
    if superficie is None:
        centro_lente = np.zeros(2)
        puntos = np.column_stack((xy, np.zeros(len(xy))))
        direcciones = np.tile([0.0, 0.0, 1.0], (len(xy), 1))
        camino = np.full(len(xy), -p["inicio_rayos_z_mm"])
        vertices = (np.stack((puntos + [0, 0, p["inicio_rayos_z_mm"]], puntos), axis=1)
                    if guardar_vertices else None)
    else:
        principal = trazar_laminado(np.zeros((1, 2)), p, superficie)
        centro_lente = principal[0][0, :2].copy()
        puntos, direcciones, camino, vertices = rayos_en_pupila(
            xy, p, superficie, centro_lente, guardar_vertices=guardar_vertices
        )

    # La fase de la lente colima el camino desde la lente al foco axial.
    distancia_foco = np.sqrt(f**2 + np.sum(xy**2, axis=1))
    camino += f - distancia_foco
    tangencial = direcciones[:, :2] - xy / distancia_foco[:, None]
    cuadrado_z = 1 - np.sum(tangencial**2, axis=1)
    if np.any(cuadrado_z <= 0):
        raise ValueError("La lente ideal no admite este angulo de incidencia.")
    salida = np.column_stack((tangencial, np.sqrt(cuadrado_z)))
    centro_sensor = np.r_[centro_lente, 0.0] + sensor_z * salida[-1] / salida[-1, 2]
    offset = puntos - centro_sensor
    b = np.sum(salida * offset, axis=1)
    disc = b**2 - (np.sum(offset**2, axis=1) - radio**2)
    if np.any(disc < 0):
        raise ValueError("Los rayos no intersectan la esfera de referencia; ajuste su radio.")
    t = -b - np.sqrt(disc)
    if np.any(t <= 0):
        raise ValueError("La esfera de referencia debe quedar despues de la lente.")
    camino += t
    W = np.zeros((n, n))
    W[mask] = (camino[:-1] - camino[-1]) / (p["longitud_onda_um"] * 1e-3)
    psf, otf = optical_transfer(W, mask, m)
    frecuencias = np.arange(n + 1) / n
    mx, my = np.abs(otf[0, :n + 1]), np.abs(otf[:n + 1, 0])
    objetivo = make_target(m, n, p["frecuencias_objetivo"])
    if guardar_vertices:
        sensor = puntos + (sensor_z / salida[:, 2])[:, None] * salida
        vertices = np.concatenate((vertices, sensor[:, None, :]), axis=1)
    na = (diametro / 2) / np.sqrt(f**2 + (diametro / 2)**2)
    optics = {"N": n, "M": m, "NA": na, "wavelength_um": p["longitud_onda_um"]}
    resultado = {"wavefront": W, "pupil_mask": mask, "psf": psf, "otf": otf,
                 "frequencies_normalized": frecuencias, "mtf_x": mx, "mtf_y": my,
                 "mtf50_x": mtf50(frecuencias, mx), "mtf50_y": mtf50(frecuencias, my),
                 "rms_waves": np.std(W[mask]), "target": objetivo,
                 "image": form_image(objetivo, otf), "vertices": vertices,
                 "centro_lente": centro_lente, "centro_sensor": centro_sensor}
    return resultado, optics


def seccion_cad(solido, y_cad):
    seccion = BRepAlgoAPI_Section(
        solido.wrapped, gp_Pln(gp_Pnt(0, y_cad, 0), gp_Dir(0, 1, 0)), False,
    )
    seccion.Build()
    if not seccion.IsDone():
        raise ValueError("No se pudo obtener la seccion CAD.")
    aristas = cq.Shape.cast(seccion.Shape()).Edges()
    if not aristas:
        raise ValueError("El plano de seccion CAD no corta el solido.")
    return [np.array([v.toTuple() for v in arista.sample(0.5)[0]]) for arista in aristas]


def malla_cad(capa):
    if "malla" not in capa:
        vertices, triangulos = capa["solido"].tessellate(2.0, 0.2)
        if not vertices or not triangulos:
            raise ValueError(f"No se pudo mallar la capa {capa['material']}.")
        capa["malla"] = (np.array([v.toTuple() for v in vertices]), np.asarray(triangulos))
    return capa["malla"]


def graficar_cad(p, superficie):
    """Muestra los tres solidos CAD completos y su seccion a Y constante."""
    figura = plt.figure(figsize=(16, 7), constrained_layout=True)
    ax = figura.add_subplot(121)
    ax_despiece = figura.add_subplot(122, projection="3d")
    separacion_visual = 100.0
    colores = COLORES_CAPAS
    leyenda = []
    limites = []
    for k, (capa, color) in enumerate(zip(superficie["capas"], colores)):
        for puntos in seccion_cad(capa["solido"], p["centro_y_cad_mm"]):
            ax.plot(puntos[:, 0], puntos[:, 2], color=color, linewidth=1.5)
        coordenadas, triangulos = malla_cad(capa)
        desplazada = coordenadas.copy()
        desplazada[:, 2] -= k * separacion_visual
        ax_despiece.add_collection3d(
            Poly3DCollection(desplazada[triangulos],
                             facecolor=color, edgecolor="none", alpha=0.65)
        )
        leyenda.append(Patch(facecolor=color, alpha=0.5, label=capa["material"]))
        limites.append(capa["limites_cad_mm"])
    limites = np.asarray(limites)
    minimos = limites[:, :, 0].min(axis=0)
    maximos = limites[:, :, 1].max(axis=0)
    ax.axvline(p["centro_x_cad_mm"], color=COLOR_SENSOR, linestyle=":", linewidth=1,
               label="Centro de la zona optica")
    ax.set(title=f"Seccion CAD real: Y = {p['centro_y_cad_mm']:.1f} mm",
           xlabel="X CAD (mm)", ylabel="Z CAD (mm)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    ax.legend(handles=leyenda + [ax.lines[-1]], fontsize=8)
    minimos_despiece = minimos.copy()
    minimos_despiece[2] -= 2 * separacion_visual
    ax_despiece.set_xlim(minimos[0], maximos[0])
    ax_despiece.set_ylim(minimos[1], maximos[1])
    ax_despiece.set_zlim(minimos_despiece[2], maximos[2])
    ax_despiece.set_box_aspect(maximos - minimos_despiece)
    ax_despiece.set(
        title=f"Despiece 3D: separacion visual de {separacion_visual:.0f} mm en Z por capa\n"
              "(desplazamiento solo para visualizar; no se usa en el calculo)",
        xlabel="X CAD (mm)", ylabel="Y CAD (mm)", zlabel="Z CAD desplazado (mm)",
    )
    ax_despiece.legend(handles=leyenda, loc="upper left", fontsize=8)
    return figura


def graficar_geometria(p, superficie, resultado):
    eje = superficie["eje"]
    xx, yy = np.meshgrid(eje, eje, indexing="ij")
    r = rotacion(p, superficie)
    centro = np.array([0, 0, p["parabrisas_z_mm"]])
    figuras = plt.figure(figsize=(16, 12), constrained_layout=True)
    rejilla = figuras.add_gridspec(2, 2, height_ratios=[1, 1.7])
    ax = figuras.add_subplot(rejilla[0, 0])
    ax3 = figuras.add_subplot(rejilla[0, 1], projection="3d")
    detalle = figuras.add_subplot(rejilla[1, 0])
    detalle3 = figuras.add_subplot(rejilla[1, 1], projection="3d")
    colores = COLORES_CAPAS

    def cad_a_optico(coordenadas):
        local = np.column_stack((
            coordenadas[:, 0] - p["centro_x_cad_mm"],
            p["centro_y_cad_mm"] - coordenadas[:, 1],
            superficie["centro_z_cad_mm"] - coordenadas[:, 2],
        ))
        return local @ r.T + centro

    todos_puntos = []
    for capa, color in zip(superficie["capas"], colores):
        for puntos in seccion_cad(capa["solido"], p["centro_y_cad_mm"]):
            puntos = cad_a_optico(puntos)
            ax.plot(puntos[:, 2], puntos[:, 0], color=color, linewidth=1.2)
        coordenadas, triangulos = malla_cad(capa)
        xyz = cad_a_optico(coordenadas)
        todos_puntos.append(xyz)
        ax3.add_collection3d(Poly3DCollection(
            xyz[triangulos][:, :, [2, 1, 0]], facecolor=color,
            edgecolor="none", alpha=0.25,
        ))

    perfiles = []
    puntos_detalle = []
    for k, spline in enumerate(superficie["splines"]):
        z = spline.ev(xx.ravel(), yy.ravel()).reshape(xx.shape)
        xyz = np.stack((xx, yy, z), axis=-1) @ r.T + centro
        puntos_detalle.append(xyz.reshape(-1, 3))
        medio = len(eje) // 2
        perfiles.append(xyz[:, medio, :])
        color = colores[min(k, 2)]
        detalle.plot(xyz[:, medio, 2], xyz[:, medio, 0], color=color, linewidth=0.9)
        detalle3.plot_surface(xyz[:, :, 2], xyz[:, :, 1], xyz[:, :, 0],
                              color=color, alpha=0.25, linewidth=0)
    for k, (capa, color) in enumerate(zip(superficie["capas"], colores)):
        contorno = np.concatenate((perfiles[k], perfiles[k + 1][::-1]))
        detalle.fill(contorno[:, 2], contorno[:, 0], color=color, alpha=0.3)
    vertices = resultado["vertices"]
    todos_puntos.append(vertices.reshape(-1, 3))
    puntos_detalle.append(vertices.reshape(-1, 3))
    n = p["N"]
    X, Y, mask = pupil_grid(n)
    seleccion = np.flatnonzero((np.abs(Y[mask]) < 1.1 / n) &
                                (np.abs(X[mask]) < 0.9))[::max(1, n // 12)]
    seleccion = np.r_[seleccion, len(vertices) - 1]
    for i in seleccion:
        v = vertices[i]
        for axis in (ax, detalle):
            axis.plot(v[:, 2], v[:, 0], color=COLOR_RAYOS, alpha=0.65, linewidth=0.8)
    for i in np.linspace(0, len(vertices) - 2, min(30, len(vertices) - 1), dtype=int):
        v = vertices[i]
        for axis in (ax3, detalle3):
            axis.plot(v[:, 2], v[:, 1], v[:, 0], color=COLOR_RAYOS, alpha=0.55, linewidth=0.7)
    lens_x, lens_y = resultado["centro_lente"]
    sensor = resultado["centro_sensor"]
    for z, x, nombre, color, d in [
        (0, lens_x, "Lente ideal", COLOR_LENTE, p["diametro_pupila_mm"] / 2),
        (sensor[2], sensor[0], "Sensor (esquematico)", COLOR_SENSOR,
         p["diametro_sensor_visual_mm"] / 2),
    ]:
        ax.plot([z, z], [x - d, x + d], color=color, linewidth=2, label=nombre)
        detalle.plot([z, z], [x - d, x + d], color=color, linewidth=2)
        theta = np.linspace(0, 2 * np.pi, 80)
        cy = lens_y if z == 0 else sensor[1]
        for axis in (ax3, detalle3):
            axis.plot(np.full_like(theta, z), cy + d * np.sin(theta),
                      x + d * np.cos(theta), color=color, linewidth=2)
    ax.set(title="Corte CAD completo y rayos",
           xlabel="z optico (mm)", ylabel="x optico (mm)")
    ax.set_aspect("equal", adjustable="box")
    leyenda = [Patch(facecolor=color, alpha=0.5, label=capa["material"])
               for capa, color in zip(superficie["capas"], colores)]
    ax.legend(handles=leyenda + ax.lines[-2:], fontsize=8, loc="upper right")
    ax.grid(True)
    detalle.set(title="Detalle ampliado: camara, rayos y zona del ajuste",
                xlabel="z optico (mm)", ylabel="x optico (mm)")
    detalle.set_aspect("equal", adjustable="box")
    detalle.grid(True)
    detalle3.set(title="Detalle ampliado del trazado 3D",
                 xlabel="z optico (mm)", ylabel="y optico (mm)",
                 zlabel="x optico vertical (mm)")
    puntos_locales = np.concatenate(puntos_detalle)
    minimo_local, maximo_local = puntos_locales.min(axis=0), puntos_locales.max(axis=0)
    detalle3.set_xlim(minimo_local[2], maximo_local[2])
    detalle3.set_ylim(minimo_local[1], maximo_local[1])
    detalle3.set_zlim(minimo_local[0], maximo_local[0])
    detalle3.set_box_aspect((maximo_local - minimo_local)[[2, 1, 0]])
    puntos = np.concatenate(todos_puntos)
    minimo, maximo = puntos.min(axis=0), puntos.max(axis=0)
    ax3.set_xlim(minimo[2], maximo[2])
    ax3.set_ylim(minimo[1], maximo[1])
    ax3.set_zlim(minimo[0], maximo[0])
    ax3.set_box_aspect((maximo - minimo)[[2, 1, 0]])
    ax3.view_init(elev=20, azim=25)
    ax3.set(title="Parabrisas CAD completo y rayos", xlabel="z optico (mm)", ylabel="y optico (mm)",
            zlabel="x optico vertical (mm)")
    for axis in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        axis.set_major_locator(MaxNLocator(4))
    ax3.tick_params(labelsize=8, pad=0)
    ax3.legend(handles=leyenda, loc="upper left", fontsize=8)
    if superficie.get("tipo") == "step_ondulado":
        figuras.suptitle("CAD nominal; el defecto sintetico se aplica al trazado local")
        inset = detalle.inset_axes([0.03, 0.62, 0.36, 0.32])
        onda = superficie["splines"][1]
        inset.plot(eje, (onda.ev(eje, 0) - onda.base.ev(eje, 0)) * 1000)
        inset.set_title("Defecto de interfaz (um)", fontsize=8)
        inset.set_xlabel("x local (mm)", fontsize=7)
        inset.tick_params(labelsize=7)
        inset.grid(True)
    return figuras


def graficar_laminado(p, superficie, resultado):
    """Muestra el trazado real y, para el laminado esferico, detalles ampliados."""
    esferico = superficie["tipo"] == "esferico"
    figura = plt.figure(figsize=(16, 12) if esferico else (15, 7), constrained_layout=True)
    if esferico:
        ax = figura.add_subplot(221)
        ax3 = figura.add_subplot(222, projection="3d")
    else:
        ax = figura.add_subplot(121)
        ax3 = figura.add_subplot(122, projection="3d")
    eje = np.linspace(-p["semiancho_cortes_mm"], p["semiancho_cortes_mm"], 31)
    xx, yy = np.meshgrid(eje, eje, indexing="ij")
    r = rotacion(p, superficie)
    centro = np.array([0, 0, p["parabrisas_z_mm"]])
    n_inter = len(superficie["splines"])
    seleccion = np.unique(np.linspace(0, n_inter - 1, min(n_inter, 12), dtype=int))
    perfiles = []
    for i in seleccion:
        spline = superficie["splines"][i]
        z = spline.ev(xx, yy)
        xyz = np.stack((xx, yy, z), axis=-1) @ r.T + centro
        perfiles.append(xyz[:, len(eje) // 2, :])
        color = COLORES_CAPAS[0]
        ax.plot(xyz[:, len(eje) // 2, 2], xyz[:, len(eje) // 2, 0], color=color, linewidth=0.8)
        ax3.plot_surface(xyz[:, :, 2], xyz[:, :, 1], xyz[:, :, 0],
                         color=color, alpha=0.18, linewidth=0)
    if len(seleccion) == n_inter:
        for i, material in enumerate(superficie["materiales"]):
            contorno = np.concatenate((perfiles[i], perfiles[i + 1][::-1]))
            color = COLORES_CAPAS[0] if material == "vidrio" else COLORES_CAPAS[1]
            ax.fill(contorno[:, 2], contorno[:, 0], color=color, alpha=0.3)
    vertices = resultado["vertices"]
    X, Y, mask = pupil_grid(p["N"])
    rayos2d = np.flatnonzero((np.abs(Y[mask]) < 1.1 / p["N"]) &
                              (np.abs(X[mask]) < 0.9))[::max(1, p["N"] // 12)]
    for i in np.r_[rayos2d, len(vertices) - 1]:
        v = vertices[i]
        ax.plot(v[:, 2], v[:, 0], color=COLOR_RAYOS, alpha=0.6, linewidth=0.7)
    for i in np.linspace(0, len(vertices) - 2, min(30, len(vertices) - 1), dtype=int):
        v = vertices[i]
        ax3.plot(v[:, 2], v[:, 1], v[:, 0], color=COLOR_RAYOS, alpha=0.5, linewidth=0.6)
    lens_x, lens_y = resultado["centro_lente"]
    sensor = resultado["centro_sensor"]
    for z, x, y, d, nombre, color in [
        (0.0, lens_x, lens_y, p["diametro_pupila_mm"] / 2, "Lente y parada", COLOR_LENTE),
        (sensor[2], sensor[0], sensor[1], p["diametro_sensor_visual_mm"] / 2,
         "Sensor esquematico", COLOR_SENSOR),
    ]:
        ax.plot([z, z], [x - d, x + d], color=color, linewidth=2, label=nombre)
        theta = np.linspace(0, 2 * np.pi, 80)
        ax3.plot(np.full_like(theta, z), y + d * np.sin(theta),
                 x + d * np.cos(theta), color=color, linewidth=2, label=nombre)
    ax.set(title=f"Seccion local: {len(seleccion)} de {n_inter} interfaces",
           xlabel="z optico (mm)", ylabel="x optico vertical (mm)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    materiales = [Patch(facecolor=COLORES_CAPAS[0], alpha=0.3, label="Vidrio"),
                  Patch(facecolor=COLORES_CAPAS[1], alpha=0.3, label="PVB")]
    if len(seleccion) == n_inter:
        handles, _ = ax.get_legend_handles_labels()
        ax.legend(handles=materiales + handles, fontsize=8)
    else:
        ax.legend(fontsize=8)
    ax3.set(title="Trazado 3D local", xlabel="z optico (mm)", ylabel="y optico (mm)",
            zlabel="x optico vertical (mm)")
    ax3.set_box_aspect((np.diff(ax3.get_xlim())[0], np.diff(ax3.get_ylim())[0],
                        np.diff(ax3.get_zlim())[0]))
    ax3.legend(fontsize=8)
    if esferico:
        factor_visual = 30.0
        detalle = figura.add_subplot(223)
        detalle3 = figura.add_subplot(224, projection="3d")
        x_detalle = np.linspace(-p["semiancho_cortes_mm"], p["semiancho_cortes_mm"], 121)
        perfiles_detalle = []
        for i, spline in enumerate(superficie["splines"]):
            z_centro = float(spline.ev(0, 0))
            perfil = z_centro + factor_visual * (spline.ev(x_detalle, 0) - z_centro)
            perfiles_detalle.append(perfil)
            z_visual = z_centro + factor_visual * (spline.ev(xx, yy) - z_centro)
            color = COLORES_CAPAS[min(i, len(COLORES_CAPAS) - 1)]
            detalle.plot(x_detalle, perfil, color=color, linewidth=1)
            detalle3.plot_surface(xx, yy, z_visual, color=color, alpha=0.28, linewidth=0)
        if len(superficie["materiales"]) == 3:
            colores_capas = COLORES_CAPAS
            leyenda_capas = list(zip(colores_capas, ("Vidrio exterior", "PVB", "Vidrio interior")))
        else:
            colores_capas = [COLORES_CAPAS[0] if material == "vidrio" else COLORES_CAPAS[1]
                             for material in superficie["materiales"]]
            leyenda_capas = [(COLORES_CAPAS[0], "Vidrio"), (COLORES_CAPAS[1], "PVB")]
        for i, color in enumerate(colores_capas):
            detalle.fill_between(x_detalle, perfiles_detalle[i], perfiles_detalle[i + 1],
                                 color=color, alpha=0.35)
        detalle.set(
            title=f"Corte local y = 0: flecha x{factor_visual:g} solo visual\n"
                  "(espesores centrales reales; ejes con escalas distintas)",
            xlabel="x local (mm)", ylabel="z local representado (mm)",
        )
        detalle.grid(True)
        detalle.legend(handles=[Patch(facecolor=color, alpha=0.35, label=nombre)
                                for color, nombre in leyenda_capas],
                       fontsize=8)
        detalle3.set(
            title=f"Capas 3D: flecha x{factor_visual:g} solo visual\n(ejes con escalas distintas)",
            xlabel="x local (mm)", ylabel="y local (mm)", zlabel="z local representado (mm)",
        )
        detalle3.set_box_aspect((1, 1, 0.45))
    return figura


def barrido(p, superficie, clave, valores, etiqueta):
    mx, my = [], []
    for valor in valores:
        caso = dict(p, **{clave: float(valor)})
        res, _ = simular(caso, superficie)
        mx.append(res["mtf50_x"])
        my.append(res["mtf50_y"])
    print(f"\nBarrido {etiqueta}: {np.asarray(valores)}")
    print("  MTF50 x:", np.round(mx, 5), "sensibilidad:", np.round(np.gradient(mx, valores), 5))
    print("  MTF50 y:", np.round(my, 5), "sensibilidad:", np.round(np.gradient(my, valores), 5))
    fig, ax = plt.subplots()
    ax.plot(valores, mx, "o-", label="x")
    ax.plot(valores, my, "o-", label="y")
    ax.set(xlabel=etiqueta, ylabel="MTF50 normalizada", title="Barrido y sensibilidad")
    ax.grid(True)
    ax.legend()
    return fig


def graficar_resultados(resultado, optics, nombre, sin_vidrio):
    figura = plot_system(resultado, optics, nombre)
    frente = figura.axes[0].images[0]
    frente.set_cmap(MAPA_FRENTE)
    max_frente = np.max(np.abs(resultado["wavefront"][resultado["pupil_mask"]]))
    if sin_vidrio or max_frente <= TOLERANCIA_FRENTE_ONDAS:
        frente.set_clim(-1, 1)
        if max_frente > 1:
            figura.axes[0].set_title("Error de frente de onda\n(valores fuera de +/-1 saturados)")
    for indice in (1, 3):
        figura.axes[indice].images[0].set_cmap(MAPA_INTENSIDAD)
    for indice in (4, 5):
        figura.axes[indice].images[0].set_cmap("gray")
    mtf = figura.axes[2]
    mtf.set_axisbelow(True)
    mtf.grid(True)
    mtf.lines[2].set_color(AZUL_CIELO)
    mtf.lines[2].set_linewidth(1)
    return figura


def seleccionar_escenario(opcion=None):
    if opcion is None:
        print("\nEscenarios disponibles:")
        for numero, (nombre, disponible) in ESCENARIOS.items():
            estado = "disponible" if disponible else "pendiente de definir"
            print(f"  {numero}. {nombre} [{estado}]")
        while True:
            try:
                opcion = input("Seleccione un escenario (1-7) o q para salir: ").strip().lower()
            except EOFError as error:
                raise SystemExit("No se recibio una seleccion; use --escenario 1 a 7.") from error
            if opcion == "q":
                return None
            if opcion not in ESCENARIOS:
                print("Seleccion invalida; introduzca un numero de 1 a 7 o q.")
            elif not ESCENARIOS[opcion][1]:
                print("Ese escenario aun no esta implementado; elija otro.")
            else:
                break
    elif opcion not in ESCENARIOS:
        raise ValueError(f"Escenario desconocido: {opcion}.")
    elif not ESCENARIOS[opcion][1]:
        raise ValueError(f"El escenario {opcion} aun no esta implementado.")
    return opcion


def graficar_tabla(p, superficie, resultado, optics, nombre, busqueda_angulo=None, referencia=None):
    corte = 2 * optics["NA"] / (p["longitud_onda_um"] * 1e-3)
    filas = [
        ("Escenario", nombre),
        ("Fuente", "Infinito; rayos paralelos al eje"),
        ("Longitud de onda", f"{p['longitud_onda_um']:.4g} um"),
        ("Lente y parada", "Ideal; parada en la lente"),
        ("Distancia focal", f"{p['focal_mm']:.4g} mm"),
        ("Diametro de pupila", f"{p['diametro_pupila_mm']:.4g} mm"),
        ("Apertura numerica aproximada", f"{optics['NA']:.5f}"),
        ("Plano de la lente", "z = 0 mm"),
        ("Plano inicial de rayos", f"z = {p['inicio_rayos_z_mm']:.4g} mm"),
        ("Plano del sensor", f"z = {p['focal_mm'] + p['sensor_desplazamiento_mm']:.4g} mm"),
        ("Sensor", "Ideal y continuo; sin respuesta de pixel"),
        ("Diametro del sensor en la figura", f"{p['diametro_sensor_visual_mm']:.4g} mm (solo visual)"),
        ("Referencia del frente de onda", f"Esfera de radio {p['radio_esfera_mm']:.4g} mm"),
        ("Muestreo de pupila / FFT", f"N = {p['N']}; M = {p['M']}"),
        ("Frecuencias del objetivo", ", ".join(str(f) for f in p["frecuencias_objetivo"]) + " (normalizadas)"),
    ]
    if superficie is None:
        filas.append(("Vidrio", "Ninguno"))
    else:
        tipo = superficie.get("tipo", "step")
        if tipo in ("step", "step_ondulado"):
            espesores = np.diff([s.ev(0, 0) for s in superficie["splines"]])
            filas.extend([
                ("Geometria", f"STEP: {p['step'].name}"),
                ("Capas", "Vidrio exterior / PVB / vidrio interior"),
                ("Espesores centrales sobre Z CAD", " / ".join(f"{e:.4f}" for e in espesores) + " mm"),
                ("Centro de la zona CAD", f"X = {p['centro_x_cad_mm']:.4g}; Y = {p['centro_y_cad_mm']:.4g} mm"),
                ("Cortes y semiancho CAD", f"{p['puntos_por_corte']} x {p['puntos_por_corte']}; {p['semiancho_cortes_mm']:.4g} mm"),
            ])
        else:
            grosores = superficie["grosores_mm"]
            filas.extend([
                ("Geometria", "Esferica concentrica" if tipo == "esferico" else "Capas planas"),
                ("Numero de capas", str(len(grosores))),
                ("Espesor total nominal", f"{np.sum(grosores):.4f} mm"),
                ("Espesor total nominal vidrio / PVB",
                 f"{sum(g for g, mat in zip(grosores, superficie['materiales']) if mat == 'vidrio'):.4f} / "
                 f"{sum(g for g, mat in zip(grosores, superficie['materiales']) if mat == 'pvb'):.4f} mm"),
                ("Espesores individuales nominales",
                 " / ".join(f"{g:.4f}" for g in grosores) + " mm"
                 if len(grosores) == 3 else f"min {np.min(grosores):.5f}; max {np.max(grosores):.5f} mm"),
            ])
            if tipo == "esferico":
                filas.append(("Radio exterior", f"{p['radio_esferico_mm']:.4g} mm"))
        filas.extend([
            ("Indices a la longitud de onda", f"N-BK7: {indice_bk7(p['longitud_onda_um']):.6f}; PVB: {p['indice_pvb']:.6f}"),
            ("Origen de los indices", "Modelo Zemax; no especificados en STEP"),
            ("Incidencia local en cara exterior", f"{p['angulo_incidencia_deg']:.4g} grados"),
            ("Punto exterior del vidrio", f"z = {p['parabrisas_z_mm']:.4g} mm"),
            ("Alineacion lateral", "Lente y referencia del sensor siguen el rayo central"),
        ])
        if tipo in ("step_ondulado", "multicapa"):
            filas.extend([
                ("Defecto de interfaz", "Ondulacion sinusoidal sintetica en x"),
                ("Ondulacion pico a valle / periodo",
                 f"{p['ondulacion_pv_um']:.4g} um / {p['periodo_ondulacion_mm']:.4g} mm"),
            ])
        if tipo == "step_ondulado":
            filas.append(("Interfaz modificada", "Vidrio exterior / PVB; CAD nominal no modificado"))
        if tipo == "multicapa":
            busqueda = superficie["busqueda"]
            estado = "Alcanzado" if busqueda["alcanzado"] else "No alcanzado"
            filas.extend([
                ("Referencia de la busqueda", "Laminado plano de 3 capas sin defectos"),
                ("Objetivo MTF50 / maximo de capas", f"{100 * p['caida_mtf50_objetivo']:.1f}% en cualquier eje / {p['max_capas']}"),
                ("Resultado de la busqueda", f"{estado}; caso de {busqueda['capas']} capas"),
                ("Caida MTF50 x / y", " / ".join(f"{100 * v:.2f}%" for v in busqueda["caidas"])),
            ])
    if busqueda_angulo is not None:
        estado = "Alcanzado" if busqueda_angulo["alcanzado"] else "No alcanzado"
        filas.extend([
            ("Referencia angular", f"STEP ideal a {busqueda_angulo['angulo_referencia']:g} grados"),
            ("Busqueda angular", f"Paso {p['paso_angulo_busqueda_deg']:g}; maximo {p['angulo_maximo_busqueda_deg']:g} grados"),
            ("Objetivo de caida MTF50", f"{100 * p['caida_mtf50_angulo']:.1f}% en cualquier eje"),
            ("Resultado de la busqueda", f"{estado}; caso a {p['angulo_incidencia_deg']:g} grados"),
            ("MTF50 x / y de referencia", f"{referencia['mtf50_x']:.5f} / {referencia['mtf50_y']:.5f} normalizada"),
            ("Caida MTF50 x / y", " / ".join(f"{100 * v:.2f}%" for v in busqueda_angulo["caidas"])),
        ])
    filas.extend([
        ("Frecuencia de corte aproximada", f"{corte:.2f} ciclos/mm"),
        ("Error de frente de onda RMS", f"{resultado['rms_waves']:.5f} ondas (incluye inclinacion)"),
        ("MTF50 x", f"{resultado['mtf50_x']:.5f} normalizada; {resultado['mtf50_x'] * corte:.2f} ciclos/mm"),
        ("MTF50 y", f"{resultado['mtf50_y']:.5f} normalizada; {resultado['mtf50_y'] * corte:.2f} ciclos/mm"),
    ])
    figura, ax = plt.subplots(figsize=(12, max(7, 0.34 * len(filas) + 1.4)),
                              constrained_layout=True)
    ax.axis("off")
    ax.set_title("Parametros y resultados", fontsize=14, fontweight="bold")
    tabla = ax.table(cellText=filas, colLabels=("Parametro", "Valor"), colLoc="left",
                     colWidths=(0.45, 0.55), cellLoc="left",
                     bbox=[0, 0, 1, 0.97])
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(9)
    for (fila, _), celda in tabla.get_celld().items():
        celda.set_edgecolor("#DCE7F0")
        celda.set_linewidth(0.5)
        celda.PAD = 0.035
        if fila == 0:
            celda.set_facecolor(AZUL_FRANCES)
            celda.set_text_props(weight="bold", color="white")
        else:
            celda.set_facecolor("#F0F6FB" if fila % 2 == 0 else "#FFFFFF")
            celda.set_text_props(color=AZUL_CARBON)
    return figura


def imprimir_info_cad(p, superficie):
    print(f"Archivo STEP: {p['step'].name}; unidades declaradas: {superficie['unidades_step']}; "
          "geometria convertida a mm.")
    print("Nombres de solidos declarados en STEP:", ", ".join(superficie["nombres_step"]))
    print("Orden geometrico supuesto: vidrio exterior / PVB / vidrio interior.")
    for capa in superficie["capas"]:
        print(f"  {capa['material']}: espesor central en Z CAD={capa['espesor_z_mm']:.4f} mm; "
              f"volumen={capa['volumen_mm3']:.1f} mm3; "
              f"limites X,Y,Z (mm)={np.round(capa['limites_cad_mm'], 2).tolist()}.")
    ng = indice_bk7(p["longitud_onda_um"])
    npvb = p["indice_pvb"]
    print(f"Indices a {p['longitud_onda_um']} um: N-BK7={ng:.6f}; PVB={npvb:.6f}. "
          "Materiales del modelo Zemax; no extraidos del STEP.")
    print(f"Validacion CAD en 25 puntos a mitad de celda: RMS {superficie['error_rms_mm'] * 1000:.3f} um, "
          f"max {superficie['error_max_mm'] * 1000:.3f} um.")
    print(f"Separacion maxima entre interfaces compartidas: {superficie['separacion_mm'] * 1000:.3f} um.")
    espesores = np.diff([s.ev(0, 0) for s in superficie["splines"]])
    print(f"Espesores centrales sobre el eje CAD (vidrio, PVB, vidrio): {np.round(espesores, 4)} mm.")
    print(f"Centro CAD=({p['centro_x_cad_mm']}, {p['centro_y_cad_mm']}) mm; "
          f"f={p['focal_mm']} mm; pupila={p['diametro_pupila_mm']} mm; "
          f"lambda={p['longitud_onda_um']} um; N={p['N']}; M={p['M']}.")
    print(f"Incidencia exterior={p['angulo_incidencia_deg']} grados; "
          f"punto exterior a {-p['parabrisas_z_mm']} mm de la lente; "
          f"sensor fijo a {p['focal_mm'] + p['sensor_desplazamiento_mm']} mm.")
    print("La validacion de posicion no garantiza exactitud de las normales ni de la MTF.")


def main(escenario=None):
    escenario = seleccionar_escenario(escenario)
    if escenario is None:
        return
    p = PARAMETROS.copy()
    nombre = ESCENARIOS[escenario][0]
    superficie = None
    referencia = busqueda_angulo = None
    if escenario == "2":
        superficie = crear_laminado(p)
    elif escenario == "3":
        superficie = crear_laminado(p, tipo="esferico")
    elif escenario in ("4", "5", "7"):
        print("Leyendo secciones del STEP; esto puede tardar...", flush=True)
        superficie = cargar_cortes(p)
        if escenario == "7":
            p, referencia, busqueda_angulo = buscar_incidencia(p, superficie)
            estado = "alcanzado" if busqueda_angulo["alcanzado"] else "NO alcanzado"
            print(f"Objetivo {estado}: incidencia {p['angulo_incidencia_deg']:g} grados; caida MTF50 "
                  f"x={100 * busqueda_angulo['caidas'][0]:.2f}%, "
                  f"y={100 * busqueda_angulo['caidas'][1]:.2f}%.")
            print("Se gira el STEP respecto a rayos y camara; no se verifican colisiones "
                  "de la camara con el CAD fuera de la zona trazada.")
        imprimir_info_cad(p, superficie)
        if escenario == "5":
            superficie = ondular_step(p, superficie)
            print("Defecto sintetico: ondulacion en la interfaz vidrio exterior / PVB; "
                  f"{p['ondulacion_pv_um']} um pico a valle y {p['periodo_ondulacion_mm']} mm de periodo.")
    elif escenario == "6":
        superficie = buscar_multicapa(p)
        busqueda = superficie["busqueda"]
        estado = "alcanzado" if busqueda["alcanzado"] else "NO alcanzado"
        print(f"Objetivo {estado}: {busqueda['capas']} capas; caida MTF50 "
              f"x={100 * busqueda['caidas'][0]:.2f}%, y={100 * busqueda['caidas'][1]:.2f}%.")
    resultado, optics = simular(p, superficie)
    corte = 2 * optics["NA"] / (p["longitud_onda_um"] * 1e-3)
    print(f"NA={optics['NA']:.5f}; frecuencia de corte aproximada={corte:.2f} ciclos/mm.")
    print(f"{nombre}: RMS={resultado['rms_waves']:.5f} ondas; "
          f"MTF50 x={resultado['mtf50_x']:.5f}, y={resultado['mtf50_y']:.5f} "
          f"(x={resultado['mtf50_x'] * corte:.2f}, y={resultado['mtf50_y'] * corte:.2f} ciclos/mm).")
    with plt.rc_context(ESTILO_GRAFICAS):
        figura = graficar_resultados(resultado, optics, nombre, superficie is None)
        if referencia is not None:
            ax = figura.axes[2]
            ax.plot(referencia["frequencies_normalized"], referencia["mtf_x"], "--",
                    color=ax.lines[0].get_color(),
                    label=f"x referencia {busqueda_angulo['angulo_referencia']:g} grados")
            ax.plot(referencia["frequencies_normalized"], referencia["mtf_y"], "--",
                    color=ax.lines[1].get_color(),
                    label=f"y referencia {busqueda_angulo['angulo_referencia']:g} grados")
            ax.legend()
        if escenario in ("4", "5", "7"):
            graficar_cad(p, superficie)
            graficar_geometria(p, superficie, resultado)
        elif superficie is not None:
            graficar_laminado(p, superficie, resultado)
        graficar_tabla(p, superficie, resultado, optics, nombre, busqueda_angulo, referencia)
        if p["mostrar_barridos"] and escenario == "4":
            barrido(p, superficie, "longitud_onda_um", np.linspace(0.45, 0.65, 5), "Longitud de onda (um)")
            barrido(p, superficie, "angulo_incidencia_deg", np.linspace(10, 20, 5), "Incidencia local (grados)")
        elif p["mostrar_barridos"]:
            print("Los barridos actuales solo estan definidos para el escenario STEP ideal.")
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seleccione un escenario de MTF.")
    parser.add_argument("--escenario", choices=tuple(ESCENARIOS),
                        help="Numero del escenario; si se omite se muestra el menu.")
    args = parser.parse_args()
    try:
        main(args.escenario)
    except ValueError as error:
        parser.exit(2, f"Error: {error}\n")

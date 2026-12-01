"""Modelo optico y graficas MTF con superficies ajustadas a la nube STEP.

Los perfiles del parabrisas ya se extrajeron del STEP y se ajustaron a
polinomios de cuarto grado. Este archivo no abre ni necesita el STEP.
Requiere NumPy y Matplotlib.
"""

import copy
import matplotlib.pyplot as plt
import numpy as np


OPTICS = {
    "wavelength_um": 0.55,
    "NA": 0.1,
    "pupil_diameter_mm": 20.0,
    "N": 128,
    "M": 1024,
    "ref_radius_mm": 10.0,
    "target_freq_norm": [0.1, 0.2, 0.35, 0.5],
}

GLASS = {
    "t_glass1_mm": 2.1039,
    "t_pvb_mm": 0.9964,
    "t_glass2_mm": 1.6177,
    "A_glass": 1.513,
    "B_glass": 0.0038,
    "A_pvb": 1.4735,
    "B_pvb": 0.004,
    "R1_mm": np.inf,
    "R2_mm": np.inf,
    "R3_mm": np.inf,
    "R4_mm": np.inf,
    "tilt_deg": 15.0,
    "z_glass_mm": -30.0,
    "z_image_mm": 2.3,
}

ANALYTIC_SWEEP_OPTICS = {
    **OPTICS,
}
ANALYTIC_SWEEP_GLASS = {
    **GLASS,
    "t_glass1_mm": 3.0,
    "t_pvb_mm": 0.76,
    "t_glass2_mm": 3.0,
    "z_image_mm": 2.3,
}

WINDSHIELD_POINT_CLOUD_SCALE_MM = (693.3354, 419.5445)
WINDSHIELD_POLYNOMIAL_TERMS = tuple(
    (x_power, total_degree - x_power)
    for total_degree in range(5)
    for x_power in range(total_degree + 1)
)
WINDSHIELD_SURFACE_COEFFICIENTS = {
    "exterior": (
        -38.056001507, -3.148738095, -0.246128687, 16.473797760,
        -0.001561973, 48.829960260, 3.976440610, 0.004328296,
        -0.343341084, -0.065060111, 1.195063238, 0.003595846,
        1.630610157, -0.009945121, 9.002435641,
    ),
    "vidrio_pvb": (
        -35.952083323, -3.150587266, -0.235370964, 16.374912110,
        -0.029654092, 48.947388990, 3.970057703, -0.012134413,
        -0.350656978, -0.078612606, 1.270703556, 0.030646976,
        1.615176383, 0.023006064, 8.885130527,
    ),
    "pvb_vidrio": (
        -34.955728375, -2.916644425, -0.246898318, 16.423413950,
        0.002159234, 48.981239770, 3.969704176, 0.006368634,
        -0.369080888, -0.064278520, 1.247517498, 0.000927608,
        1.598946132, -0.015137456, 8.887689626,
    ),
    "interior": (
        -33.337985606, -2.927777126, -0.243242101, 16.373260790,
        -0.037280500, 48.950918140, 3.974426567, 0.014289072,
        -0.363487180, -0.078563823, 1.275752981, 0.020083325,
        1.660761956, 0.023679973, 8.915849031,
    ),
}
WINDSHIELD_SURFACE_ORDER = (
    "exterior",
    "vidrio_pvb",
    "pvb_vidrio",
    "interior",
)
WINDSHIELD_POINT_CLOUD_BOUNDARIES = {
    "y_mm": (-413.992, -205.608, 2.776, 211.160, 419.545),
    "x_min_mm": (-507.54, -691.28, -658.47, -619.09, -579.72),
    "x_max_mm": (516.16, 693.34, 660.52, 621.15, 581.78),
}


def refractive_index(wavelength_um, A, B):
    """Indice de refraccion de Cauchy; la longitud de onda se expresa en um."""
    if wavelength_um <= 0:
        raise ValueError("La longitud de onda debe ser positiva.")
    return A + B / wavelength_um**2


def pupil_grid(N):
    """Construye la rejilla normalizada y la mascara circular de la pupila."""
    x = (np.arange(N) - (N - 1) / 2) / (N / 2)
    X, Y = np.meshgrid(x, x)
    mask = X**2 + Y**2 <= 1
    return X, Y, mask


def windshield_surface_z(x_mm, y_mm, surface):
    """Evalua una superficie CAD ajustada en coordenadas alineadas del parabrisas."""
    x_scale, y_scale = WINDSHIELD_POINT_CLOUD_SCALE_MM
    x_normalized = np.asarray(x_mm, dtype=float) / x_scale
    y_normalized = np.asarray(y_mm, dtype=float) / y_scale
    z_mm = np.zeros(np.broadcast_shapes(x_normalized.shape, y_normalized.shape))
    for coefficient, (x_power, y_power) in zip(
        WINDSHIELD_SURFACE_COEFFICIENTS[surface],
        WINDSHIELD_POLYNOMIAL_TERMS,
    ):
        z_mm += coefficient * x_normalized**x_power * y_normalized**y_power
    return z_mm


def windshield_surface_gradient(x_mm, y_mm, surface):
    """Calcula las derivadas dz/dx y dz/dy de una superficie ajustada."""
    x_scale, y_scale = WINDSHIELD_POINT_CLOUD_SCALE_MM
    x_normalized = np.asarray(x_mm, dtype=float) / x_scale
    y_normalized = np.asarray(y_mm, dtype=float) / y_scale
    dz_dx = np.zeros(np.broadcast_shapes(x_normalized.shape, y_normalized.shape))
    dz_dy = np.zeros_like(dz_dx)
    for coefficient, (x_power, y_power) in zip(
        WINDSHIELD_SURFACE_COEFFICIENTS[surface],
        WINDSHIELD_POLYNOMIAL_TERMS,
    ):
        if x_power:
            dz_dx += (
                coefficient
                * x_power
                * x_normalized ** (x_power - 1)
                * y_normalized**y_power
                / x_scale
            )
        if y_power:
            dz_dy += (
                coefficient
                * y_power
                * x_normalized**x_power
                * y_normalized ** (y_power - 1)
                / y_scale
            )
    return dz_dx, dz_dy


def windshield_point_cloud(samples=45):
    """Genera una nube XYZ de las cuatro interfaces a partir de las funciones."""
    if int(samples) != samples or samples < 2:
        raise ValueError("La nube de puntos requiere al menos dos muestras por eje.")
    boundaries = WINDSHIELD_POINT_CLOUD_BOUNDARIES
    y_values = np.linspace(boundaries["y_mm"][0], boundaries["y_mm"][-1], samples)
    x_min = np.interp(y_values, boundaries["y_mm"], boundaries["x_min_mm"])
    x_max = np.interp(y_values, boundaries["y_mm"], boundaries["x_max_mm"])
    x_fraction = np.linspace(0.0, 1.0, samples)
    X = x_min[:, None] + (x_max - x_min)[:, None] * x_fraction[None, :]
    Y = np.broadcast_to(y_values[:, None], X.shape)
    return {
        surface: np.column_stack(
            (X.ravel(), Y.ravel(), windshield_surface_z(X, Y, surface).ravel())
        )
        for surface in WINDSHIELD_SURFACE_ORDER
    }


def plot_windshield_point_cloud(samples=45):
    """Muestra la nube XYZ reconstruida de las cuatro interfaces del laminado."""
    point_cloud = windshield_point_cloud(samples)
    figure = plt.figure(figsize=(10, 7))
    axis = figure.add_subplot(111, projection="3d")
    for surface, points in point_cloud.items():
        axis.scatter(points[:, 0], points[:, 1], points[:, 2], s=2, label=surface)
    axis.set_title("Nube de puntos ajustada al parabrisas")
    axis.set_xlabel("x local (mm)")
    axis.set_ylabel("y local (mm)")
    axis.set_zlabel("z local (mm)")
    axis.legend()
    figure.tight_layout()
    return figure


def converging_rays(X, Y, mask, NA, reference_radius_mm):
    """Genera rayos convergentes hacia el foco ideal situado en el origen."""
    direction = np.stack(
        [-NA * X[mask], -NA * Y[mask], np.zeros(mask.sum())],
        axis=1,
    )
    direction[:, 2] = np.sqrt(1 - direction[:, 0]**2 - direction[:, 1]**2)
    origins = -reference_radius_mm * direction
    return origins, direction


def intersect_surface(points, directions, z, radius):
    """Intersecta rayos con una superficie plana o esferica."""
    if np.isinf(radius):
        distance = (z - points[:, 2]) / directions[:, 2]
        normals = np.zeros_like(points)
        normals[:, 2] = 1.0
        return distance, normals

    center = np.array([0.0, 0.0, z + radius])
    offset = points - center
    projection = np.sum(directions * offset, axis=1)
    discriminant = projection**2 - (
        np.sum(offset * offset, axis=1) - radius**2
    )
    if np.any(discriminant < 0):
        raise ValueError(
            "Algunos rayos no intersectan una superficie. "
            "Revisa los radios y la alineacion."
        )
    distance = -projection - np.sign(radius) * np.sqrt(discriminant)
    hit_points = points + distance[:, None] * directions
    normals = (hit_points - center) / abs(radius)
    return distance, normals


def intersect_windshield_surface(points, directions, surface):
    """Encuentra la interseccion rayo-superficie mediante Newton."""
    distance = (
        windshield_surface_z(points[:, 0], points[:, 1], surface) - points[:, 2]
    ) / directions[:, 2]
    converged = False
    for _ in range(20):
        hit = points + distance[:, None] * directions
        sag = windshield_surface_z(hit[:, 0], hit[:, 1], surface)
        dz_dx, dz_dy = windshield_surface_gradient(hit[:, 0], hit[:, 1], surface)
        derivative = directions[:, 2] - dz_dx * directions[:, 0] - dz_dy * directions[:, 1]
        if np.any(np.abs(derivative) < 1e-10):
            raise ValueError(f"El rayo es tangente a la superficie {surface}.")
        correction = (hit[:, 2] - sag) / derivative
        distance -= correction
        if np.max(np.abs(correction)) < 1e-8:
            converged = True
            break
    if not converged or not np.all(np.isfinite(distance)):
        raise ValueError(f"No convergio la interseccion con la superficie {surface}.")

    normals = np.column_stack(
        (
            -dz_dx,
            -dz_dy,
            np.ones_like(dz_dx),
        )
    )
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return distance, normals


def refract(directions, normals, n_from, n_to):
    """Aplica la ley vectorial de Snell y detecta reflexion interna total."""
    normals = np.where(
        np.sum(directions * normals, axis=1, keepdims=True) > 0,
        -normals,
        normals,
    )
    cos_incident = -np.sum(directions * normals, axis=1)
    ratio = n_from / n_to
    discriminant = 1 - ratio**2 * (1 - cos_incident**2)
    if np.any(discriminant < 0):
        raise ValueError("Se produjo reflexion interna total en el laminado.")
    return (
        ratio * directions
        + (ratio * cos_incident - np.sqrt(discriminant))[:, None] * normals
    )


def trace_glass(origins, directions, optics, glass, surface_coefficients=None):
    """Traza rayos por las cuatro interfaces y acumula longitud de camino optico."""
    wavelength = optics["wavelength_um"]
    n_glass = refractive_index(wavelength, glass["A_glass"], glass["B_glass"])
    n_pvb = refractive_index(wavelength, glass["A_pvb"], glass["B_pvb"])
    indices = [1.0, n_glass, n_pvb, n_glass, 1.0]
    thicknesses = [
        glass["t_glass1_mm"],
        glass["t_pvb_mm"],
        glass["t_glass2_mm"],
    ]
    surfaces_z = -sum(thicknesses) / 2 + np.concatenate(
        [[0.0], np.cumsum(thicknesses)]
    )
    radii = [
        glass["R1_mm"],
        glass["R2_mm"],
        glass["R3_mm"],
        glass["R4_mm"],
    ]

    angle = np.radians(glass["tilt_deg"])
    rotation = np.array(
        [
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ]
    )
    glass_origin = np.array([0.0, 0.0, glass["z_glass_mm"]])

    points = (origins - glass_origin) @ rotation
    directions = directions @ rotation
    optical_path = np.zeros(len(points))
    if surface_coefficients is not None:
        if set(surface_coefficients) != set(WINDSHIELD_SURFACE_ORDER):
            raise ValueError("El modelo del parabrisas requiere sus cuatro superficies.")
        surface_names = WINDSHIELD_SURFACE_ORDER
    else:
        surface_names = ()

    for surface_index in range(4):
        if surface_coefficients is None:
            distance, normal = intersect_surface(
                points, directions, surfaces_z[surface_index], radii[surface_index]
            )
        else:
            surface_name = surface_names[surface_index]
            distance, normal = intersect_windshield_surface(
                points, directions, surface_name
            )
        if np.any(distance < 0):
            raise ValueError(
                "La secuencia de superficies no coincide con la direccion de los rayos."
            )
        optical_path += indices[surface_index] * distance
        points = points + distance[:, None] * directions
        directions = refract(
            directions,
            normal,
            indices[surface_index],
            indices[surface_index + 1],
        )

    return points @ rotation.T + glass_origin, directions @ rotation.T, optical_path


def wavefront_error(X, Y, mask, optics, glass, surface_coefficients=None):
    """Calcula el frente de onda en ondas respecto al rayo principal."""
    reference_radius = optics["pupil_diameter_mm"] / (2 * optics["NA"])
    origins, directions = converging_rays(X, Y, mask, optics["NA"], reference_radius)
    origins = np.vstack([origins, [0.0, 0.0, -reference_radius]])
    directions = np.vstack([directions, [0.0, 0.0, 1.0]])

    points, directions_out, optical_path = trace_glass(
        origins, directions, optics, glass, surface_coefficients
    )

    chief_distance = (
        glass["z_image_mm"] - points[-1, 2]
    ) / directions_out[-1, 2]
    reference_center = points[-1] + chief_distance * directions_out[-1]

    offset = points - reference_center
    projection = np.sum(directions_out * offset, axis=1)
    discriminant = projection**2 - (
        np.sum(offset * offset, axis=1) - optics["ref_radius_mm"]**2
    )
    if np.any(discriminant < 0):
        raise ValueError(
            "No se pudo construir la esfera de referencia del frente de onda."
        )
    optical_path += -projection - np.sqrt(discriminant)

    wavefront = (optical_path[:-1] - optical_path[-1]) / (
        optics["wavelength_um"] * 1e-3
    )
    wavefront_map = np.zeros(mask.shape)
    wavefront_map[mask] = wavefront
    return wavefront_map


def optical_transfer(wavefront, mask, fft_size):
    """Calcula PSF y OTF mediante transformadas de Fourier."""
    sample_count = mask.shape[0]
    pupil_function = np.zeros((fft_size, fft_size), dtype=complex)
    pupil_function[:sample_count, :sample_count] = (
        mask * np.exp(2j * np.pi * wavefront)
    )
    psf = np.abs(np.fft.fft2(pupil_function)) ** 2
    psf_sum = psf.sum()
    if psf_sum <= 0:
        raise ValueError("La PSF no contiene energia.")
    psf /= psf_sum
    otf = np.fft.fft2(psf)
    return psf, otf


def mtf50(frequencies, mtf):
    """Interpola la frecuencia normalizada donde la MTF cruza 0.5."""
    below_half = np.flatnonzero(mtf < 0.5)
    if len(below_half) == 0:
        return np.nan
    index = below_half[0]
    if index == 0:
        return frequencies[0]
    return np.interp(
        0.5,
        [mtf[index], mtf[index - 1]],
        [frequencies[index], frequencies[index - 1]],
    )


def make_target(fft_size, sample_count, normalized_frequencies):
    """Genera un objetivo sintetico de grupos de pares de lineas."""
    if not normalized_frequencies:
        raise ValueError("Se necesita al menos una frecuencia objetivo.")
    target = np.zeros((fft_size, fft_size))
    columns = np.arange(fft_size)
    for group, frequency in zip(
        np.array_split(columns, len(normalized_frequencies)),
        normalized_frequencies,
    ):
        if not 0 < frequency <= 1:
            raise ValueError("Las frecuencias normalizadas deben estar entre 0 y 1.")
        period = fft_size / (frequency * sample_count)
        target[:, group] = (np.floor(2 * group / period) % 2 == 0)
    return target


def form_image(target, otf):
    """Forma la imagen del objetivo convolucionandolo con la PSF."""
    return np.fft.ifft2(np.fft.fft2(target) * otf).real


def validate_parameters(optics, glass):
    """Comprueba los parametros que afectan al calculo numerico."""
    wavelength = optics["wavelength_um"]
    numerical_aperture = optics["NA"]
    pupil_diameter = optics["pupil_diameter_mm"]
    reference_radius = optics["ref_radius_mm"]
    if wavelength <= 0 or pupil_diameter <= 0 or reference_radius <= 0:
        raise ValueError("Longitud de onda, pupila y radio de referencia deben ser positivos.")
    if not 0 < numerical_aperture < 1:
        raise ValueError("La apertura numerica debe estar entre 0 y 1.")

    sample_count = optics["N"]
    fft_size = optics["M"]
    for name, value, maximum in (("N", sample_count, 512), ("M", fft_size, 2048)):
        if int(value) != value or value < 16 or value > maximum:
            raise ValueError(f"{name} debe ser un entero entre 16 y {maximum}.")
        if int(value) & (int(value) - 1):
            raise ValueError(f"{name} debe ser una potencia de 2.")
    if fft_size < sample_count:
        raise ValueError("M debe ser mayor o igual que N.")

    for name in ("t_glass1_mm", "t_pvb_mm", "t_glass2_mm"):
        if glass[name] <= 0:
            raise ValueError(f"{name} debe ser positivo.")
    for name in ("R1_mm", "R2_mm", "R3_mm", "R4_mm"):
        if glass[name] == 0:
            raise ValueError(f"{name} no puede ser cero.")


def run_system(optics, glass=None, surface_coefficients=None):
    """Calcula frente de onda, PSF, OTF, MTF y la imagen del objetivo."""
    if glass is not None:
        validate_parameters(optics, glass)
    else:
        validate_parameters(
            optics,
            {
                "t_glass1_mm": 1.0,
                "t_pvb_mm": 1.0,
                "t_glass2_mm": 1.0,
                "R1_mm": 1.0,
                "R2_mm": 1.0,
                "R3_mm": 1.0,
                "R4_mm": 1.0,
            },
        )

    sample_count = optics["N"]
    fft_size = optics["M"]
    X, Y, mask = pupil_grid(sample_count)
    if glass is None:
        wavefront = np.zeros((sample_count, sample_count))
    else:
        wavefront = wavefront_error(
            X, Y, mask, optics, glass, surface_coefficients
        )

    psf, otf = optical_transfer(wavefront, mask, fft_size)
    frequencies = np.arange(sample_count + 1) / sample_count
    mtf_x = np.abs(otf[0, : sample_count + 1])
    mtf_y = np.abs(otf[: sample_count + 1, 0])
    target = make_target(fft_size, sample_count, optics["target_freq_norm"])
    image = form_image(target, otf)

    return {
        "wavefront": wavefront,
        "pupil_mask": mask,
        "psf": psf,
        "otf": otf,
        "mtf2d": np.fft.fftshift(np.abs(otf)),
        "frequencies_normalized": frequencies,
        "frequencies_cycles_mm": frequencies
        * (2 * optics["NA"] / (optics["wavelength_um"] * 1e-3)),
        "mtf_x": mtf_x,
        "mtf_y": mtf_y,
        "mtf50_x": mtf50(frequencies, mtf_x),
        "mtf50_y": mtf50(frequencies, mtf_y),
        "rms_waves": float(np.std(wavefront[mask])),
        "target": target,
        "image": image,
    }


def plot_system(result, optics, title):
    """Grafica WFE, PSF, MTF, MTF 2D, objetivo e imagen."""
    sample_count, fft_size = optics["N"], optics["M"]
    dx_um = (
        optics["wavelength_um"]
        * sample_count
        / (2 * optics["NA"] * fft_size)
    )
    crop = min(32, fft_size // 2)
    image_half_width_um = fft_size * dx_um / 2
    figure, axes = plt.subplots(
        2, 3, figsize=(15, 9), constrained_layout=True
    )

    wavefront_image = axes[0, 0].imshow(
        np.where(result["pupil_mask"], result["wavefront"], np.nan),
        extent=[-1, 1, -1, 1],
    )
    figure.colorbar(
        wavefront_image, ax=axes[0, 0], label="Error de frente de onda (λ)"
    )
    axes[0, 0].set_title("Error de frente de onda")
    axes[0, 0].set_xlabel("x pupila normalizada")
    axes[0, 0].set_ylabel("y pupila normalizada")

    psf = np.fft.fftshift(result["psf"])[
        fft_size // 2 - crop : fft_size // 2 + crop,
        fft_size // 2 - crop : fft_size // 2 + crop,
    ]
    axes[0, 1].imshow(
        psf,
        extent=[-crop * dx_um, crop * dx_um, -crop * dx_um, crop * dx_um],
    )
    axes[0, 1].set_title("PSF")
    axes[0, 1].set_xlabel("x (µm)")
    axes[0, 1].set_ylabel("y (µm)")

    frequencies = result["frequencies_normalized"]
    axes[0, 2].plot(frequencies, result["mtf_x"], label="Eje x")
    axes[0, 2].plot(frequencies, result["mtf_y"], label="Eje y")
    axes[0, 2].axhline(0.5, linestyle=":")
    axes[0, 2].set_title("MTF")
    axes[0, 2].set_xlabel("Frecuencia espacial normalizada")
    axes[0, 2].set_ylabel("MTF")
    axes[0, 2].legend()

    mtf_radius = min(sample_count, fft_size // 2)
    center = fft_size // 2
    mtf2d = np.fft.fftshift(np.abs(result["otf"]))[
        center - mtf_radius : center + mtf_radius,
        center - mtf_radius : center + mtf_radius,
    ]
    mtf_image = axes[1, 0].imshow(
        mtf2d,
        extent=[
            -mtf_radius / sample_count,
            mtf_radius / sample_count,
            -mtf_radius / sample_count,
            mtf_radius / sample_count,
        ],
    )
    figure.colorbar(mtf_image, ax=axes[1, 0], label="MTF")
    axes[1, 0].set_title("MTF 2D")
    axes[1, 0].set_xlabel("fx normalizada")
    axes[1, 0].set_ylabel("fy normalizada")

    axes[1, 1].imshow(
        result["target"],
        cmap="gray",
        extent=[
            -image_half_width_um,
            image_half_width_um,
            -image_half_width_um,
            image_half_width_um,
        ],
    )
    axes[1, 1].set_title("Objetivo de pares de líneas")
    axes[1, 1].set_xlabel("x (µm)")
    axes[1, 1].set_ylabel("y (µm)")

    axes[1, 2].imshow(
        result["image"],
        cmap="gray",
        extent=[
            -image_half_width_um,
            image_half_width_um,
            -image_half_width_um,
            image_half_width_um,
        ],
    )
    axes[1, 2].set_title("Imagen formada")
    axes[1, 2].set_xlabel("x (µm)")
    axes[1, 2].set_ylabel("y (µm)")
    figure.suptitle(title)
    return figure


def print_table(optics, glass, result):
    """Imprime los parametros y las metricas calculadas."""
    cutoff = 2 * optics["NA"] / (optics["wavelength_um"] * 1e-3)
    print("Entradas")
    print(f"  Longitud de onda (um): {optics['wavelength_um']}")
    print(f"  Apertura numerica: {optics['NA']}")
    print(f"  Diametro de pupila (mm): {optics['pupil_diameter_mm']}")
    print(f"  Frecuencia de corte (ciclos/mm): {cutoff:.1f}")
    if glass is not None:
        for key, value in glass.items():
            if key.startswith("R"):
                continue
            print(f"  {key}: {value}")
    print("Resultados")
    print(f"  Error de frente de onda RMS (ondas): {result['rms_waves']:.4f}")
    print(f"  MTF50 eje x (frecuencia normalizada): {result['mtf50_x']:.4f}")
    print(f"  MTF50 eje y (frecuencia normalizada): {result['mtf50_y']:.4f}")


def sweep(group, key, values):
    """Calcula MTF50 x/y y su sensibilidad para un barrido de parametros."""
    mtf_x, mtf_y = [], []
    for value in values:
        optics = copy.deepcopy(ANALYTIC_SWEEP_OPTICS)
        glass = copy.deepcopy(ANALYTIC_SWEEP_GLASS)
        parameters = {"optics": optics, "glass": glass}[group]
        parameters[key] = value
        result = run_system(optics, glass)
        mtf_x.append(result["mtf50_x"])
        mtf_y.append(result["mtf50_y"])

    mtf_x = np.asarray(mtf_x)
    mtf_y = np.asarray(mtf_y)
    values = np.asarray(values)
    return (
        mtf_x,
        mtf_y,
        np.gradient(mtf_x, values),
        np.gradient(mtf_y, values),
    )


def plot_sweep(values, mtf_x, mtf_y, xlabel):
    """Grafica MTF50 en ambos ejes para un barrido."""
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(values, mtf_x, marker="o", label="Eje x")
    axis.plot(values, mtf_y, marker="o", label="Eje y")
    axis.set_xlabel(xlabel)
    axis.set_ylabel("MTF50 (frecuencia normalizada)")
    axis.set_title(f"Barrido analitico: MTF50 vs. {xlabel}")
    axis.legend()
    axis.grid(True)
    figure.tight_layout()
    return figure


def run_parameter_sweeps():
    """Ejecuta los cuatro barridos del cuaderno y muestra sus graficas."""
    sweeps = [
        (
            "glass",
            "tilt_deg",
            np.linspace(0, 30, 7),
            "Angulo de inclinacion (grados)",
        ),
        (
            "glass",
            "t_pvb_mm",
            np.linspace(0.38, 1.52, 7),
            "Espesor del PVB (mm)",
        ),
        (
            "glass",
            "R1_mm",
            np.array([-500.0, -300.0, -200.0, 200.0, 300.0, 500.0]),
            "Radio de curvatura superficie 1 (mm)",
        ),
        (
            "optics",
            "wavelength_um",
            np.linspace(0.45, 0.65, 5),
            "Longitud de onda (um)",
        ),
    ]

    for group, key, values, label in sweeps:
        mtf_x, mtf_y, sensitivity_x, sensitivity_y = sweep(group, key, values)
        plot_sweep(values, mtf_x, mtf_y, label)
        print(f"\nBarrido: {key}")
        print(f"  Sensibilidad d(MTF50 x)/dparametro: {np.round(sensitivity_x, 5)}")
        print(f"  Sensibilidad d(MTF50 y)/dparametro: {np.round(sensitivity_y, 5)}")


def main():
    """Calcula las MTF ideal y del parabrisas parametrizado."""
    reference = run_system(OPTICS)
    with_glass = run_system(OPTICS, GLASS, WINDSHIELD_SURFACE_COEFFICIENTS)
    cutoff = 2 * OPTICS["NA"] / (OPTICS["wavelength_um"] * 1e-3)

    print("Modelo original de MTF con geometria del parabrisas parametrizada.")
    print("El STEP no se lee al ejecutar: sus perfiles se guardan como polinomios.")
    print(
        "Ajuste de superficies: grado 4 sobre cinco cortes; "
        "RMS aproximado: 0.13 mm."
    )
    print(
        "Espesores centrales extraidos del CAD (mm): "
        f"vidrio exterior={GLASS['t_glass1_mm']:.4f}, "
        f"PVB={GLASS['t_pvb_mm']:.4f}, "
        f"vidrio interior={GLASS['t_glass2_mm']:.4f}"
    )
    print(f"Longitud de onda: {OPTICS['wavelength_um']:.3f} um")
    print(f"Frecuencia de corte: {cutoff:.2f} ciclos/mm\n")
    print("Sistema sin vidrio:")
    print_table(OPTICS, None, reference)
    plot_system(reference, OPTICS, "Sistema sin vidrio")
    print("\nSistema con parabrisas ajustado:")
    print_table(OPTICS, GLASS, with_glass)
    plot_system(with_glass, OPTICS, "Sistema con parabrisas parametrizado")
    plot_windshield_point_cloud()
    print(
        "\nLos barridos conservan el modelo analitico original; "
        "no modifican las superficies polinomicas del parabrisas."
    )
    run_parameter_sweeps()
    plt.show()


if __name__ == "__main__":
    main()

"""Modelo optico y graficas de MTF usando la geometria de un STEP.

El frente de onda principal se traza sobre las mallas del parabrisas STEP.
La MTF de referencia sin vidrio y los barridos analiticos usan el modelo del
cuaderno. No incluye interfaz web ni servidor.

Requiere NumPy, Matplotlib, Node.js y la dependencia occt-import-js del
proyecto (npm install). Ejecuta este archivo para calcular la MTF y mostrar
las figuras. El trazador CAD reutiliza raytrace.js.
"""

import argparse
import copy
import json
import matplotlib.pyplot as plt
import numpy as np
import subprocess
from pathlib import Path


OPTICS = {
    "wavelength_um": 0.55,
    "NA": 0.1104,
    "pupil_diameter_mm": 4.0,
    "focal_length_mm": 18.0,
    "incidence_angle_deg": 0.0,
    "z_pupil_mm": 0.0,
    "N": 128,
    "M": 1024,
    "ref_radius_mm": 18.0,
    "target_freq_norm": [0.1, 0.2, 0.35, 0.5],
}

GLASS = {
    "t_glass1_mm": 2.07,
    "t_pvb_mm": 1.02,
    "t_glass2_mm": 1.60,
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
    "z_image_mm": 18.0,
}

ANALYTIC_SWEEP_OPTICS = {
    **OPTICS,
    "NA": 0.1,
    "pupil_diameter_mm": 20.0,
    "ref_radius_mm": 10.0,
}
ANALYTIC_SWEEP_GLASS = {
    **GLASS,
    "t_glass1_mm": 3.0,
    "t_pvb_mm": 0.76,
    "t_glass2_mm": 3.0,
    "z_image_mm": 2.3,
}

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_STEP = PROJECT_DIR / "CADsocio formador optica IFI.stp"

NODE_CAD_TRACE = r"""
const fs = require("fs");
const path = require("path");

async function main() {
  const input = JSON.parse(fs.readFileSync(0, "utf8"));
  const importerPath = path.join(process.cwd(), "node_modules", "occt-import-js", "dist", "occt-import-js.js");
  if (!fs.existsSync(importerPath)) {
    throw new Error("No se encontro occt-import-js. Ejecuta npm install en la carpeta del proyecto.");
  }
  require(path.join(process.cwd(), "raytrace.js"));
  const createImporter = require(importerPath);
  const occt = await createImporter();
  const content = new Uint8Array(fs.readFileSync(input.stepPath));
  const imported = occt.ReadStepFile(content, {
    linearUnit: "millimeter",
    linearDeflectionType: "absolute_value",
    linearDeflection: 0.5,
    angularDeflection: 0.3
  });
  if (!imported.success || !imported.meshes.length) {
    throw new Error("OCCT no pudo generar mallas desde el archivo STEP.");
  }

  const stepText = new TextDecoder("latin1").decode(content);
  const solids = Array.from(stepText.matchAll(
    /#(\d+)\s*=\s*MANIFOLD_SOLID_BREP\s*\(\s*'([^']*)'/g
  ), match => ({ id: match[1], name: match[2] }));
  const solidById = new Map(solids.map(solid => [solid.id, solid]));
  const representation = Array.from(stepText.matchAll(
    /#\d+\s*=\s*ADVANCED_BREP_SHAPE_REPRESENTATION\s*\(\s*'[^']*'\s*,\s*\(([^)]*)\)/g
  )).map(match => Array.from(match[1].matchAll(/#(\d+)/g), item => item[1]))
    .find(ids => ids.filter(id => solidById.has(id)).length === solids.length);
  const orderedSolids = representation
    ? representation.filter(id => solidById.has(id)).map(id => solidById.get(id))
    : solids;
  const roles = [
    { key: "outer", label: "Vidrio exterior", pattern: /(?:HUD_)?Aussenscheibe_TL957_Theorie|outer.*(?:glass|windshield)|windshield.*outer|parabrisas.*(?:exterior|externo)/i },
    { key: "pvb", label: "PVB", pattern: /(?:HUD_)?A-PVB-Folie_TL957_Theorie|\bPVB\b|interlayer|butyral/i },
    { key: "inner", label: "Vidrio interior", pattern: /(?:HUD_)?Innenscheibe_TL957_Theorie|inner.*(?:glass|windshield)|windshield.*inner|parabrisas.*(?:interior|interno)/i }
  ];
  const meshOffset = imported.meshes.length - solids.length;
  const layers = roles.map(role => {
    const ordinal = orderedSolids.findIndex(solid => role.pattern.test(solid.name));
    const mesh = ordinal < 0 ? null : imported.meshes[meshOffset + ordinal];
    if (!mesh || !mesh.attributes.position || !mesh.index) {
      throw new Error(`No se encontro la malla de ${role.label}. Usa un STEP con las tres capas nombradas.`);
    }
    return {
      key: role.key,
      label: role.label,
      mesh: {
        attributes: { position: { array: Array.from(mesh.attributes.position.array) } },
        index: { array: Array.from(mesh.index.array) }
      }
    };
  });

  const result = await globalThis.CadOptics.traceCADWavefront(
    layers,
    input.parameters
  );
  process.stdout.write(JSON.stringify({
    wavefront: result.wavefront,
    rayMask: result.rayMask,
    traced: result.traced,
    pupilCount: result.pupilCount,
    lost: result.lost,
    coveragePercent: result.coveragePercent,
    layers: roles.map(role => role.label)
  }));
}

main().catch(error => {
  process.stderr.write((error && error.message) || String(error));
  process.exitCode = 1;
});
"""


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


def trace_glass(origins, directions, optics, glass):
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

    for surface_index in range(4):
        distance, normal = intersect_surface(
            points, directions, surfaces_z[surface_index], radii[surface_index]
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


def wavefront_error(X, Y, mask, optics, glass):
    """Calcula el frente de onda en ondas respecto al rayo principal."""
    reference_radius = optics["pupil_diameter_mm"] / (2 * optics["NA"])
    origins, directions = converging_rays(X, Y, mask, optics["NA"], reference_radius)
    origins = np.vstack([origins, [0.0, 0.0, -reference_radius]])
    directions = np.vstack([directions, [0.0, 0.0, 1.0]])

    points, directions_out, optical_path = trace_glass(
        origins, directions, optics, glass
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


def trace_step_wavefront(step_path, optics, glass):
    """Triangula el STEP con OCCT y calcula el frente de onda en sus tres capas."""
    step_path = Path(step_path).expanduser().resolve()
    if not step_path.is_file():
        raise FileNotFoundError(f"No se encontro el archivo STEP: {step_path}")
    if step_path.suffix.lower() not in {".stp", ".step"}:
        raise ValueError("El archivo CAD debe tener extension .stp o .step.")
    if not (PROJECT_DIR / "raytrace.js").is_file():
        raise FileNotFoundError("No se encontro raytrace.js junto a mtf_optica.py.")

    radius = optics["pupil_diameter_mm"] / 2
    focal_length = optics["focal_length_mm"]
    parameters = {
        "wavelength_um": optics["wavelength_um"],
        "NA": radius / np.hypot(radius, focal_length),
        "pupil_diameter_mm": optics["pupil_diameter_mm"],
        "focal_length_mm": focal_length,
        "incidence_angle_deg": optics["incidence_angle_deg"],
        "N": optics["N"],
        "ref_radius_mm": focal_length,
        "A_glass": glass["A_glass"],
        "B_glass": glass["B_glass"],
        "A_pvb": glass["A_pvb"],
        "B_pvb": glass["B_pvb"],
        "tilt_deg": glass["tilt_deg"],
        "z_glass_mm": glass["z_glass_mm"],
        "z_pupil_mm": optics["z_pupil_mm"],
    }
    request = json.dumps(
        {"stepPath": str(step_path), "parameters": parameters},
        allow_nan=False,
    )
    try:
        completed = subprocess.run(
            ["node", "-e", NODE_CAD_TRACE],
            cwd=PROJECT_DIR,
            input=request,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as error:
        raise RuntimeError(
            "No se encontro Node.js. Instala Node.js y ejecuta npm install "
            "en la carpeta del proyecto."
        ) from error
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "Error desconocido al procesar el STEP."
        raise RuntimeError(f"No se pudo calcular el frente de onda del CAD: {detail}")
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError("El lector CAD devolvio una respuesta no valida.") from error

    sample_count = optics["N"]
    pupil_mask = pupil_grid(sample_count)[2]
    ray_mask = np.asarray(result["rayMask"], dtype=bool).reshape(sample_count, sample_count)
    mask = pupil_mask & ray_mask
    raw_wavefront = result["wavefront"]
    wavefront = np.asarray(
        [0.0 if value is None else value for value in raw_wavefront],
        dtype=float,
    ).reshape(sample_count, sample_count)
    wavefront[~mask] = 0.0
    raw_rms_waves = float(np.std(wavefront[mask]))
    X, Y, _ = pupil_grid(sample_count)
    design = np.column_stack((np.ones(mask.sum()), X[mask], Y[mask]))
    coefficients, _, _, _ = np.linalg.lstsq(design, wavefront[mask], rcond=None)
    wavefront[mask] -= design @ coefficients
    return {
        "wavefront": wavefront,
        "mask": mask,
        "raw_rms_waves": raw_rms_waves,
        "traced": int(result["traced"]),
        "pupil_count": int(result["pupilCount"]),
        "lost": int(result["lost"]),
        "coverage_percent": float(result["coveragePercent"]),
        "layers": result["layers"],
        "step_path": step_path,
    }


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


def run_system(optics, glass=None, cad_wavefront=None, ray_mask=None):
    """Calcula frente de onda, PSF, OTF, MTF y la imagen del objetivo."""
    if glass is not None and cad_wavefront is None:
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
    if cad_wavefront is not None:
        wavefront = np.asarray(cad_wavefront, dtype=float).reshape(sample_count, sample_count)
        if ray_mask is not None:
            mask &= np.asarray(ray_mask, dtype=bool).reshape(sample_count, sample_count)
        if mask.sum() < 4:
            raise ValueError("El STEP transmite menos de cuatro rayos de la pupila.")
        wavefront[~mask] = 0.0
    elif glass is None:
        wavefront = np.zeros((sample_count, sample_count))
    else:
        wavefront = wavefront_error(X, Y, mask, optics, glass)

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
    """Calcula la referencia ideal y el sistema trazado sobre el STEP."""
    parser = argparse.ArgumentParser(
        description="Calcula MTF comparando una pupila ideal con el parabrisas STEP."
    )
    parser.add_argument(
        "--step",
        type=Path,
        default=DEFAULT_STEP,
        help="Ruta del archivo CAD .stp/.step (por defecto, el STEP del proyecto).",
    )
    parser.add_argument(
        "--skip-analytic-sweeps",
        action="store_true",
        help="Omite los barridos heredados del modelo analitico, que no usan el STEP.",
    )
    args = parser.parse_args()

    cad = trace_step_wavefront(args.step, OPTICS, GLASS)
    reference = run_system(OPTICS)
    with_glass = run_system(
        OPTICS,
        GLASS,
        cad_wavefront=cad["wavefront"],
        ray_mask=cad["mask"],
    )
    cutoff = 2 * OPTICS["NA"] / (OPTICS["wavelength_um"] * 1e-3)

    print(f"Geometria CAD: {cad['step_path']}")
    print(f"Capas trazadas: {', '.join(cad['layers'])}")
    print(
        f"Longitud de onda: {OPTICS['wavelength_um']:.3f} um; "
        f"incidencia: {OPTICS['incidence_angle_deg']:.1f} grados"
    )
    print(
        f"Pupila: {OPTICS['pupil_diameter_mm']:.2f} mm; "
        f"distancia focal: {OPTICS['focal_length_mm']:.2f} mm; "
        f"inclinacion CAD: {GLASS['tilt_deg']:.1f} grados"
    )
    print(
        "Indices de refraccion: "
        f"vidrio={refractive_index(OPTICS['wavelength_um'], GLASS['A_glass'], GLASS['B_glass']):.4f}, "
        f"PVB={refractive_index(OPTICS['wavelength_um'], GLASS['A_pvb'], GLASS['B_pvb']):.4f}"
    )
    print(
        f"Cobertura de pupila: {cad['traced']}/{cad['pupil_count']} rayos "
        f"({cad['coverage_percent']:.1f} %)"
    )
    print(
        "RMS antes de eliminar piston/inclinacion: "
        f"{cad['raw_rms_waves']:.4f} ondas"
    )
    print("La MTF usa el frente corregido de piston e inclinacion global.")
    print("Nota: la geometria del sistema con vidrio se obtiene del STEP.")
    print("La referencia sin vidrio es una pupila ideal con la misma apertura.")
    print(f"Frecuencia de corte: {cutoff:.2f} ciclos/mm\n")
    print("Sistema sin vidrio:")
    print_table(OPTICS, None, reference)
    plot_system(reference, OPTICS, "Sistema sin vidrio")
    print("\nSistema con parabrisas STEP:")
    print_table(OPTICS, None, with_glass)
    plot_system(with_glass, OPTICS, "Sistema con parabrisas STEP")
    if not args.skip_analytic_sweeps:
        print(
            "\nLos siguientes barridos usan el modelo analitico heredado; "
            "no modifican ni vuelven a trazar la geometria STEP."
        )
        run_parameter_sweeps()
    plt.show()


if __name__ == "__main__":
    main()

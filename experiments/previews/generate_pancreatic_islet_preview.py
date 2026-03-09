#!/usr/bin/env python3
"""Generate a 3D pancreatic islet preview asset and poster."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from scipy.spatial.distance import cdist
import trimesh


SEED = 7
ELLIPSOID_AXES = np.array([1.15, 0.92, 0.80], dtype=float)


@dataclass(frozen=True)
class CellSpec:
    name: str
    count: int
    radius_range: tuple[float, float]
    radial_range: tuple[float, float]
    color: tuple[int, int, int, int]


@dataclass(frozen=True)
class Cell:
    kind: str
    position: np.ndarray
    radius: float
    color: tuple[int, int, int, int]


CELL_SPECS = (
    CellSpec("beta", 128, (0.070, 0.092), (0.00, 0.68), (69, 132, 214, 255)),
    CellSpec("alpha", 46, (0.070, 0.090), (0.56, 1.02), (235, 119, 80, 255)),
    CellSpec("delta", 14, (0.060, 0.078), (0.45, 0.96), (84, 173, 144, 255)),
    CellSpec("pp", 8, (0.056, 0.072), (0.62, 1.05), (165, 112, 201, 255)),
    CellSpec("epsilon", 4, (0.050, 0.064), (0.38, 0.90), (238, 198, 82, 255)),
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def ensure_directories(root: Path) -> tuple[Path, Path]:
    preview_dir = root / "workspace" / "experiments" / "previews"
    figure_dir = root / "workspace" / "paper" / "figures"
    preview_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    (root / "experiments" / "previews").mkdir(parents=True, exist_ok=True)
    (root / "paper" / "figures").mkdir(parents=True, exist_ok=True)
    return preview_dir, figure_dir


def sample_point(rng: np.random.Generator, radial_range: tuple[float, float]) -> np.ndarray:
    inner, outer = radial_range
    radius = ((outer**3 - inner**3) * rng.random() + inner**3) ** (1.0 / 3.0)
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    jitter = rng.normal(scale=[0.02, 0.018, 0.014], size=3)
    return direction * radius * ELLIPSOID_AXES + jitter


def place_cells(rng: np.random.Generator) -> list[Cell]:
    placed: list[Cell] = []
    positions = np.empty((0, 3), dtype=float)
    radii = np.empty((0,), dtype=float)

    for spec in CELL_SPECS:
        added = 0
        attempts = 0
        relax_after = spec.count * 120
        while added < spec.count:
            attempts += 1
            radius = float(rng.uniform(*spec.radius_range))
            position = sample_point(rng, spec.radial_range)

            if len(placed) == 0:
                clearance_ok = True
            else:
                distances = cdist(position[None, :], positions)[0]
                packing_margin = 0.92 if attempts < relax_after else 0.87
                clearance_ok = bool(np.all(distances >= (radii + radius) * packing_margin))

            if clearance_ok:
                placed.append(Cell(spec.name, position, radius, spec.color))
                positions = np.vstack([positions, position])
                radii = np.append(radii, radius)
                added += 1
                attempts = 0
            elif attempts > spec.count * 300:
                raise RuntimeError(f"Could not place all {spec.name} cells without overlap.")

    return placed


def build_capillary_paths() -> list[np.ndarray]:
    return [
        np.array(
            [
                [-1.42, -0.12, -0.18],
                [-0.88, -0.08, -0.05],
                [-0.34, 0.02, 0.06],
                [0.18, 0.15, 0.08],
                [0.70, 0.20, 0.02],
                [1.36, 0.30, 0.16],
            ]
        ),
        np.array(
            [
                [-1.30, 0.36, 0.10],
                [-0.76, 0.24, 0.08],
                [-0.22, 0.08, 0.02],
                [0.34, -0.08, -0.04],
                [0.86, -0.24, -0.10],
                [1.28, -0.36, -0.14],
            ]
        ),
        np.array(
            [
                [-0.20, -1.10, -0.12],
                [-0.12, -0.70, -0.04],
                [0.00, -0.28, 0.04],
                [0.06, 0.18, 0.08],
                [0.12, 0.60, 0.04],
                [0.20, 1.08, -0.08],
            ]
        ),
        np.array(
            [
                [0.16, -0.26, -0.80],
                [0.12, -0.16, -0.46],
                [0.02, -0.04, -0.12],
                [-0.06, 0.10, 0.20],
                [-0.12, 0.24, 0.52],
                [-0.16, 0.36, 0.86],
            ]
        ),
    ]


def polydata_to_trimesh(mesh: pv.PolyData, color: tuple[int, int, int, int]) -> trimesh.Trimesh:
    surface = mesh.triangulate().extract_surface(algorithm="dataset_surface")
    faces = surface.faces.reshape(-1, 4)[:, 1:]
    tri = trimesh.Trimesh(
        vertices=np.asarray(surface.points).copy(),
        faces=np.asarray(faces).copy(),
        process=False,
    )
    tri.visual.vertex_colors = np.tile(np.array(color, dtype=np.uint8), (len(tri.vertices), 1))
    return tri


def export_glb(cells: list[Cell], destination: Path) -> None:
    base_sphere = pv.Sphere(radius=1.0, theta_resolution=16, phi_resolution=16)
    sphere_faces = base_sphere.faces.reshape(-1, 4)[:, 1:]

    scene = trimesh.Scene()
    by_type: dict[str, list[Cell]] = {}
    for cell in cells:
        by_type.setdefault(cell.kind, []).append(cell)

    for kind, typed_cells in by_type.items():
        color = typed_cells[0].color
        for index, cell in enumerate(typed_cells):
            tri = trimesh.Trimesh(
                vertices=np.asarray(base_sphere.points).copy(),
                faces=np.asarray(sphere_faces).copy(),
                process=False,
            )
            tri.visual.vertex_colors = np.tile(np.array(color, dtype=np.uint8), (len(tri.vertices), 1))
            transform = trimesh.transformations.compose_matrix(
                scale=[cell.radius, cell.radius, cell.radius],
                translate=cell.position.tolist(),
            )
            scene.add_geometry(tri, node_name=f"{kind}_{index}", transform=transform)

    vessel_color = (176, 52, 66, 255)
    for index, anchors in enumerate(build_capillary_paths()):
        spline = pv.Spline(anchors, 120)
        tube = spline.tube(radius=0.034 if index < 2 else 0.028, n_sides=12)
        tri = polydata_to_trimesh(tube, vessel_color)
        scene.add_geometry(tri, node_name=f"capillary_{index}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    scene.export(destination)


def export_poster(cells: list[Cell], destination: Path) -> None:
    fig = plt.figure(figsize=(8, 8), dpi=200)
    fig.patch.set_facecolor("#f5efe5")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#f5efe5")

    for spec in CELL_SPECS:
        typed = [cell for cell in cells if cell.kind == spec.name]
        positions = np.array([cell.position for cell in typed])
        sizes = np.array([(cell.radius * 135.0) ** 2 for cell in typed])
        color = np.array(spec.color[:3]) / 255.0
        ax.scatter(
            positions[:, 0],
            positions[:, 1],
            positions[:, 2],
            s=sizes,
            c=[color],
            alpha=0.92,
            linewidths=0.0,
            depthshade=True,
        )

    for anchors in build_capillary_paths():
        ax.plot(
            anchors[:, 0],
            anchors[:, 1],
            anchors[:, 2],
            color="#b13445",
            linewidth=3.6,
            alpha=0.95,
        )

    u = np.linspace(0.0, 2.0 * np.pi, 32)
    v = np.linspace(0.0, np.pi, 18)
    x = 1.02 * ELLIPSOID_AXES[0] * np.outer(np.cos(u), np.sin(v))
    y = 1.02 * ELLIPSOID_AXES[1] * np.outer(np.sin(u), np.sin(v))
    z = 1.02 * ELLIPSOID_AXES[2] * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(x, y, z, rstride=3, cstride=3, color="#d3c4af", linewidth=0.6, alpha=0.48)

    ax.view_init(elev=21, azim=32)
    ax.set_box_aspect(ELLIPSOID_AXES)
    radius = 1.22
    ax.set_xlim(-radius, radius)
    ax.set_ylim(-radius, radius)
    ax.set_zlim(-radius, radius)
    ax.set_axis_off()
    plt.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)

    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=200, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)


def mirror_for_export(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def main() -> None:
    rng = np.random.default_rng(SEED)
    root = repo_root()
    preview_dir, figure_dir = ensure_directories(root)
    glb_path = preview_dir / "pancreatic-islet-model.glb"
    poster_path = figure_dir / "pancreatic-islet-poster.png"

    cells = place_cells(rng)
    export_glb(cells, glb_path)
    export_poster(cells, poster_path)

    mirror_for_export(glb_path, root / "experiments" / "previews" / glb_path.name)
    mirror_for_export(poster_path, root / "paper" / "figures" / poster_path.name)

    loaded = trimesh.load(glb_path, force="scene")
    print(f"Wrote {glb_path} ({glb_path.stat().st_size} bytes)")
    print(f"Wrote {poster_path} ({poster_path.stat().st_size} bytes)")
    print(f"GLB scene geometry count: {len(loaded.geometry)}")


if __name__ == "__main__":
    main()

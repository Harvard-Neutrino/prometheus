"""Volumes around a detector, for asking whether a point is inside it.

Two shapes are available, each with an optional padding in metres:

``"cylinder"``
    Vertical cylinder around the modules. The axis passes through the mean
    module position, the radius reaches the farthest module, and the caps are
    at the lowest and highest module. Padding is added to the radius and to
    each cap.

``"hull"``
    Convex hull of the module positions. Padding moves every face outward by
    that distance, so at the edges and corners the volume reaches a little
    farther than the padding.
"""

from dataclasses import dataclass

import numpy as np

SHAPES = ("cylinder", "hull")


@dataclass(frozen=True)
class Cylinder:
    """Vertical cylinder.

    Parameters
    ----------
    center_xy : np.ndarray
        Position of the axis in the horizontal plane [m].
    radius : float
        Radius [m].
    z_min, z_max : float
        Heights of the lower and upper cap [m].
    """

    center_xy: np.ndarray
    radius: float
    z_min: float
    z_max: float

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Return whether each point of an ``(N, 3)`` array is inside, boundary included."""
        points = np.atleast_2d(points)
        r = np.linalg.norm(points[:, :2] - self.center_xy, axis=1)
        z = points[:, 2]
        return (r <= self.radius) & (z >= self.z_min) & (z <= self.z_max)


@dataclass(frozen=True)
class ConvexVolume:
    """Intersection of half-spaces ``normals @ x + offsets <= 0``.

    Parameters
    ----------
    normals : np.ndarray
        Outward unit normals of the faces, shape ``(F, 3)``.
    offsets : np.ndarray
        Offsets of the faces [m], shape ``(F,)``.
    """

    normals: np.ndarray
    offsets: np.ndarray

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Return whether each point of an ``(N, 3)`` array is inside, boundary included."""
        points = np.atleast_2d(points)
        # Points on a face are inside; allow for rounding in the hull.
        tolerance = 1e-9 * max(1.0, float(np.abs(self.offsets).max()))
        return np.all(points @ self.normals.T + self.offsets <= tolerance, axis=1)


def cylinder_around(coords: np.ndarray, padding: float = 0.0) -> Cylinder:
    """Return the cylinder around module positions, see the module docstring."""
    coords = np.asarray(coords, dtype=float)
    center_xy = coords[:, :2].mean(axis=0)
    radius = np.linalg.norm(coords[:, :2] - center_xy, axis=1).max() + padding
    z_min = coords[:, 2].min() - padding
    z_max = coords[:, 2].max() + padding
    if radius <= 0 or z_max <= z_min:
        raise ValueError(
            "The cylinder around these modules has no volume (a single string or a flat "
            "layer of modules). Use a padding greater than zero."
        )
    return Cylinder(center_xy, float(radius), float(z_min), float(z_max))


def hull_around(coords: np.ndarray, padding: float = 0.0) -> ConvexVolume:
    """Return the convex hull of module positions, see the module docstring."""
    from scipy.spatial import ConvexHull, QhullError

    coords = np.asarray(coords, dtype=float)
    try:
        hull = ConvexHull(coords)
    except QhullError:
        raise ValueError(
            "The convex hull of these modules has no volume (for example a single string "
            "or a flat layer of modules). Use the cylinder shape with a padding instead."
        ) from None
    # qhull gives unit outward normals, with normal @ x + offset <= 0 inside.
    normals = hull.equations[:, :3]
    offsets = hull.equations[:, 3] - padding
    return ConvexVolume(normals, offsets)


def volume_around(coords: np.ndarray, shape: str, padding: float = 0.0):
    """Return a volume around module positions.

    Parameters
    ----------
    coords : np.ndarray
        Module positions, shape ``(N, 3)`` [m].
    shape : str
        ``"cylinder"`` or ``"hull"``.
    padding : float, optional
        Distance added outside the modules [m]. Must not be negative.

    Returns
    -------
    Cylinder or ConvexVolume
        Object with a ``contains(points)`` method.
    """
    if padding < 0:
        raise ValueError(f"padding must not be negative, got {padding}")
    if shape == "cylinder":
        return cylinder_around(coords, padding)
    if shape == "hull":
        return hull_around(coords, padding)
    raise ValueError(f"shape must be one of {SHAPES}, got {shape!r}")

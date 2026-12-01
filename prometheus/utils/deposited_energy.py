"""Energy deposited inside a volume around the detector.

A deposition is anything that was handed to the photon propagator as a light
source: the energy losses of charged leptons (stochastic losses, and continuous
losses spread along the track), hadronic cascades, and electromagnetic
cascades. Each is a ``Loss`` with an energy and a position, stored on the
particle that produced it. Neutrinos and particles that were not propagated
deposit nothing.

The energies are those given to the photon propagator. A hadronic cascade
counts with its full energy, although it gives less light per GeV than an
electromagnetic one.
"""

import logging
import re
from typing import Iterable, Iterator

import numpy as np

from ..detector.volume import volume_around

logger = logging.getLogger(__name__)

_NAME = re.compile(r"^[A-Za-z0-9_]+$")
# The PPC path drops losses farther than this beyond the outer radius of the
# detector (r_inice in ppc_photon_propagator and new_proposal_lepton_propagator).
_KEPT_BEYOND_MODULES = 1000.0


def iter_losses(particles: Iterable) -> Iterator:
    """Yield the losses of these particles and of all their descendants."""
    for particle in particles:
        yield from getattr(particle, "losses", [])
        yield from iter_losses(getattr(particle, "children", []))


def deposited_energy(particles: Iterable, volume) -> float:
    """Return the energy [GeV] of the losses of these particles inside a volume.

    Parameters
    ----------
    particles : iterable of Particle
        Final states of one event, after propagation.
    volume : Cylinder or ConvexVolume
        Volume with a ``contains(points)`` method.

    Returns
    -------
    float
        Sum of the energies of the losses inside the volume [GeV].
    """
    losses = list(iter_losses(particles))
    if not losses:
        return 0.0
    positions = np.array([loss.position for loss in losses], dtype=float)
    energies = np.array([loss.e for loss in losses], dtype=float)
    return float(energies[volume.contains(positions)].sum())


def build_volumes(coords: np.ndarray, definitions: Iterable[dict]) -> dict:
    """Return the volumes named in the configuration.

    Parameters
    ----------
    coords : np.ndarray
        Module positions, shape ``(N, 3)`` [m].
    definitions : iterable of dict
        Each with ``name``, ``shape`` (``"cylinder"`` or ``"hull"``) and
        optionally ``padding`` in metres (default 0).

    Returns
    -------
    dict
        Volume for each name, in the order given.
    """
    volumes = {}
    for definition in definitions:
        unknown = set(definition) - {"name", "shape", "padding"}
        if unknown:
            raise ValueError(
                f"Unknown keys {sorted(unknown)} in deposited-energy volume {definition}"
            )
        name = definition["name"]
        if not _NAME.match(name):
            raise ValueError(f"Volume name {name!r} may only hold letters, digits and underscores")
        if name in volumes:
            raise ValueError(f"Volume name {name!r} is used twice")
        padding = float(definition.get("padding", 0.0))
        if padding > _KEPT_BEYOND_MODULES:
            logger.warning(
                "Volume %r has a padding of %.0f m, but the PPC path keeps losses only within "
                "%.0f m of the outermost module distance; deposits farther out are missing.",
                name,
                padding,
                _KEPT_BEYOND_MODULES,
            )
        volumes[name] = volume_around(coords, definition["shape"], padding)
    return volumes


def deposited_energy_columns(events: Iterable, volumes: dict) -> dict:
    """Return the deposited energy of every event in every volume.

    Parameters
    ----------
    events : iterable of InjectionEvent
        Events after propagation.
    volumes : dict
        Volume for each name, as from :func:`build_volumes`.

    Returns
    -------
    dict
        ``"deposited_energy_<name>"`` to an array with one value per event [GeV].
    """
    events = list(events)
    columns = {}
    for name, volume in volumes.items():
        values = [deposited_energy(event.final_states, volume) for event in events]
        columns[f"deposited_energy_{name}"] = np.array(values, dtype=float)
    return columns


# Interaction type of the continuous losses spread along a track.
CONTINUOUS = 1000000008


def _loss_groups(particles: Iterable) -> Iterator[list]:
    """Yield the losses of these particles and their descendants as rows.

    A point loss is a row of its own. The continuous losses of one particle,
    equal deposits at equal steps along a line, form a single row. If they are
    not evenly spread they stay separate rows, so nothing is lost.
    """
    for particle in particles:
        losses = getattr(particle, "losses", [])
        continuous = [loss for loss in losses if int(loss.int_type) == CONTINUOUS]
        for loss in losses:
            if int(loss.int_type) != CONTINUOUS:
                yield [loss]
        if _evenly_spread(continuous):
            yield continuous
        else:
            for loss in continuous:
                yield [loss]
        yield from _loss_groups(getattr(particle, "children", []))


def _evenly_spread(losses: list) -> bool:
    """Whether these losses have equal energies at equal steps along a line."""
    if len(losses) < 2:
        return bool(losses)
    energies = np.array([loss.e for loss in losses], dtype=float)
    positions = np.array([loss.position for loss in losses], dtype=float)
    steps = np.diff(positions, axis=0)
    same_energy = np.allclose(energies, energies[0], rtol=1e-12, atol=0.0)
    same_step = np.allclose(steps, steps[0], rtol=0.0, atol=1e-6)
    return bool(same_energy and same_step)


def loss_columns(events: Iterable, volumes: dict) -> dict:
    """Return the losses that touch at least one volume, one list per event.

    Point losses (stochastic losses and cascades) are one entry each. The
    continuous losses of a track are one entry: ``losses_n`` deposits of
    ``losses_energy / losses_n`` each, evenly spaced from ``(losses_x, losses_y,
    losses_z)`` to ``(losses_x_end, losses_y_end, losses_z_end)``. For a point
    loss the end is the start and ``losses_n`` is 1.

    Parameters
    ----------
    events : iterable of InjectionEvent
        Events after propagation.
    volumes : dict
        Volume for each name, as from :func:`build_volumes`. Must not be empty.

    Returns
    -------
    dict
        Lists with one array per event: ``losses_energy`` [GeV], ``losses_x``,
        ``losses_y``, ``losses_z``, ``losses_x_end``, ``losses_y_end``,
        ``losses_z_end`` [m], ``losses_n``, ``losses_type`` (PROPOSAL interaction
        type or PDG code), and for each volume ``losses_energy_in_<name>``, the
        part of the entry's energy inside that volume [GeV]. Summing
        ``losses_energy_in_<name>`` gives ``deposited_energy_<name>``.
    """
    if not volumes:
        raise ValueError("Storing losses needs at least one deposited-energy volume")
    labels = ["energy", "x", "y", "z", "x_end", "y_end", "z_end", "n", "type"]
    labels += [f"energy_in_{name}" for name in volumes]
    columns = {f"losses_{label}": [] for label in labels}
    for event in events:
        rows = {label: [] for label in labels}
        for group in _loss_groups(event.final_states):
            positions = np.array([loss.position for loss in group], dtype=float)
            energies = np.array([loss.e for loss in group], dtype=float)
            inside = {name: volume.contains(positions) for name, volume in volumes.items()}
            if not any(mask.any() for mask in inside.values()):
                continue
            rows["energy"].append(energies.sum())
            for axis, label in enumerate("xyz"):
                rows[label].append(positions[0, axis])
                rows[f"{label}_end"].append(positions[-1, axis])
            rows["n"].append(len(group))
            rows["type"].append(int(group[0].int_type))
            for name, mask in inside.items():
                rows[f"energy_in_{name}"].append(energies[mask].sum())
        for label, values in rows.items():
            dtype = np.int64 if label in ("n", "type") else float
            columns[f"losses_{label}"].append(np.array(values, dtype=dtype))
    return columns

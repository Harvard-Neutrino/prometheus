"""Tests for the volumes around a detector and the deposited energy inside them."""

from types import SimpleNamespace

import numpy as np
import pytest

from prometheus.config_types import PrometheusConfig
from prometheus.detector.volume import Cylinder, ConvexVolume, volume_around
from prometheus.lepton_propagation import Loss
from prometheus.particle import PropagatableParticle
from prometheus.utils.deposited_energy import (
    build_volumes,
    deposited_energy,
    deposited_energy_columns,
    iter_losses,
    loss_columns,
)

HADRONS = -2000001006
CONTINUOUS = 1000000008


def square_array(offset=(0.0, 0.0, 0.0)):
    """Four strings on a 100 m square, modules from z = -50 to 50 m, shifted by offset."""
    coords = []
    for x in (-50.0, 50.0):
        for y in (-50.0, 50.0):
            for z in np.linspace(-50.0, 50.0, 5):
                coords.append((x, y, z))
    return np.array(coords) + np.array(offset)


def particle(pdg, energy, position, losses=(), children=()):
    position = np.array(position, dtype=float)
    direction = np.array([0.0, 0.0, 1.0])
    p = PropagatableParticle(pdg, energy, position, direction, None, None, time=0.0)
    p.losses.extend(losses)
    p.children.extend(children)
    return p


def loss(energy, position, int_type=CONTINUOUS):
    return Loss(int_type, energy, np.array(position, dtype=float))


class TestCylinder:
    def test_bounds_follow_the_modules(self):
        volume = volume_around(square_array(), "cylinder")
        assert isinstance(volume, Cylinder)
        assert volume.radius == pytest.approx(50 * np.sqrt(2))
        assert (volume.z_min, volume.z_max) == (-50.0, 50.0)

    def test_padding_widens_radius_and_both_caps(self):
        volume = volume_around(square_array(), "cylinder", padding=10.0)
        assert volume.radius == pytest.approx(50 * np.sqrt(2) + 10)
        assert (volume.z_min, volume.z_max) == (-60.0, 60.0)

    def test_contains(self):
        volume = volume_around(square_array(), "cylinder")
        points = [(0, 0, 0), (70, 0, 0), (71, 0, 0), (0, 0, 50), (0, 0, 50.1)]
        assert volume.contains(np.array(points)).tolist() == [True, True, False, True, False]

    def test_follows_an_offset_detector(self):
        volume = volume_around(square_array(offset=(500.0, -200.0, -2000.0)), "cylinder")
        assert volume.contains(np.array([[500.0, -200.0, -2000.0]])).tolist() == [True]
        assert volume.contains(np.array([[0.0, 0.0, 0.0]])).tolist() == [False]

    def test_caps_follow_the_modules_not_their_mean(self):
        # More modules near the top must not move the lower cap.
        coords = np.vstack([square_array(), [[0.0, 0.0, 40.0]] * 50])
        volume = volume_around(coords, "cylinder")
        assert volume.z_min == -50.0

    def test_single_string_needs_padding(self):
        string = np.column_stack([np.zeros(5), np.zeros(5), np.linspace(-50, 50, 5)])
        with pytest.raises(ValueError, match="no volume"):
            volume_around(string, "cylinder")
        volume = volume_around(string, "cylinder", padding=20.0)
        assert volume.contains(np.array([[15.0, 0.0, 0.0]])).tolist() == [True]


class TestHull:
    def test_contains_and_excludes_corners_of_the_cylinder(self):
        volume = volume_around(square_array(), "hull")
        assert isinstance(volume, ConvexVolume)
        # (60, 0, 0) is inside the cylinder (radius 70.7 m) but outside the square.
        points = [(0, 0, 0), (50, 50, 50), (49, 0, 0), (60, 0, 0)]
        assert volume.contains(np.array(points)).tolist() == [True, True, True, False]

    def test_padding_moves_faces_out(self):
        volume = volume_around(square_array(), "hull", padding=10.0)
        points = [(59.9, 0, 0), (60.1, 0, 0), (0, 0, -59.9), (0, 0, -60.1)]
        assert volume.contains(np.array(points)).tolist() == [True, False, True, False]

    def test_flat_layout_raises(self):
        layer = square_array()
        layer[:, 2] = 0.0
        with pytest.raises(ValueError, match="no volume"):
            volume_around(layer, "hull")


class TestVolumeArguments:
    def test_unknown_shape(self):
        with pytest.raises(ValueError, match="shape"):
            volume_around(square_array(), "sphere")

    def test_negative_padding(self):
        with pytest.raises(ValueError, match="padding"):
            volume_around(square_array(), "hull", padding=-1.0)

    def test_build_volumes_checks_names_and_keys(self):
        coords = square_array()
        twice = [{"name": "a", "shape": "hull"}, {"name": "a", "shape": "cylinder"}]
        with pytest.raises(ValueError, match="used twice"):
            build_volumes(coords, twice)
        with pytest.raises(ValueError, match="letters"):
            build_volumes(coords, [{"name": "a b", "shape": "hull"}])
        with pytest.raises(ValueError, match="Unknown keys"):
            build_volumes(coords, [{"name": "a", "shape": "hull", "pad": 1}])
        definitions = [
            {"name": "inner", "shape": "hull"},
            {"name": "outer", "shape": "cylinder", "padding": 100},
        ]
        volumes = build_volumes(coords, definitions)
        assert list(volumes) == ["inner", "outer"]


class TestDepositedEnergy:
    def test_sums_losses_inside_including_descendants(self):
        volume = volume_around(square_array(), "hull")
        grandchild = particle(11, 0.05, (0, 0, 10), losses=[loss(0.05, (0, 0, 10))])
        child_losses = [loss(1.5, (10, 0, 0)), loss(7.0, (500, 0, 0))]
        child = particle(13, 2.0, (0, 0, 0), losses=child_losses, children=[grandchild])
        muon_losses = [loss(3.0, (0, 0, -300)), loss(4.0, (0, 0, 0))]
        muon = particle(13, 100.0, (0, 0, -300), losses=muon_losses, children=[child])
        cascade = particle(HADRONS, 20.0, (0, 0, 0), losses=[loss(20.0, (0, 0, 0), HADRONS)])
        neutrino = particle(14, 50.0, (0, 0, 0))
        assert len(list(iter_losses([muon, cascade, neutrino]))) == 6
        expected = 4.0 + 1.5 + 0.05 + 20.0
        assert deposited_energy([muon, cascade, neutrino], volume) == pytest.approx(expected)

    def test_no_losses_is_zero(self):
        volume = volume_around(square_array(), "hull")
        neutrino = particle(14, 10.0, (0, 0, 0))
        assert deposited_energy([neutrino], volume) == 0.0

    def test_columns_per_volume(self):
        definitions = [
            {"name": "hull", "shape": "hull"},
            {"name": "padded", "shape": "hull", "padding": 100},
        ]
        volumes = build_volumes(square_array(), definitions)
        muon = particle(13, 10.0, (0, 0, 0), losses=[loss(2.0, (0, 0, 0)), loss(3.0, (120, 0, 0))])
        events = [
            SimpleNamespace(final_states=[muon]),
            SimpleNamespace(final_states=[particle(14, 10.0, (0, 0, 0))]),
        ]
        columns = deposited_energy_columns(events, volumes)
        assert columns["deposited_energy_hull"].tolist() == [2.0, 0.0]
        assert columns["deposited_energy_padded"].tolist() == [5.0, 0.0]


class TestLossColumns:
    def setup_method(self):
        definitions = [
            {"name": "hull", "shape": "hull"},
            {"name": "padded", "shape": "hull", "padding": 100},
        ]
        self.volumes = build_volumes(square_array(), definitions)
        # Continuous losses as the propagators make them: equal deposits every 30 m.
        self.track = [loss(0.5, (x, 0, 0)) for x in np.arange(0.0, 400.0, 30.0)]
        points = [loss(3.0, (120, 0, 0), 1000000002), loss(5.0, (400, 0, 0), 1000000002)]
        cascade = particle(HADRONS, 6.0, (10, 10, 10), losses=[loss(6.0, (10, 10, 10), HADRONS)])
        muon = particle(13, 10.0, (0, 0, 0), losses=points + self.track, children=[cascade])
        self.events = [
            SimpleNamespace(final_states=[muon]),
            SimpleNamespace(final_states=[particle(14, 10.0, (0, 0, 0))]),
        ]

    def test_continuous_losses_are_one_entry(self):
        columns = loss_columns(self.events, self.volumes)
        # The point loss at x = 400 m is outside both volumes and dropped.
        assert columns["losses_type"][0].tolist() == [1000000002, CONTINUOUS, HADRONS]
        assert columns["losses_energy"][0].tolist() == [3.0, 7.0, 6.0]
        assert columns["losses_n"][0].tolist() == [1, 14, 1]
        assert columns["losses_x"][0].tolist() == [120.0, 0.0, 10.0]
        assert columns["losses_x_end"][0].tolist() == [120.0, 390.0, 10.0]
        assert columns["losses_energy_in_hull"][0].tolist() == [0.0, 1.0, 6.0]
        assert columns["losses_energy_in_padded"][0].tolist() == [3.0, 3.0, 6.0]
        assert columns["losses_energy"][1].tolist() == []

    def test_continuous_entry_rebuilds_every_deposit(self):
        columns = loss_columns(self.events, self.volumes)
        i = 1
        start = [columns[f"losses_{a}"][0][i] for a in "xyz"]
        end = [columns[f"losses_{a}_end"][0][i] for a in "xyz"]
        n = columns["losses_n"][0][i]
        rebuilt = np.linspace(start, end, n)
        original = np.array([deposit.position for deposit in self.track])
        np.testing.assert_allclose(rebuilt, original, atol=1e-12)
        each = columns["losses_energy"][0][i] / n
        assert each == pytest.approx(0.5, rel=1e-15)

    def test_uneven_continuous_losses_stay_separate(self):
        track = [loss(1.0, (0, 0, 0)), loss(2.0, (1, 0, 0)), loss(1.0, (5, 0, 0))]
        events = [SimpleNamespace(final_states=[particle(13, 10.0, (0, 0, 0), losses=track)])]
        columns = loss_columns(events, self.volumes)
        assert columns["losses_n"][0].tolist() == [1, 1, 1]

    def test_sums_equal_deposited_energy(self):
        losses = loss_columns(self.events, self.volumes)
        sums = deposited_energy_columns(self.events, self.volumes)
        for name in self.volumes:
            for i in range(len(self.events)):
                stored = losses[f"losses_energy_in_{name}"][i].sum()
                assert stored == pytest.approx(sums[f"deposited_energy_{name}"][i])

    def test_needs_a_volume(self):
        with pytest.raises(ValueError, match="at least one"):
            loss_columns(self.events, {})


def test_config_section():
    config = PrometheusConfig()
    assert config.deposited_energy.volumes == []
    assert config.deposited_energy.store_losses is False
    config.from_dict({"deposited energy": {"store losses": True}})
    assert config.deposited_energy.store_losses is True
    config.from_dict({"deposited energy": {"volumes": [{"name": "hull", "shape": "hull"}]}})
    assert config["deposited energy"]["volumes"][0]["shape"] == "hull"

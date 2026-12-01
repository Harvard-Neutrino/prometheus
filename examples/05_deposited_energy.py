#!/usr/bin/env python3
"""05_deposited_energy.py
Store the energy deposited near the detector in the MC truth.

Simulates muon neutrino CC events in IceCube and stores, for each event, the
energy deposited inside the detector hexagon enlarged by 350 m: the convex
hull of the modules with every face moved out by 350 m. A second volume, the
hull itself, is stored for comparison.

The deposited energy is the energy of everything handed to the photon
propagator as a light source: muon energy losses and hadronic and
electromagnetic cascades. See "Deposited Energy" in docs/usage.md.

Usage: python examples/05_deposited_energy.py [--nevents N]
"""

import argparse
from pathlib import Path

import awkward as ak
import numpy as np

from prometheus import Prometheus, config

REPO_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--nevents", type=int, default=20)
    args = parser.parse_args()

    config.run.run_number = 5
    config.run.random_state_seed = 5
    config.run.nevents = args.nevents
    config.run.storage_prefix = str(REPO_ROOT / "examples" / "output") + "/"
    config.detector.geo_file = str(REPO_ROOT / "resources" / "geofiles" / "icecube.geo")

    # Through-going and starting muons from nu_mu CC, 1 TeV to 1 PeV.
    simulation = config.injection.lepton_injector.simulation
    config.injection.name = "LeptonInjector"
    simulation.is_ranged = True
    simulation.final_state_1 = "MuMinus"
    simulation.final_state_2 = "Hadrons"
    simulation.minimal_energy = 1e3
    simulation.maximal_energy = 1e6
    simulation.power_law = 1.5

    config.photon_propagator.name = "PPC"
    config.photon_propagator.ppc.paths.force = True

    # Each volume adds the field deposited_energy_<name> [GeV] to mc_truth.
    config.deposited_energy.volumes = [
        {"name": "hexagon_350m", "shape": "hull", "padding": 350.0},
        {"name": "hexagon", "shape": "hull"},
    ]

    Prometheus().sim()

    truth = ak.from_parquet(config.run.outfile).mc_truth
    neutrino = ak.to_numpy(truth.initial_state_energy)
    padded = ak.to_numpy(truth.deposited_energy_hexagon_350m)
    hexagon = ak.to_numpy(truth.deposited_energy_hexagon)
    print(f"\n{'event':>5s} {'E_nu [TeV]':>11s} {'hexagon + 350 m [TeV]':>22s} {'hexagon [TeV]':>14s}")
    for i in np.argsort(-padded):
        print(f"{i:5d} {neutrino[i] / 1e3:11.2f} {padded[i] / 1e3:22.3f} {hexagon[i] / 1e3:14.3f}")
    print(f"\n{np.sum(padded > 0)} of {len(padded)} events deposit energy within 350 m of the hexagon.")


if __name__ == "__main__":
    main()

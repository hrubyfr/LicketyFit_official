"""Steering macro for LicketyFit output on simulation (MC truth available).

Truth comes from a preprocessed WCSim ROOT file (EntryExit tree: primary entry/exit
points in WCSim cm), matched to the fit output via source_event_index <-> evt.

Usage: python analyze_simulation.py [dict_file] [plot_dir] [truth_root_file]
"""

import os
from pathlib import Path

import numpy as np

import lf_analysis as lf

# Config: edit in place.
PROJECT_ROOT = Path(__file__).parent.parent
DICT_FILE = PROJECT_ROOT / "outputs" / "estimates_wcte_muon_680MeV_general_charge_time.dict"
PLOT_DIR = PROJECT_ROOT / "scripts" / "plots" / "sim"
# Preprocessed EntryExit truth; must come from the same WCSim sample as DICT_FILE.
TRUTH_ROOT_FILE = "/home/frantisek/cernbox/MC_Production/out/wcsim_wCDS_mu-_RealisticBeam_680MeV_0cm_Esigma10MeV_Bsigma2cm__PrimaryTruth_merged_entryexit.root"
PRINT_DICT = False

# None derives the WCSim -> fit-frame offset from the dict metadata (prism y centre,
# +424.763 mm for WCTE); give a 3-tuple in mm to override.
WCSIM_TO_FIT_OFFSET_MM = None


def plot_residuals(residuals: dict, plot_dir, stem: str, title: str, word: str, unit: str = ""):
    """Residual grid (log y) for one group of quantities."""
    xlabel = {k: f"LicketyFit fitted {word} {k.split()[0]} - WCSim truth{unit}" for k in residuals}
    fig, _ = lf.plot_residual_grid(
        residuals, xlabel=xlabel, log=True, suptitle=f"MC -- {title} RESIDUALS",
    )
    lf.save_fig(fig, f"{plot_dir}/{stem}.png")


def plot_truth_vs_reco(data, truth, pairs, plot_dir, prefix: str):
    for label, (fit_key, truth_key) in pairs.items():
        fig, _ = lf.plot_truth_vs_reco_2d(
            np.asarray(truth[truth_key], dtype=float), lf.as_float(data, fit_key), label
        )
        lf.save_fig(fig, f"{plot_dir}/{prefix}_{label.split()[0]}_true_vs_reco.png")


def print_medians(residuals: dict, name: str):
    medians = ", ".join(
        f"{k.split()[0]}={np.nanmedian(v):.3g}" if np.isfinite(v).any() else f"{k.split()[0]}=nan"
        for k, v in residuals.items()
    )
    print(f"Median {name} residuals: {medians}")


def main():
    global DICT_FILE, PLOT_DIR, TRUTH_ROOT_FILE

    if len(os.sys.argv) > 1:
        DICT_FILE = os.sys.argv[1]
    if len(os.sys.argv) > 2:
        PLOT_DIR = os.sys.argv[2]
    if len(os.sys.argv) > 3:
        TRUTH_ROOT_FILE = os.sys.argv[3]

    if not os.path.exists(DICT_FILE):
        print(f"File not found: {DICT_FILE}")
        return
    if not TRUTH_ROOT_FILE or not os.path.exists(TRUTH_ROOT_FILE):
        print(f"Truth file not found: {TRUTH_ROOT_FILE!r} (set TRUTH_ROOT_FILE or pass it as argv[3])")
        return

    Path(PLOT_DIR).mkdir(parents=True, exist_ok=True)

    data = lf.load_output_dict(DICT_FILE)
    if PRINT_DICT:
        lf.dump_dict(data)

    offset = lf.wcsim_to_fit_offset_mm(data, WCSIM_TO_FIT_OFFSET_MM)
    print(f"WCSim -> fit frame offset [mm]: {offset.tolist()}")
    truth = lf.match_truth(data, lf.load_entry_exit_truth(TRUTH_ROOT_FILE, offset))

    # vertex: fit start vs truth entry, fit boundary exit vs truth exit
    for name, pairs in (("entry", lf.ENTRY_PAIRS), ("exit", lf.EXIT_PAIRS)):
        residuals = lf.simulation_residuals(data, truth, pairs)
        print_medians(residuals, name)
        plot_residuals(residuals, PLOT_DIR, f"sim_{name}_vertex",
                       f"{name.upper()} VERTEX", f"{name} vertex", " [mm]")
        plot_truth_vs_reco(data, truth, pairs, PLOT_DIR, name)

    # direction: only if the truth tree provides it
    try:
        residuals = lf.simulation_residuals(data, truth, lf.ENTRY_DIR_PAIRS)
        print_medians(residuals, "entry direction")
        plot_residuals(residuals, PLOT_DIR, "sim_entry_direction", "ENTRY DIRECTION", "direction")
        plot_truth_vs_reco(data, truth, lf.ENTRY_DIR_PAIRS, PLOT_DIR, "entry")
    except (KeyError, ValueError) as exc:
        print(f"Warning: truth direction not available ({exc}); skipping direction plots.")

    # energy and track length: only if the truth tree provides them
    try:
        plot_energy_length(data, truth, PLOT_DIR)
    except (KeyError, ValueError) as exc:
        print(f"Warning: truth energy/length not available ({exc}); skipping energy/length plots.")


def _core_range(values, lo=1.0, hi=99.0):
    """[p_lo, p_hi] of the finite values, to keep long tails from squashing the core."""
    values = np.asarray(values, dtype=float)
    return list(np.nanpercentile(values[np.isfinite(values)], [lo, hi]))


def plot_energy_length(data, truth, plot_dir):
    pairs = lf.ENERGY_PAIRS | lf.LENGTH_PAIRS
    residuals = lf.simulation_residuals(data, truth, pairs)
    print_medians(residuals, "energy/length")
    fig, _ = lf.plot_residual_grid(
        residuals, ncols=2, log=True,
        xlabel={
            "KE [MeV]": "LicketyFit initial KE - WCSim truth entry KE [MeV]",
            "length [mm]": "LicketyFit track length - WCSim truth length inside prism [mm]",
        },
        suptitle="MC -- ENERGY / LENGTH RESIDUALS",
    )
    lf.save_fig(fig, f"{plot_dir}/sim_energy_length.png")

    (energy_key, _), = lf.ENERGY_PAIRS.values()
    (length_key, true_length_key), = lf.LENGTH_PAIRS.values()
    reco_energy = lf.as_float(data, energy_key)
    reco_length = lf.as_float(data, length_key)
    true_length = np.asarray(truth[true_length_key], dtype=float)
    energy_label = "LicketyFit initial KE [MeV]"

    for x, xlabel, title, stem in (
        (reco_length, "LicketyFit track length [mm]",
         "Reco energy vs reco length", "reco_energy_vs_reco_length"),
        (true_length, "WCSim truth length inside prism [mm]",
         "Reco energy vs truth length", "reco_energy_vs_true_length"),
    ):
        fig, _ = lf.plot_hist2d(
            x, reco_energy, xlabel, energy_label, title,
            xy_range=[_core_range(x), _core_range(reco_energy)],
        )
        lf.save_fig(fig, f"{plot_dir}/{stem}.png")


if __name__ == "__main__":
    main()

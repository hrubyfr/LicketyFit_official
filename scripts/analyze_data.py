"""Steering macro for LicketyFit output on data (T5 hit position as reference)."""

import lf_analysis as lf
from pathlib import Path

# Config: edit in place.

RUN_NUMBER = "1608"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DICT_FILE_DIR = PROJECT_ROOT / "outputs"
RAW_DATA_DIR = Path("/eos/experiment/wcte/data/2025_commissioning/processed_offline_data/production_v1_1")
RAW_DATA_FILE = RAW_DATA_DIR / f"{RUN_NUMBER}" / f"WCTE_merged_production_R{RUN_NUMBER}.root"

DICT_FILE = DICT_FILE_DIR / f"estimates_run{RUN_NUMBER}_780p_muon_general_charge_time_relEff-none.dict"
PLOT_DIR = PROJECT_ROOT / "scripts/plots/data"
RESIDUAL_RANGE = (-250, 250)  # mm


def main():

    path = lf.find_output_file(RUN_NUMBER, DICT_FILE_DIR)
    df = lf.to_dataframe(lf.load_output_dict(path))
    print(f"Number of events: {len(df)}")

    # extract T5 truth positions for the events going through the muon tagger
    t5_x, t5_y = lf.extract_t5_truth(df.attrs["root_file"], df["event_number"].to_numpy())

    # plot vertex residuals
    fig, _ = lf.plot_residual_grid(
        lf.data_residuals(df, t5_x, t5_y),
        bins=50,
        hist_range=RESIDUAL_RANGE,
        log=True,
        xlabel={f"{a} [mm]": f"T5 hit position - LicketyFit vertex {a} [mm]" for a in "xyz"},
        suptitle="DATA -- VERTEX RESIDUALS",
    )
    lf.save_fig(fig, f"{PLOT_DIR}/vertex_residuals_run{RUN_NUMBER}.png")

    # plot direction distributions (no direction reference in data), log y
    fig, _ = lf.plot_distributions(
        {k: df[k] for k in ("cx", "cy", "cz")},
        log=True,
        xlabels={k: f"LicketyFit fitted direction cosine {k}" for k in ("cx", "cy", "cz")},
        suptitle="DATA -- DIRECTION RESIDUALS",
    )
    lf.save_fig(fig, f"{PLOT_DIR}/directions_run{RUN_NUMBER}.png")

    # plot T5 x and y vs LF reco comparisons
    fig, _ = lf.plot_truth_vs_reco_2d(
        t5_x, df["x"], "x [mm]", truth_name="T5", bins=[60, 60],
        zoom_range=[[-200, 200], [-200, 200]],
    )
    lf.save_fig(fig, f"{PLOT_DIR}/x_true_vs_reco_run{RUN_NUMBER}.png")

    fig, _ = lf.plot_truth_vs_reco_2d(
        t5_y, df["y"], "y [mm]", truth_name="T5", bins=[8, 32],
        zoom_range=[[-68.072, 68.075], [-200, 200]],
    )
    lf.save_fig(fig, f"{PLOT_DIR}/y_true_vs_reco_run{RUN_NUMBER}.png")


if __name__ == "__main__":
    main()

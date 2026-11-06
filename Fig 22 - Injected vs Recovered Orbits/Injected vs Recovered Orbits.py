"""
Injected vs Recovered Orbital Parameters
-------------------------------------------
Plot the injected and recovered semi-major axes and eccentricities at epochs 3 and 8,
for the fiducial architecture.

Input:
    Data/Part II - Demographics/5. Fiducial Case - IWA - 0.06, Contrast = 1e-10/5a. Observing Log.csv
    Data/Part II - Demographics/5. Fiducial Case - IWA - 0.06, Contrast = 1e-10/5c. Orbit Fits.pkl

Output:
    fig22_Injected_vs_Recovered_Orbits.png

Notes:
- Points show posterior medians; error bars show the 16th-84th percentiles.
- Plotted points and error bars retain full precision.
- Epoch number counts visits, including nondetections.
- Open markers show earlier posteriors retained after a nondetection.
- Planets without an orbital posterior at the selected epoch are omitted.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path

from PlotStyle import plotStyle
plotStyle()


# ----------------------------------  I/O  --------------------------------------- #
# Get the path to the current directory
curr_dir = Path(__file__).resolve().parent
data_dir = curr_dir.parent / "Data" / "Part II - Demographics" / "5. Fiducial Case - IWA - 0.06, Contrast = 1e-10"

# Read the injected parameters from the same observing log used for the orbit fits
obslog     = pd.read_csv(data_dir / "5a. Observing Log.csv")
planets_df = obslog[["PlanetID", "SMA_AU", "ecc"]].drop_duplicates().set_index("PlanetID")

# Orbital posteriors indexed by PlanetID and EpochNum
df_fits = pd.read_pickle(data_dir / "5c. Orbit Fits.pkl")
# ------------------------------------------------------------------------------- #


# --------------------------------  Figure Set-up  ------------------------------ #
epochs     = [3, 8]
parameters = ["sma", "ecc"]
columns    = ["SMA_AU", "ecc"]
labels     = ["Semi-major Axis (AU)", "Eccentricity"]
limits     = [(0.1, 10), (0, 0.6)]

fig, axs = plt.subplots(2, 2, figsize=(12, 11), gridspec_kw={'wspace': 0.30, 'hspace': 0.30})
# ------------------------------------------------------------------------------ #


# --------------------  Injected vs Recovered Parameters  ---------------------- #
for j, epoch in enumerate(epochs):

    # Select only posteriors available at this visit
    rows = df_fits.xs(epoch, level="EpochNum")
    rows = rows[rows["orbit_df"].notna()]

    # Match the injected parameters to the selected planets
    planet_ids = rows.index
    injected   = planets_df.loc[planet_ids, columns].to_numpy()

    # Compute the 16th, 50th and 84th percentiles for each orbital parameter
    post = np.array([np.percentile(orbit_df[parameters], [16, 50, 84], axis=0) for orbit_df in rows["orbit_df"]])

    n_fitted = (rows["Status"] == "Fitted").sum()
    n_reused = (rows["Status"] == "Extrapolated").sum()
    print(f"Epoch {epoch}: {len(rows)} planets ({n_fitted} new fits, {n_reused} earlier fits retained)")

    for i, parameter in enumerate(parameters):

        ax        = axs[i, j]
        recovered = post[:, 1, i]
        yerr      = np.array([recovered - post[:, 0, i], post[:, 2, i] - recovered])

        # Distinguish new orbit fits from posteriors retained after a nondetection
        for status, label, facecolor in [("Fitted", "Fit at this epoch", "#0072B2"), ("Extrapolated", "Earlier fit retained", "none")]:
            mask = (rows["Status"] == status).to_numpy()
            ax.errorbar(injected[mask, i], recovered[mask], yerr=yerr[:, mask], fmt='o', ms=4, color='#0072B2', mfc=facecolor, elinewidth=0.7, capsize=0, alpha=0.75, label=label)

        # One-to-one relation
        ax.plot(limits[i], limits[i], ls='--', lw=1.5, color='red', label="Injected = Recovered")

        injected_rounded = np.round(injected[:, i], 2)
        post_rounded     = np.round(post[:, :, i], 2)
        inside   = (injected_rounded >= post_rounded[:, 0]) & (injected_rounded <= post_rounded[:, 2])
        n_inside = inside.sum()
        fraction = inside.mean()
        ax.text(0.96, 0.04, f"Within 68% interval:\n{n_inside}/{len(rows)} ({100 * fraction:.1f}%)", transform=ax.transAxes, ha='right', va='bottom', fontsize=12, bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
        print(f"  {parameter}: {n_inside}/{len(rows)} ({100 * fraction:.1f}%) within the 68% interval ")

        ax.set_xlabel(f"Injected {labels[i]}")
        ax.set_ylabel(f"Recovered {labels[i]}")
        ax.set_title(f"{epoch} Epochs ({len(rows)} Planets)")
        ax.set_xlim(limits[i])
        ax.set_ylim(limits[i])
        ax.set_aspect('equal', adjustable='box')
# ------------------------------------------------------------------------------ #


# -----------------------------  Final Formatting  ----------------------------- #
for ax in axs[0]:
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f"{x:g}"))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f"{x:g}"))

for ax in axs[1]:
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.1))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.05))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.1))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.05))

axs[0, 0].legend(loc='upper left', fontsize=10)

plt.savefig(curr_dir / "fig22_Injected_vs_Recovered_Orbits.png", dpi = 300, bbox_inches = 'tight')
# ------------------------------------------------------------------------------ #

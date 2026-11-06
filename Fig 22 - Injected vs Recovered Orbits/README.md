# Figure 22 -- Injected vs Recovered Orbits

This folder reproduces **Figure 22** from Abbas et al. (2026, ApJ). The figure compares injected and recovered semi-major axes and eccentricities at epochs 3 and 8 for the fiducial architecture (IWA = 0.06 arcsec, contrast floor = 1e-10).

The upper panels show semi-major axis on logarithmic axes, and the lower panels show eccentricity. The left column shows epoch 3, and the right column shows epoch 8. Points show posterior medians, error bars show the 16th-84th percentiles, and the dashed red line marks the one-to-one relation.

## Files

- `Injected vs Recovered Orbits.py` -- Script to generate Figure 22
- `fig22_Injected_vs_Recovered_Orbits.png` -- Output figure

## Input data

The script reads the following supplied products from `Data/Part II - Demographics/5. Fiducial Case - IWA - 0.06, Contrast = 1e-10`:

- `5a. Observing Log.csv` -- Injected semi-major axes and eccentricities, matched to the orbital posteriors by `PlanetID`
- `5c. Orbit Fits.pkl` -- Orbital posterior samples and fit status for each planet at each observational epoch

These data products are provided, so the plotting script can be run directly. To generate a new realization, regenerate the observing log with `5a. Adaptive Cadence - Observing Log.py`, then the orbital posteriors with `5c. Orbit Fitting.py`.

## Dependencies

- Python 3.11 recommended
- `numpy`, `pandas`, `matplotlib`, `pathlib`
- The custom built plotting package `PlotStyle`. Installation instructions are in `REQUIREMENTS.md` in the root directory.

## Important note

- **You only need to regenerate the observing log and orbital posteriors if you want a new random realization.**
- Epoch number counts visits, including nondetections. Each panel uses only the posteriors available by that epoch; planets without a posterior are omitted.
- Filled markers show fits performed at the selected epoch. Open markers show earlier fits retained after a nondetection.
- Panel annotations report the fraction of plotted planets whose injected values lie within the recovered 68% intervals after rounding both the injected values and interval endpoints to **2 decimal places** (AU for semi-major axis, dimensionless for eccentricity). These fractions measure inclusion at the rounded precision. Plotted points and error bars retain full precision.

## How to run

From the repo root, run:

```bash
python "Fig 22 - Injected vs Recovered Orbits/Injected vs Recovered Orbits.py"
```

This will regenerate `fig22_Injected_vs_Recovered_Orbits.png`.

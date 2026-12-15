# TOF-SIMS Driver

Read **IONTOF TOF-SIMS** files (`.itm`, `.ita`, `.itax`, `.itmx`), explore spectra and 2D ion images in an interactive Flutter web UI, and compare samples with **PCA** or **Autoencoder + SHAP**.

Available as a Python package (`tof-sims-driver`, import name `tof_sims_driver`) with three CLI commands:

| Command | Purpose |
|---|---|
| `tofsims-load <input_dir> <output_dir>` | Convert IONTOF files into `raw_*` data (spectrum, 2D images, ion events, peaks). |
| `tofsims-serve <processed_dir>` | Start the offline browser app (Flutter UI + REST API). |
| `tofsims-probe <file>` | Dump the internal block tree of an IONTOF file for debugging. |

## Install

Requires Python 3.10+ (tested on Python 3.12 / Linux).

```bash
pip install .              # or pip install -e ".[dev]" for editable + pytest/build
```

Core dependencies (`numpy`, `pandas`, `pyarrow`, `scipy`, `scikit-learn`, `torch`, `matplotlib`, `plotly`, `pySPM`) install automatically. If [cuML](https://docs.rapids.ai/install) is installed, PCA uses the GPU; otherwise it falls back to `scikit-learn` / `numpy`.

## Quick start

```bash
tofsims-load  /path/to/iontof_files  /path/to/processed
tofsims-serve /path/to/processed --port 8765
# Open http://127.0.0.1:8765/
```

Add `--host 0.0.0.0` for LAN access, `--uploads <dir>` to customize upload storage (default `<processed>_uploads`), or `--no-upload` for a read-only server.

### Python library

```python
from tof_sims_driver.store import Store
from tof_sims_driver.pca import compute_pca
from tof_sims_driver.export import results_zip

store = Store("/path/to/processed")
res = compute_pca(
    store,
    ["6PPD_pos3", "6PPD-Q_pos1", "Si_control_pos1"],
    ["6PPD", "6PPD-Q", "ctrl"],
    ncomp=2, normalize="tic", sqrt=True, mode="all", bin_width=1.0,
)
with open("analysis.zip", "wb") as f:
    f.write(results_zip([res], name="my run"))
```

## Browser App (Flutter UI)

1. **Spectra & 2D** — Interactive raw-count spectrum with range slider, 2D total-ion and $m/z$-selection images, drag-box ROI spectrum with **+ ROI to analysis**, and persistent custom peaks (`user_peaks.json`).

   ![Spectra & 2D](docs/screenshots/01_spectra_2d.png)

2. **PCA** — Three sub-tabs (*All-peak PCA*, *Filtered files*, *Selected-peak PCA*) with TIC normalization, $\sqrt{x}$ variance stabilization, NBR/TIC peak filtering, **Learn settings** (grid search with shuffled-label $p_{\text{corr}}$), interactive biplot with 90% confidence ellipses, and one-click JSON session save/load and CSV/PNG ZIP export.

   ![PCA tab](docs/screenshots/04_pca.png)

3. **Autoencoder + SHAP** — Nonlinear (`tanh`) or linear autoencoder latent projection ($z_1, z_2, \dots$) paired with SHAP feature attributions across the same *All-peak*, *Filtered files*, and *Selected-peak* workflows.

   ![Autoencoder + SHAP tab](docs/screenshots/10_autoencoder_shap.png)

4. **Data** — Unified list of reference samples and browser-uploaded `.itm` / `.itax` files (background conversion, batch delete).

   ![Data tab](docs/screenshots/06_data_uploads.png)

5. **Docs** — Built-in plain-language guide covering binning, preprocessing, peak filtering, and interpretation.

   ![Docs tab](docs/screenshots/07_docs.png)

## Recommended PCA Settings

| Parameter | Recommended | Why |
|---|---|---|
| `bin (u)` | `0.25` | Resolves 0.03–0.06 u peaks without merging neighboring species (1 u / 2 u blur trace differences). |
| `NBR >=` | `1` | Keeps peak tops and drops bin shoulders without discarding weak diagnostic ions. |
| `TIC >= (%)` | `0.005` | Retains faint trace markers (0.006–0.017% TIC) while filtering baseline noise. |
| `normalize` + `sqrt` | `total-ion` + `True` | Removes 4–5× total-count differences and compresses dominant matrix peaks (5.1 → 2.8 decades variance spread). |

## Data Flow & Formats

```text
data/ (*.itm, *.ita, *.itax, *.itmx)
  └─▶ tofsims-load ─▶ processed/<sample>/<ext>/
                        ├── raw_spectrum.parquet   (channel, mass, counts)
                        ├── raw_peaks.parquet      (annotated peaks)
                        ├── raw_images.npz         (2D peak & total images)
                        ├── raw_events_ch.npy      (ion-event channel keys)
                        ├── raw_events_pix.npy     (ion-event pixel keys)
                        └── raw_summary.json       (metadata & dimensions)
```

| Format | Support |
|---|---|
| `.itm` | Raw ion-event rebuild, 2D imaging, on-demand ROI slicing. |
| `.ita` | Stored spectrum, 2D images, peak list (`pySPM`). |
| `.itax` | Stored spectrum, mass intervals, depth profiles, camera snapshots (`pySPM`). |
| `.itmx` | Peak list and metadata. |

## Development

```bash
make venv          # create .venv and install editable package + dev deps
make data          # convert ./data -> ./processed
make serve         # start server on 0.0.0.0:8765
make test          # run pytest suite (synthetic data, no instrument files needed)
make dist          # build wheel and sdist in dist/
```

Key modules live in `src/tof_sims_driver/`: `data_load.py`, `data_probe.py`, `store.py`, `pca.py`, `autoencoder.py`, `tune.py`, `figures.py`, `export.py`, `uploads.py`, `server.py`, and `static/flutter_web/`.

## License

Apache License 2.0 — see [LICENSE](LICENSE). Built on [pySPM](https://github.com/scholi/pySPM) (Apache-2.0, Olivier Scholder).

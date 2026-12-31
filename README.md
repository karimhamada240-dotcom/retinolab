# RetinoLab

An experimental OpenCV project that tracks the movement of a light streak and a reflected signal across video frames.

<img src="assets/logo.png" width="96" alt="RetinoLab">

**Research prototype.** The simulation tests the software against a model. It does not establish clinical accuracy. Do not use this project to make medical decisions.

## Start with synthetic video

Use Python 3.11 and PowerShell. This path needs no camera, patient records or recorded footage.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

```powershell
python selftest.py
```

Each row compares the input of a synthetic case to the software estimate. Look for missing estimates as well as differences in the numbers. The script prints results for inspection and has no clinical pass threshold.

## How frames become estimates

```mermaid
flowchart LR
    A[Synthetic frames] --> B[Locate regions]
    B --> C[Track relative motion]
    C --> D[Group sweeps]
    D --> E[Fit model]
```

| Module | What to inspect |
| --- | --- |
| [selftest.py](selftest.py) | Simulated streaks, reflections and known input parameters |
| [analysis.py](analysis.py) | Per-frame measurements and relative motion |
| [optics.py](optics.py) | Sweep estimation and model fitting |

## Desktop tools

Run `python RetinoLab.py` for the standard interface or `python RetinoLab_Advanced.py` for more controls. See the [Arabic guide](README_AR.md) for the interface walkthrough.

Use synthetic inputs for demonstrations. Keep any captures, reports, calibration data and session folders local.

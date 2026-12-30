# RetinoLab

Experimental camera and video analysis using OpenCV. Includes a standard interface, advanced interface, analysis modules and synthetic tests.

## Getting started

Use an isolated Python environment from the project directory.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run `python RetinoLab.py` or `python RetinoLab_Advanced.py`. Run `python selftest.py` for synthetic cases. See README_AR.md for the original Arabic guide.

## Project files

- Start with `RetinoLab.py`.

## Notes

The synthetic test checks software behavior only. No patient recordings are included.

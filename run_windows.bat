@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt
python RetinoLab_Advanced.py
pause

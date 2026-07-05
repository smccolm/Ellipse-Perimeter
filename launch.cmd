@echo off
setlocal
set PYTHONNOUSERSITE=1
cd /d "E:\Ellipse Perimeter Engine"
call conda activate ellipse-perimeter-engine
python app.py
pause

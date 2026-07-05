@echo off
setlocal
cd /d "E:\Ellipse Perimeter Engine"
echo Creating conda environment: ellipse-perimeter-engine
conda create -y -n ellipse-perimeter-engine python=3.11
call conda activate ellipse-perimeter-engine
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
echo.
echo Setup complete.
echo Run launch.cmd to start the app.
pause

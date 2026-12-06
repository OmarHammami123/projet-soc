@echo off
REM Mini-Projet 5 : installe les paquets Python et ouvre le notebook relie a Verilator
cd /d "%~dp0notebook"
if not exist "%~dp0sim\obj_dir\Vfft8.exe" (
  echo Vfft8.exe introuvable : lance d'abord lancer_simulation.bat
  echo Sinon le notebook utilisera le modele Python bit-exact.
  echo.
)
set PY=
where py >nul 2>nul && set PY=py
if "%PY%"=="" where python >nul 2>nul && set PY=python
if "%PY%"=="" (
  echo Python pour Windows introuvable : installe-le depuis python.org en cochant "Add to PATH".
  pause
  exit /b 1
)
echo Installation des paquets Python...
%PY% -m pip install --quiet numpy scikit-learn matplotlib pandas notebook
set JUPYTER_TOKEN=mp5
echo.
echo Notebook : http://localhost:8888/notebooks/MP5_FFT_Classification.ipynb?token=mp5
echo Laisse cette fenetre ouverte pendant l'utilisation du notebook.
%PY% -m notebook --port=8888 --no-browser
pause

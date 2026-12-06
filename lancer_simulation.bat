@echo off
REM Mini-Projet 5 : compile la FFT avec Verilator (MSYS2 UCRT64), lance le test et ouvre les chronogrammes
set MSYSTEM=UCRT64
set CHERE_INVOKING=1
cd /d "%~dp0sim"
if not exist C:\msys64\usr\bin\bash.exe (
  echo MSYS2 introuvable dans C:\msys64
  pause
  exit /b 1
)
C:\msys64\usr\bin\bash.exe -lc "make -f fft8.mk clean && make -f fft8.mk && make -f fft8.mk test && ./obj_dir/Vfft8 demo_in.txt demo_out.txt demo.vcd && (gtkwave demo.vcd demo.gtkw >/dev/null 2>&1 &)"
echo.
echo ===== Simulation terminee : le chronogramme s'ouvre dans GTKWave =====
pause

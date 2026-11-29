@echo off
cd /d "%~dp0"
set MODE=%~1
if "%MODE%"=="" set MODE=full
python -u src\inference\run_inference_v5.py --mode %MODE% %2 %3 %4
pause

@echo off
REM One-command bootstrap for ARISE: install numpy, build the corpus, train a
REM first brain if none exists, then open the chat UI. Re-running is safe — it
REM skips any step that is already done.
cd /d %~dp0
setlocal

echo ============================================================
echo   ARISE  -  your own AI, built from scratch, fully local
echo ============================================================

echo.
echo [1/4] Checking numpy...
python -c "import numpy" 2>nul
if errorlevel 1 (
    echo       installing numpy...
    python -m pip install -r requirements.txt
)

echo.
echo [2/4] Checking training corpus...
if not exist "data\corpus.txt" (
    echo       generating corpus...
    python data\make_corpus.py
) else (
    echo       data\corpus.txt already exists - skipping.
)

echo.
echo [3/4] Checking for a trained brain...
if not exist "models\arise.npz" (
    echo       No checkpoint found. Training a first brain ^(~25 min on CPU^).
    echo       You can stop anytime with Ctrl+C - progress is checkpointed.
    python -m arise.train --steps 1500 --dim 192 --layers 4 --heads 4 --block 96 --batch 24 --minutes 25
) else (
    echo       models\arise.npz already exists - skipping training.
    echo       To keep growing it:  train.bat --resume --minutes 20
)

echo.
echo [4/4] Launching the chat UI...
python -m arise.ui

endlocal

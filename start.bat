@echo off
setlocal
cd /d "%~dp0"

if not exist "server\ml_weights.json" (
  echo Training JalMitra ML models...
  python engine\train_models.py
  if errorlevel 1 exit /b 1
)

if not exist "node_modules\express" (
  echo Installing dependencies...
  call npm install --no-audit --no-fund
  if errorlevel 1 exit /b 1
)

if "%PORT%"=="" set PORT=3000
echo Starting JalMitra (AG-02) server on http://localhost:%PORT% ...
node server\index.js

@echo off
setlocal
set "APPDIR=%~dp0"
if exist "%APPDIR%.venv\Scripts\pythonw.exe" (
  start "" "%APPDIR%.venv\Scripts\pythonw.exe" "%APPDIR%opendub.pyw"
  exit /b
)
if exist "D:\AI\miniconda3\pythonw.exe" (
  start "" "D:\AI\miniconda3\pythonw.exe" "%APPDIR%opendub.pyw"
  exit /b
)
where pythonw >nul 2>nul
if %errorlevel%==0 (
  start "" pythonw "%APPDIR%opendub.pyw"
  exit /b
)
start "" python "%APPDIR%opendub.pyw"

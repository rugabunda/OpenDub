@echo off
setlocal EnableExtensions
set "APPDIR=%~dp0"
set "SCRIPT=%APPDIR%opendub.pyw"
set "PYEXE="
set "PYARGS="
set "RTID="
set "RTPREV="
set "SYSDRIVE=%SystemDrive%"
if "%SYSDRIVE%"=="" set "SYSDRIVE=C:"

if exist "%APPDIR%runtime\active.txt" for /f "usebackq delims=" %%A in ("%APPDIR%runtime\active.txt") do if not defined RTID set "RTID=%%A"
if defined RTID if exist "%APPDIR%runtime\runtimes\%RTID%\python\pythonw.exe" set "PYEXE=%APPDIR%runtime\runtimes\%RTID%\python\pythonw.exe"
if not defined PYEXE if exist "%APPDIR%runtime\previous.txt" for /f "usebackq delims=" %%A in ("%APPDIR%runtime\previous.txt") do if not defined RTPREV set "RTPREV=%%A"
if not defined PYEXE if defined RTPREV if exist "%APPDIR%runtime\runtimes\%RTPREV%\python\pythonw.exe" set "PYEXE=%APPDIR%runtime\runtimes\%RTPREV%\python\pythonw.exe"
if not defined PYEXE if exist "%APPDIR%runtime\python\pythonw.exe" set "PYEXE=%APPDIR%runtime\python\pythonw.exe"
if not defined PYEXE if exist "%APPDIR%.venv\Scripts\pythonw.exe" set "PYEXE=%APPDIR%.venv\Scripts\pythonw.exe"
if not defined PYEXE if defined OPENDUB_PYTHONW if exist "%OPENDUB_PYTHONW%" call :accept_env "%OPENDUB_PYTHONW%"

if not defined PYEXE call :probe_standard

if not defined PYEXE call :find_launcher pyw.exe
if not defined PYEXE call :find_launcher py.exe

if not defined PYEXE call :find_path_pythonw

if not "%OPENDUB_LAUNCHER_DRY_RUN%"=="1" goto launch
echo LAUNCHER_DRY_RUN pythonw="%PYEXE%" args="%PYARGS%" script="%SCRIPT%"
if defined PYEXE exit /b 0
exit /b 2

:launch
if not defined PYEXE goto nopython
start "" "%PYEXE%" %PYARGS% "%SCRIPT%"
exit /b 0

:accept_env
set "CAND=%~1"
echo %CAND% | findstr /i /c:"WindowsApps" >nul
if errorlevel 1 set "PYEXE=%CAND%"
exit /b 0

:probe_standard
for %%V in (312 313 314 311) do (
  if not defined PYEXE if exist "%LOCALAPPDATA%\Programs\Python\Python%%V\pythonw.exe" set "PYEXE=%LOCALAPPDATA%\Programs\Python\Python%%V\pythonw.exe"
  if not defined PYEXE if exist "%LOCALAPPDATA%\Programs\Python\Python%%V-64\pythonw.exe" set "PYEXE=%LOCALAPPDATA%\Programs\Python\Python%%V-64\pythonw.exe"
  if not defined PYEXE if exist "%SYSDRIVE%\Python%%V\pythonw.exe" set "PYEXE=%SYSDRIVE%\Python%%V\pythonw.exe"
  if not defined PYEXE if exist "%SYSDRIVE%\Python%%V-64\pythonw.exe" set "PYEXE=%SYSDRIVE%\Python%%V-64\pythonw.exe"
  if not defined PYEXE if exist "%ProgramFiles%\Python%%V\pythonw.exe" set "PYEXE=%ProgramFiles%\Python%%V\pythonw.exe"
  if not defined PYEXE if exist "%ProgramFiles%\Python%%V-64\pythonw.exe" set "PYEXE=%ProgramFiles%\Python%%V-64\pythonw.exe"
  if not defined PYEXE if exist "%ProgramFiles%\Python\Python%%V\pythonw.exe" set "PYEXE=%ProgramFiles%\Python\Python%%V\pythonw.exe"
)
if not defined PYEXE for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do if not defined PYEXE if exist "%%~fD\pythonw.exe" set "PYEXE=%%~fD\pythonw.exe"
if not defined PYEXE for /d %%D in ("%ProgramFiles%\Python3*") do if not defined PYEXE if exist "%%~fD\pythonw.exe" set "PYEXE=%%~fD\pythonw.exe"
if not defined PYEXE for /d %%D in ("%SYSDRIVE%\Python3*") do if not defined PYEXE if exist "%%~fD\pythonw.exe" set "PYEXE=%%~fD\pythonw.exe"
exit /b 0

:find_launcher
if defined PYEXE exit /b 0
if exist "%SystemRoot%\%~1" (
  set "PYEXE=%SystemRoot%\%~1"
  set "PYARGS=-3.12"
  exit /b 0
)
if exist "%LOCALAPPDATA%\Programs\Python\Launcher\%~1" (
  set "PYEXE=%LOCALAPPDATA%\Programs\Python\Launcher\%~1"
  set "PYARGS=-3.12"
  exit /b 0
)
for /f "delims=" %%I in ('where %~1 2^>nul') do if not defined PYEXE (
  echo %%I | findstr /i /c:"WindowsApps" >nul
  if errorlevel 1 (
    set "PYEXE=%%~fI"
    set "PYARGS=-3.12"
  )
)
exit /b 0

:find_path_pythonw
if defined PYEXE exit /b 0
for /f "delims=" %%I in ('where pythonw.exe 2^>nul') do if not defined PYEXE (
  echo %%I | findstr /i /c:"WindowsApps" >nul
  if errorlevel 1 set "PYEXE=%%~fI"
)
exit /b 0

:nopython
echo OpenDub needs 64-bit Python 3.12 with Tk, but no usable Python was found.
echo Install it from https://www.python.org/downloads/windows/ (64-bit, optionally "Add python.exe to PATH"),
echo then double-click OpenDub.cmd again. Or create a local environment:
echo.
echo   py -3.12 -m venv "%APPDIR%.venv"
echo   "%APPDIR%.venv\Scripts\python.exe" -m pip install -r "%APPDIR%requirements.txt"
echo.
pause
exit /b 1

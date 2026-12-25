@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "ENVROOT=D:\conda\envs\unet"
set "PATH=%ENVROOT%\Library\bin;%ENVROOT%;%PATH%"
if not exist "%ENVROOT%\python.exe" (
    echo Please activate the unet environment and run python train.py
    pause
    exit /b 1
)
"%ENVROOT%\python.exe" -u train.py %*
set "EXITCODE=%ERRORLEVEL%"
pause
exit /b %EXITCODE%

@echo off
rem Starts faceswapper on an NVIDIA card. Works by double-click or from any folder.
cd /d "%~dp0"
venv\Scripts\python run.py --execution-provider cuda
rem Keep the window open on an error, so it can be read.
if %errorlevel% neq 0 pause

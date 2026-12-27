@echo off
title Sign Language Recognition - Live Demo
cd /d "%~dp0"
echo ============================================================
echo     SIGN LANGUAGE RECOGNITION - REAL-TIME DEMO
echo ============================================================
echo.
echo Starting... please wait for the camera window to open.
echo.
python webcam.py
echo.
echo Application closed.
pause

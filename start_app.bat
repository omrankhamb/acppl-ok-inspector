@echo off
title Jaguar Land Rover — Hybrid Vision Quality Inspection Server
echo Starting Jaguar AOI Web Application on http://127.0.0.1:8000 ...
cd /d "%~dp0"
start "" "http://127.0.0.1:8000"
python -B api_server.py
pause
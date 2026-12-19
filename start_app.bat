@echo off
title Jaguar Land Rover — Vision Quality Inspection Server
echo Starting Jaguar AOI Web Application on http://127.0.0.1:8000 ...
cd /d C:\jaguar
start "" "http://127.0.0.1:8000"
python -B api_server.py
pause

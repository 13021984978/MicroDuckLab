@echo off
chcp 65001 >nul
title Microduck Lab - start 8788
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\start-lab.ps1"

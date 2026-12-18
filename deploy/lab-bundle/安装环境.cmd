@echo off
chcp 65001 >nul
title Microduck Lab - install env (once)
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\install-env.ps1"

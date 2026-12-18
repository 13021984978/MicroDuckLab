@echo off
chcp 65001 >nul
title Microduck Lab - stop 8788
cd /d "%~dp0"
powershell -NoProfile -Command "$c=Get-NetTCPConnection -LocalPort 8788 -State Listen -ErrorAction SilentlyContinue; if ($c) { $c | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }; '8788 stopped' } else { 'nothing listening on 8788' }"
pause

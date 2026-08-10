@echo off
cd /d %~dp0
python -m arise.train %*

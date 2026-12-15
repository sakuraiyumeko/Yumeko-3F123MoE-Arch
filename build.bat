@echo off
cd /d "%~dp0"
g++ -O3 -march=native -ffast-math -std=c++17 main.cpp -o main.exe -limm32
if errorlevel 1 (
    echo BUILD FAILED
    pause
) else (
    echo BUILD OK: main.exe
)

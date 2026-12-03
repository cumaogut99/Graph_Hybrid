@echo off
REM ==========================================================================
REM  TimeGraphApp - Python 3.8 ile tek dosya EXE derleme
REM
REM  Cift tiklayin. Ilk calistirmada proje klasorunde .venv38 sanal ortami
REM  olusturulur ve paketler kurulur (internet gerekir); sonraki calistirmalar
REM  daha hizlidir. Sonuc: dist\TimeGraphApp.exe
REM
REM  Python 3.8 su sirayla aranir: PYTHON38 ortam degiskeni (python.exe yolu),
REM  "py -3.8", standart kurulum klasorleri.
REM ==========================================================================
setlocal
cd /d "%~dp0"
title TimeGraphApp - Python 3.8 ile EXE derleme

REM pip requirements.txt dosyasini UTF-8 okusun (Turkce Windows: cp1254)
set "PYTHONUTF8=1"
set "VENV=.venv38"
set "PY38="

if defined PYTHON38 if exist "%PYTHON38%" set "PY38="%PYTHON38%""
if not defined PY38 (
    py -3.8 -c "import sys" >nul 2>&1 && set "PY38=py -3.8"
)
if not defined PY38 if exist "%LocalAppData%\Programs\Python\Python38\python.exe" set "PY38="%LocalAppData%\Programs\Python\Python38\python.exe""
if not defined PY38 if exist "%ProgramFiles%\Python38\python.exe" set "PY38="%ProgramFiles%\Python38\python.exe""
if not defined PY38 if exist "C:\Python38\python.exe" set "PY38="C:\Python38\python.exe""
if not defined PY38 (
    echo.
    echo [HATA] Python 3.8 bulunamadi.
    echo Python 3.8 kurun: https://www.python.org/downloads/release/python-3810/
    echo ya da PYTHON38 ortam degiskenine python.exe yolunu yazin.
    goto :fail
)

echo [1/4] Python 3.8: %PY38%
%PY38% -c "import sys; assert sys.version_info[:2] == (3, 8), sys.version" || (
    echo [HATA] Bulunan Python 3.8 degil.
    goto :fail
)

if not exist "%VENV%\Scripts\python.exe" (
    echo [2/4] Sanal ortam olusturuluyor: %VENV%
    %PY38% -m venv "%VENV%" || goto :fail
) else (
    echo [2/4] Sanal ortam mevcut: %VENV%
)
set "VPY=%VENV%\Scripts\python.exe"

echo [3/4] Paketler kuruluyor / guncelleniyor...
"%VPY%" -m pip install --disable-pip-version-check --upgrade pip || goto :fail
"%VPY%" -m pip install --disable-pip-version-check -r requirements.txt || goto :fail

REM Eski islemciler (AVX2 yok: Pentium, Celeron) icin polars-lts-cpu
"%VPY%" tools\fetch_polars_compat.py
if errorlevel 1 (
    echo [UYARI] polars-lts-cpu indirilemedi: EXE AVX2 olmayan islemcilerde calismayabilir.
)

echo [4/4] EXE derleniyor (birkac dakika surebilir)...
"%VPY%" -m PyInstaller --noconfirm --clean time_graph_app.spec || goto :fail

if not exist "dist\TimeGraphApp.exe" (
    echo [HATA] dist\TimeGraphApp.exe olusmadi.
    goto :fail
)
echo.
echo Tamamlandi: %CD%\dist\TimeGraphApp.exe
echo.
pause
exit /b 0

:fail
echo.
echo Derleme BASARISIZ. Yukaridaki mesajlara bakin.
echo.
pause
exit /b 1

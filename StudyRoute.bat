@echo off
cd /d "%~dp0"
if not exist ".env" echo [UYARI] .env bulunamadi - API anahtarlari bu klasordeki .env dosyasinda olmali.
".venv\Scripts\python.exe" -m streamlit run app.py
pause
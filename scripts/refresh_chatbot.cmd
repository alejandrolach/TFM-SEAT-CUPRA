@echo off
REM ====================================================================
REM refresh_chatbot.cmd - wrapper para la tarea programada de Windows.
REM Sincroniza el gold de S3 y reconstruye el indice FAISS SOLO si el
REM gold cambio (--if-changed). Pensado para ejecutarse cada lunes tras
REM el cron cloud (scraper -> silver -> gold).
REM
REM Requisitos en el momento de ejecucion:
REM   - Sesion de usuario iniciada (el daemon de Ollama corre en ella).
REM   - Credenciales AWS en %USERPROFILE%\.aws (perfil default).
REM
REM Log: logs\refresh_chatbot.log (rolling).
REM ====================================================================
setlocal
cd /d D:\TFM\TFM
if not exist logs mkdir logs
set PYTHONIOENCODING=utf-8

echo. >> logs\refresh_chatbot.log
echo ============ %DATE% %TIME% ============ >> logs\refresh_chatbot.log
venv\Scripts\python.exe -u -W ignore -m scripts.refresh_chatbot --no-verify-ssl >> logs\refresh_chatbot.log 2>&1
echo [exit code %ERRORLEVEL%] >> logs\refresh_chatbot.log
endlocal

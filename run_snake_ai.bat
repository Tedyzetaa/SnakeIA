@echo off
echo Ativando ambiente conda...
call conda activate snake-ai

echo Executando Snake AI...
python main.py

echo.
echo Pressione qualquer tecla para sair...
pause >nul
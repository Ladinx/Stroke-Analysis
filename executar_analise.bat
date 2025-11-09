@echo off
echo ============================================================
echo   ANALISE DE FATORES DE RISCO PARA AVC
echo ============================================================
echo.

REM Verificar se o ambiente virtual existe
if not exist "venv\Scripts\activate.bat" (
    echo [ERRO] Ambiente virtual nao encontrado!
    echo.
    echo Criando ambiente virtual...
    python -m venv venv
    echo.
    echo Instalando dependencias...
    call venv\Scripts\activate.bat
    pip install -r requirements.txt
    echo.
)

REM Ativar ambiente virtual e executar script
echo Ativando ambiente virtual...
call venv\Scripts\activate.bat

echo.
echo Executando analise...
echo.
python stroke_analysis.py

echo.
echo ============================================================
echo   ANALISE CONCLUIDA!
echo ============================================================
echo.
echo Pressione qualquer tecla para sair...
pause >nul


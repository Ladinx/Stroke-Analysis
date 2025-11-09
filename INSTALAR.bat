@echo off
echo ============================================================
echo   INSTALACAO DO AMBIENTE DE ANALISE
echo ============================================================
echo.

echo Criando ambiente virtual...
python -m venv venv

echo.
echo Ativando ambiente virtual...
call venv\Scripts\activate.bat

echo.
echo Instalando dependencias...
pip install -r requirements.txt

echo.
echo ============================================================
echo   INSTALACAO CONCLUIDA!
echo ============================================================
echo.
echo Agora voce pode executar a analise usando:
echo   - executar_analise.bat (duplo clique)
echo   - Ou: python stroke_analysis.py
echo.
echo Pressione qualquer tecla para sair...
pause >nul


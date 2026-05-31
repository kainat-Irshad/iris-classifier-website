@echo off
echo ========================================
echo Iris Classification AI - Starting...
echo ========================================
echo.
echo Installing requirements...
pip install -r requirements.txt
echo.
echo Starting Streamlit app...
streamlit run app.py
pause
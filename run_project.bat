@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3.12 -m venv .venv || goto :fail
call .venv\Scripts\activate.bat || goto :fail
python -m pip install -q -r requirements.txt || goto :fail
python scripts\make_synthetic_data.py || goto :fail
python scripts\validate_data.py || goto :fail
python scripts\run_eda.py || goto :fail
python scripts\train_model.py || goto :fail
python scripts\evaluate_model.py || goto :fail
python scripts\generate_predictions.py || goto :fail
python -m pytest -q --basetemp=.pytest_tmp || goto :fail
streamlit run app\app.py
exit /b %errorlevel%
:fail
echo A step failed. See the message above.
pause
exit /b 1

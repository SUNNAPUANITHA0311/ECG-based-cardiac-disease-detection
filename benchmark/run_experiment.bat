@echo off
setlocal

REM Activate the project's virtual environment
call ..\.venv_ecg\Scripts\activate.bat

REM Install exact dependencies for the benchmark
pip install -r "%~dp0requirements.txt"

REM Ensure train/val/test split files exist – the script will copy from dataset/ if CSV is missing
python -m benchmark.data_split

REM Run centralized baseline training
python "%~dp0run_centralized.py"

REM Run federated training with three simulated clients
python "%~dp0run_federated_three_clients.py"

REM (Optional) Run hyper‑parameter sweep with Optuna
python "%~dp0sweep_optuna.py"

REM Evaluate test‑set performance and generate metrics JSON
python "%~dp0evaluate.py"

REM Create visualisations (confusion matrix, ROC curves, Grad‑CAM)
python "%~dp0visualize.py"

echo All benchmark steps have completed successfully.
exit /b 0

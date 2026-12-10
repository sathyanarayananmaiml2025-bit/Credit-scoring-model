# VS Code: Installation and Execution Steps

## 1. Install the tools
1. **Python 3.9+** - https://www.python.org/downloads/ . On Windows, tick **"Add Python to PATH"** in the installer.
2. **VS Code** - https://code.visualstudio.com/
3. **Git** - https://git-scm.com/downloads
4. In VS Code, open Extensions (`Ctrl+Shift+X`) and install **Python** (by Microsoft).

Check in a terminal: `python --version` (on macOS/Linux use `python3`).

## 2. Open the project
1. Unzip `credit-scoring-model.zip`.
2. VS Code: **File > Open Folder...** and choose the `credit-scoring-model` folder.
3. Open the terminal: **Terminal > New Terminal** (`` Ctrl+` ``).

## 3. Create a virtual environment
```bash
python -m venv .venv
```
Activate it:
- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- Windows (cmd): `.venv\Scripts\activate.bat`
- macOS / Linux: `source .venv/bin/activate`

> PowerShell blocked the script? Run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

Select the interpreter: `Ctrl+Shift+P` > **Python: Select Interpreter** > choose the one inside `.venv`.

## 4. Install dependencies
```bash
pip install -r requirements.txt
```

## 5. Add the dataset
Place `credit_risk_dataset.csv` in `data/` (see README), or run `python -m src.data_generator`.

## 6. Train the models
```bash
python run_all.py
```
You should see a comparison table and "All done".

## 7. Run the app
```bash
streamlit run app.py
```
Your browser opens http://localhost:8501. Stop the server with `Ctrl+C` in the terminal.

## 8. Run the tests (optional)
```bash
python -m unittest discover -s tests -v
```

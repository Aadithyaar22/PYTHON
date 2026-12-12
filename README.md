# Flask model prediction app

A Flask application that loads a saved machine-learning model and displays a prediction from a web form. It passes age, income and gender values to the model in that order.

## Run locally

```bash
git clone https://github.com/Aadithyaar22/PYTHON.git
cd PYTHON
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open the local address printed by Flask. Keep `model.pkl` in the project root. The app uses Flask’s development server with debug mode enabled and is intended for local experimentation.

## How it works

`app.py` loads `model.pkl`, renders `templates/index.html`, and sends submitted values to the model’s `predict` method. The code also attempts to locate an estimator inside a saved dictionary.

## Project files

- `app.py`: Flask routes and prediction logic
- `templates/`: web interface
- `model.pkl`: serialized model artifact
- `requirements.txt`: Python dependencies

## Limitations

The training data, target definition, training process and evaluation results are not documented here, so the output and model quality should not be assumed. Dependency versions are unpinned, and loading the model may require the versions used when it was saved. Only load pickle files from trusted sources.

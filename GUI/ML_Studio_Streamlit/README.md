# ML Studio — Streamlit app

Three projects in one app: Insurance cost (regression), SMS spam (NLP), Fruit recognition (HOG + LogReg, Color Histogram + K-Means).

## Structure
```
app.py
requirements.txt
.streamlit/config.toml     # dark theme
models/                    # the 4 .pkl files
tools/build_insurance.py   # rebuilds Insurance_Prediction.pkl from insurance.csv
```

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Push this folder to a GitHub repo (keep `models/` and `.streamlit/`).
2. share.streamlit.io -> New app -> pick the repo -> Main file: `app.py` -> Deploy.

## Important notes
* Versions are unpinned so it installs on any recent Python (3.10 - 3.14). The .pkl files were saved with scikit-learn 1.6.1; newer versions load them fine (you may see a harmless version warning).
* In the Insurance notebook the last cell saved only the model NAME:
  `joblib.dump(best_model_name, ...)`. The included `models/Insurance_Prediction.pkl` is a rebuilt
  full package (same steps, seed 42). To save it properly from the notebook, use:

```python
joblib.dump({
    "model": lr_poly, "poly": poly, "scaler": scaler, "encoder": encoder,
    "num_cols": num_cols, "cat_cols": cat_cols,
    "metrics": {"MAE": test_mae_poly, "RMSE": test_rmse_poly, "R2": test_r2_poly},
    "model_name": best_model_name,
}, "Insurance_Prediction.pkl")
```

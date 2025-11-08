# app/main.py

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from app.utils import fetch_stock_data
from app.models import TabularModels, LSTMModel, SARIMAModel, evaluate, evaluate_sarima

app = FastAPI()
templates = Jinja2Templates(directory='templates')
app.mount('/static', StaticFiles(directory='static'), name='static')


class TrainRequest(BaseModel):
    ticker: str
    start_date: str
    end_date: str
    seq_len: int = 60


def create_sequences(data, seq_len):
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i - seq_len:i])
        y.append(data[i])
    return np.array(X), np.array(y)


@app.get('/', response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse('index.html', {'request': request})


@app.post('/train')
async def train_endpoint(payload: TrainRequest):
    # Fetch data
    df = fetch_stock_data(payload.ticker, payload.start_date, payload.end_date)
    if df.empty:
        return JSONResponse({'error': f'No valid data for {payload.ticker} in the given date range.'}, status_code=400)

    # Fill NaNs in indicators
    indicator_cols = ['SMA_10','SMA_20','EMA_10','EMA_20','RSI','MACD','MACD_signal']
    df[indicator_cols] = df[indicator_cols].bfill().ffill()

    features = ['Close'] + indicator_cols
    scaled_features = MinMaxScaler().fit_transform(df[features])

    seq_len = int(payload.seq_len)
    X_all_tab, y_all_tab = [], []

    for i in range(seq_len, len(scaled_features)):
        X_all_tab.append(scaled_features[i-seq_len:i].flatten())
        y_all_tab.append(scaled_features[i, 0])  # target = Close

    X_all_tab = np.array(X_all_tab)
    y_all_tab = np.array(y_all_tab)

    if len(y_all_tab) == 0:
        return JSONResponse({'error': 'Not enough data after applying seq_len. Increase date range or reduce seq_len.'}, status_code=400)

    # Train/test split (on windowed samples)
    split_idx = int(len(X_all_tab) * 0.8)
    X_train_tab, X_test_tab = X_all_tab[:split_idx], X_all_tab[split_idx:]
    y_train_tab, y_test_tab = y_all_tab[:split_idx], y_all_tab[split_idx:]

    # Train Tabular Models
    tab_models = TabularModels()
    tab_models.train(X_train_tab, y_train_tab)
    tab_preds = tab_models.predict(X_test_tab)

    # Train LSTM (Close only)
    close_scaled = scaled_features[:, 0].reshape(-1,1)
    X_lstm, y_lstm = create_sequences(close_scaled, seq_len)
    X_train_lstm, X_test_lstm = X_lstm[:split_idx], X_lstm[split_idx:]
    y_train_lstm, y_test_lstm = y_lstm[:split_idx], y_lstm[split_idx:]

    lstm = LSTMModel(seq_len=seq_len, feature_dim=1)
    lstm.train(X_train_lstm, y_train_lstm, X_val=X_test_lstm, y_val=y_test_lstm, epochs=30)
    lstm_preds = lstm.predict(X_test_lstm)

    # Inverse scaling function (for CLOSE only)
    scaler_close = MinMaxScaler()
    scaler_close.fit(df['Close'].values.reshape(-1,1))
    def inv_scale(arr): return scaler_close.inverse_transform(arr.reshape(-1,1)).ravel()

    y_test_un = inv_scale(y_test_tab)
    rf_un = inv_scale(tab_preds['rf'])
    xgb_un = inv_scale(tab_preds['xgb'])
    lstm_un = inv_scale(lstm_preds)

    # ---- SARIMA (fit on UNscaled Close) ----
    # Align SARIMA train/test to the same *target* indices used by tabular/LSTM
    # Windowing starts at 'seq_len', so the first y corresponds to df.index[seq_len]
    close_values = df['Close'].values
    start_idx = seq_len
    train_end_idx = start_idx + split_idx - 1
    test_start_idx = train_end_idx + 1
    steps_test = len(y_test_un)

    sarima = SARIMAModel(order=(1,1,1), seasonal_order=(1,1,1,5))  # weekly-ish seasonality on business days
    sarima.train(close_values[:train_end_idx+1])
    sarima_preds_un = sarima.forecast(steps=steps_test)

    # ---- Evaluation ----
    # Tree/LSTM: common regression metrics
    metrics = {
        'rf': evaluate(y_test_un, rf_un),
        'xgb': evaluate(y_test_un, xgb_un),
        'lstm': evaluate(y_test_un, lstm_un),
        # SARIMA: include MASE & sMAPE, plus RMSE/R2 for comparability
        'sarima': evaluate_sarima(
            y_true=y_test_un,
            y_pred=sarima_preds_un,
            insample=y_test_un if len(y_test_un) > 1 else y_test_un  # placeholder; MASE uses naive scale below
        )
    }
    # Fix MASE baseline to in-sample naive from *training* part (non-windowed close)
    # MASE denominator: mean(|Y_t - Y_{t-1}|) on training series
    train_series_for_mase = close_values[:train_end_idx+1]
    if len(train_series_for_mase) >= 2:
        denom = np.mean(np.abs(np.diff(train_series_for_mase)))
        if denom == 0:
            denom = 1e-8
        mase_val = np.mean(np.abs(y_test_un - sarima_preds_un)) / denom
        metrics['sarima']['mase'] = float(mase_val)

    # Next-day prediction (all models)
    last_seq_tab = scaled_features[-seq_len:].flatten().reshape(1, -1)
    last_seq_lstm = close_scaled[-seq_len:].reshape(1, seq_len, 1)

    next_preds = {
        'rf': float(inv_scale(tab_models.rf.predict(last_seq_tab))[0]),
        'xgb': float(inv_scale(tab_models.xgb.predict(last_seq_tab))[0]),
        'lstm': float(inv_scale(lstm.predict(last_seq_lstm))[0]),
        # SARIMA next step: refit on full close and forecast 1
        'sarima': float(SARIMAModel(order=(1,1,1), seasonal_order=(1,1,1,5)).fit_and_forecast_one(close_values))
    }

    # Latest percentage error (for most recent labeled day in test set)
    # If test set is non-empty, compare the *last* predicted vs true for that day
    latest_error_pct = {}
    if len(y_test_un) > 0:
        last_true = y_test_un[-1]
        def pct_err(pred, true):
            if true == 0:
                return None
            return float(abs(pred - true) / abs(true) * 100.0)
        latest_error_pct = {
            'rf': pct_err(rf_un[-1], last_true),
            'xgb': pct_err(xgb_un[-1], last_true),
            'lstm': pct_err(lstm_un[-1], last_true),
            'sarima': pct_err(sarima_preds_un[-1], last_true)
        }

    # Prepare plotting data
    test_dates = df.index[seq_len + split_idx : seq_len + split_idx + len(y_test_un)]
    plot_data = {
        'dates': [d.strftime('%Y-%m-%d') for d in test_dates],
        'true': y_test_un.tolist(),
        'rf': rf_un.tolist(),
        'xgb': xgb_un.tolist(),
        'lstm': lstm_un.tolist(),
        'sarima': sarima_preds_un.tolist(),
        'candle': {
            'dates': [d.strftime('%Y-%m-%d') for d in df.index],
            'open': df['Open'].tolist(),
            'high': df['High'].tolist(),
            'low': df['Low'].tolist(),
            'close': df['Close'].tolist()
        }
    }

    return JSONResponse({
        'metrics': metrics,
        'next_day_prediction': next_preds,
        'latest_error_pct': latest_error_pct,  # may contain nulls (None) if not computable
        'plot': plot_data
    })

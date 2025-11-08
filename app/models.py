# app/models.py

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from statsmodels.tsa.statespace.sarimax import SARIMAX


# ----- Common regression metrics (tree + neural) -----
def evaluate(y_true, y_pred):
    """
    Standard regression metrics for RF/XGB/LSTM.
    Returns MAE, RMSE, R2, MAPE (%).
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1e-8, y_true))) * 100
    return {
        'mae': float(mae),
        'rmse': float(rmse),
        'r2': float(r2),
        'mape': float(mape),
    }


# ----- SARIMA-specific metrics -----
def smape(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred))
    denom = np.where(denom == 0, 1e-8, denom)
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom) * 100.0)

def mase(y_true, y_pred, insample):
    """
    Mean Absolute Scaled Error:
    scale = mean(|Y_t - Y_{t-1}|) computed on insample (training) series.
    """
    if len(insample) < 2:
        return None
    scale = np.mean(np.abs(np.diff(insample)))
    if scale == 0:
        scale = 1e-8
    return float(np.mean(np.abs(y_true - y_pred)) / scale)

def evaluate_sarima(y_true, y_pred, insample):
    """
    SARIMA evaluation emphasizes scale-invariant forecasting metrics.
    Also returns RMSE/R2 for cross-model comparison.
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    return {
        'mae': float(mae),
        'rmse': float(rmse),
        'r2': float(r2),
        'smape': smape(y_true, y_pred),
        'mase': mase(y_true, y_pred, insample)
    }


class TabularModels:
    def __init__(self, random_state=42):
        self.rf = RandomForestRegressor(n_estimators=200, random_state=random_state)
        self.xgb = XGBRegressor(n_estimators=200, objective='reg:squarederror', random_state=random_state)

    def train(self, X_train, y_train):
        self.rf.fit(X_train, y_train.ravel())
        self.xgb.fit(X_train, y_train.ravel())

    def predict(self, X):
        return {
            'rf': self.rf.predict(X),
            'xgb': self.xgb.predict(X)
        }


class LSTMModel:
    def __init__(self, seq_len=60, feature_dim=1):
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        self.model = None

    def build(self):
        model = Sequential()
        model.add(LSTM(64, input_shape=(self.seq_len, self.feature_dim), return_sequences=True))
        model.add(Dropout(0.2))
        model.add(LSTM(32, return_sequences=False))
        model.add(Dropout(0.2))
        model.add(Dense(1))
        model.compile(optimizer='adam', loss='mse')
        self.model = model
        return model

    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=30, batch_size=32):
        if self.model is None:
            self.build()
        callbacks = [EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)] if X_val is not None else []
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs, batch_size=batch_size,
            validation_data=(X_val, y_val) if X_val is not None else None,
            callbacks=callbacks, verbose=0
        )
        return history

    def predict(self, X):
        return self.model.predict(X, verbose=0).ravel()


class SARIMAModel:
    """
    Lightweight SARIMA wrapper using statsmodels.
    Defaults are conservative for daily equities;
    consider tuning order/seasonal_order for your asset.
    """
    def __init__(self, order=(1,1,1), seasonal_order=(1,1,1,5)):
        self.order = order
        self.seasonal_order = seasonal_order
        self.model = None
        self.result = None

    def train(self, train_series):
        # train_series: 1D array-like of close prices
        self.model = SARIMAX(
            endog=np.asarray(train_series, dtype=float),
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        self.result = self.model.fit(disp=False)
        return self

    def forecast(self, steps=1):
        if self.result is None:
            raise RuntimeError("SARIMAModel not trained. Call train() first.")
        fc = self.result.forecast(steps=steps)
        return np.asarray(fc, dtype=float).ravel()

    def fit_and_forecast_one(self, full_series):
        """
        Convenience: fit on full series, forecast next step.
        """
        self.train(full_series)
        return float(self.forecast(1)[0])

# app/utils.py

import pandas as pd
import yfinance as yf
import numpy as np


def fetch_stock_data(ticker, start_date, end_date):
    """
    Fetch stock data and compute technical indicators.
    Preserves rows for training by backfilling indicator NaNs.
    """
    # Download raw OHLCV data
    df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=False)

    if df.empty:
        print(f"[WARN] No data returned for {ticker}")
        return pd.DataFrame()

    # Drop MultiIndex if exists
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    print(f"[INFO] Raw data rows: {len(df)}")

    # --- Technical indicators ---
    df['SMA_10'] = df['Close'].rolling(window=10).mean()
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['EMA_10'] = df['Close'].ewm(span=10, adjust=False).mean()
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()

    # RSI (14)
    delta = df['Close'].diff()
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    avg_gain = pd.Series(gain, index=df.index).rolling(14).mean()
    avg_loss = pd.Series(loss, index=df.index).rolling(14).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    df['RSI'] = 100 - (100 / (1 + rs))

    # MACD (12,26,9)
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

    # --- Preserve rows for training ---
    df = df[df['Close'].notna()]

    indicator_cols = ['SMA_10','SMA_20','EMA_10','EMA_20','RSI','MACD','MACD_signal']
    df[indicator_cols] = df[indicator_cols].bfill()

    print(f"[INFO] Rows after indicator backfill: {len(df)}")

    if len(df) < 50:
        print(f"[WARN] Not enough data after processing for {ticker}")
        return pd.DataFrame()

    return df

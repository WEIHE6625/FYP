import pandas as pd
import numpy as np

class FeatureEngineer:
    def __init__(self, rsi_window=14, macd_fast=12, macd_slow=26, macd_sig=9, bb_window=20, bb_std=2, ema_short=52, ema_long=208):
        self.rsi_window = rsi_window
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_sig = macd_sig
        self.bb_window = bb_window
        self.bb_std = bb_std
        self.ema_short = ema_short
        self.ema_long = ema_long

    def process_data(self, df):
        print("Processing advanced ML features...")
        
        # Ensure 'Open Time' is the index if it isn't already
        if 'Open Time' in df.columns:
            df.set_index('Open Time', inplace=True)
        
        # Patch any missing 5-minute candles
        df.ffill(inplace=True)

        # Base Price Action
        df = self._add_log_returns(df)
        
        # Momentum & Oscillators
        df = self._add_rsi(df)
        df = self._add_macd(df)
        
        # Volatility
        df = self._add_bollinger_bands(df)
        
        # Trend Crossovers
        df = self._add_emas(df)

        df = self._filter_data(df)

        # Remove empty rows caused by the maximum lookback window (MACD slow = 26)
        df.dropna(inplace=True)
        return df
    
    def _filter_data(self, df):
        useful_columns = [
            'Close', 'Log_Return', 'Vol_Log_Return', 'RSI_14', 
            'MACD_Hist', 'BB_PctB', 'BB_Width', 'Dist_EMA_Short', 'Dist_EMA_Long'
        ]
        return df[useful_columns]

    def _add_log_returns(self, df):
        """Standardizes price movements to be stationary."""
        df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
        safe_volume = df['Volume'].replace(0, 1e-8)
        df['Vol_Log_Return'] = np.log(safe_volume / safe_volume.shift(1))
        
        return df

    def _add_rsi(self, df):
        """Calculates RSI (14). Naturally bounded between 0-100, excellent for ML."""
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=self.rsi_window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_window).mean()
        
        rs = gain / loss
        df[f'RSI_{self.rsi_window}'] = 100 - (100 / (1 + rs))
        return df

    def _add_macd(self, df):
        """Calculates MACD (12, 26, 9) and outputs the Histogram as the primary ML feature."""
        ema_fast = df['Close'].ewm(span=self.macd_fast, adjust=False).mean()
        ema_slow = df['Close'].ewm(span=self.macd_slow, adjust=False).mean()
        
        df['MACD_Line'] = ema_fast - ema_slow
        df['MACD_Signal'] = df['MACD_Line'].ewm(span=self.macd_sig, adjust=False).mean()
        
        # The Histogram is the most critical feature here as it shows momentum acceleration
        df['MACD_Hist'] = df['MACD_Line'] - df['MACD_Signal']
        return df

    def _add_bollinger_bands(self, df):
        """Calculates BB (20, 2) and derives %B and Bandwidth for volatility modeling."""
        sma = df['Close'].rolling(window=self.bb_window).mean()
        std = df['Close'].rolling(window=self.bb_window).std()
        
        df['BB_Upper'] = sma + (std * self.bb_std)
        df['BB_Lower'] = sma - (std * self.bb_std)
        
        # ML Feature 1: Bollinger %B (Shows where price is in relation to the bands. >1 is breakout)
        df['BB_PctB'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
        
        # ML Feature 2: Bandwidth (Measures market volatility/squeeze)
        df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / sma
        return df

    def _add_emas(self, df):
        """Calculates fast and slow EMAs and normalizes their distance from the close."""
        df[f'EMA_{self.ema_short}'] = df['Close'].ewm(span=self.ema_short, adjust=False).mean()
        df[f'EMA_{self.ema_long}'] = df['Close'].ewm(span=self.ema_long, adjust=False).mean()
        
        # ML Feature: Distance from EMA (Stationary feature rather than absolute price)
        df['Dist_EMA_Short'] = (df['Close'] - df[f'EMA_{self.ema_short}']) / df[f'EMA_{self.ema_short}']
        df['Dist_EMA_Long'] = (df['Close'] - df[f'EMA_{self.ema_long}']) / df[f'EMA_{self.ema_long}']
        return df
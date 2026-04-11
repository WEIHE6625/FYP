import pandas as pd
from binance.client import Client

class DataLoader:
    def __init__(self, symbol, interval):
        self.client = Client()
        self.symbol = symbol
        self.interval = interval

    def fetch_history(self, start_date):
        print(f"Fetching historical data for {self.symbol} at {self.interval} intervals...")
        klines = self.client.get_historical_klines(
            self.symbol,
            self.interval,
            start_date
        )

        df = self._format_dataframe(klines)

        return df

    def _format_dataframe(self, raw_data):
        columns = [
            'Open Time', 'Open', 'High', 'Low', 'Close', 'Volume',
            'Close Time', 'Quote Volume', 'Trades',
            'Taker Base', 'Taker Quote', 'Ignore'
        ]
        df = pd.DataFrame(raw_data, columns=columns)
        
        # Convert timestamp numbers into readable dates
        df['Open Time'] = pd.to_datetime(df['Open Time'], unit='ms')
        df['Close Time'] = pd.to_datetime(df['Close Time'], unit='ms')
        
        # Ensure prices are numbers, not text
        numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        df[numeric_cols] = df[numeric_cols].astype(float)

        # Drop the 'Ignore' column as it has no ML value
        df = df.drop(columns=['Ignore'])
        
        return df
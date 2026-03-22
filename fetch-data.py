from binance.client import Client
import pandas as pd

def download_binance_history():
    print("Downloading Binance history for BTC/USDT...")
    
    # Initialize the client (No API keys needed for public historical data)
    client = Client()
    
    # Fetch daily klines from August 2017 (Binance's launch) to today
    # You can change KLINE_INTERVAL_1DAY to KLINE_INTERVAL_1HOUR for more rows
    klines = client.get_historical_klines(
        "BTCUSDT",
        Client.KLINE_INTERVAL_1HOUR, 
        "1 Aug, 2017"
    )
    
    # Define the Binance column names
    columns = [
        'Open Time', 'Open', 'High', 'Low', 'Close', 'Volume', 
        'Close Time', 'Quote Asset Volume', 'Number of Trades', 
        'Taker Buy Base', 'Taker Buy Quote', 'Ignore'
    ]
    
    # Convert to Pandas DataFrame
    df = pd.DataFrame(klines, columns=columns)
    
    # Convert timestamps to readable dates
    df['Open Time'] = pd.to_datetime(df['Open Time'], unit='ms')
    df['Close Time'] = pd.to_datetime(df['Close Time'], unit='ms')
    
    # Convert string prices to floats
    numeric_columns = ['Open', 'High', 'Low', 'Close', 'Volume', 'Quote Asset Volume', 'Taker Buy Base', 'Taker Buy Quote']
    for col in numeric_columns:
        df[col] = df[col].astype(float)
        
    # Drop the 'Ignore' column as it has no ML value
    df = df.drop(columns=['Ignore'])
    
    # Save to CSV
    csv_filename = "binance_btc_1h.csv"
    df.to_csv(csv_filename, index=False)
    
    print(f"Success! Data saved to {csv_filename}")
    print(f"Total rows downloaded: {len(df)}")

if __name__ == "__main__":
    download_binance_history()
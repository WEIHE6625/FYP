# FYP

FYP/
├── data/                  
│   ├── raw/               # Store downloaded CSV files
│   └── processed/         # Store cleaned data with features
│
├── tests/             # Jupyter notebooks for testing, plotting, and quick checks
│   └── etc.ipynb 
│
├── src/                
│   ├── __init__.py        
│   ├── crypto/
│   │   ├── crypto_data_loader.py                # Functions to download and load market data
│   │   ├── crypto_feature_engineering.py        # Functions to clean data and calculate indicators
│   │   ├── crypto_model.py                      # AI model code
│   │   ├── crypto_backtest.py                   # Code to test your model on historical data
│   │   └── crypto_trader.py                     # The execution logic to connect to Binance and trade
│   │
│   └── crypto/
│       ├── stock_data_loader.py                 # Functions to download and load market data
│       ├── stock_feature_engineering.py         # Functions to clean data and calculate indicators
│       ├── stock_model.py                       # AI model code
│       ├── stock_backtest.py                    # Code to test your model on historical data
│       └── stock_trader.py                      # The execution logic to connect to Binance and trade
│
├── config/                
│   ├── binance_config.json
│   └── file_config.json          
│
├── .gitignore             
├── requirements.txt       
└── README.md              
import yfinance as yf
from datetime import datetime

def fetch_prices(tickers: list[str], start: str = "2019-01-01", end: str = None):
    if end is None:
        end = datetime.now().strftime("%Y-%m-%d")
    
    data = yf.download(tickers, start=start, end=end, auto_adjust=False)['Adj Close']
    data.dropna(inplace=True)
    
    return data

import yfinance as yf

def fetch_stock_data(tickers, start_date, end_date):
    # return data for the stocks specified
    data = yf.download(tickers, start=start_date, end=end_date)    
    
    return data
import yfinance as yf
import pandas as pd

# Download data 1h (5 hari terakhir)
df_1h = yf.download("USDIDR=X", period="5d", interval="1h", auto_adjust=False)
df_1h.columns = df_1h.columns.get_level_values(0)

# Download data 1d (5 hari terakhir)  
df_1d = yf.download("USDIDR=X", period="5d", interval="1d", auto_adjust=False)
df_1d.columns = df_1d.columns.get_level_values(0)

print("=== DATA 1H ===")
print(df_1h[["Open","High","Low","Close"]].to_string())

print("\n=== DATA 1D ===")
print(df_1d[["Open","High","Low","Close"]].to_string())
# Live Trading: Strategy Execution  
import os
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import time

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

import warnings
warnings.filterwarnings("ignore")

DEFAULT_STOCK = "JPM"
DEFAULT_ETF = "XLF"
DEFAULT_CAP = 1000.0
results = pd.DataFrame()


# Trading App
class App:

    def __init__(
        self,
        cap=DEFAULT_CAP,
        stock=DEFAULT_STOCK,
        etf=DEFAULT_ETF,
        api_key=None,
        secret_key=None,
    ):
        self.cap = float(cap)
        self.stock = stock
        self.etf = etf
        self.api_key = api_key or os.getenv("ALPACA_API_KEY", "your_api_key")
        self.secret_key = secret_key or os.getenv("ALPACA_SECRET_KEY", "your_secret_key")
        self.api = TradingClient(self.api_key, self.secret_key, raw_data=True)
        self.stock_client = StockHistoricalDataClient(self.api_key, self.secret_key)
        self.quantity = []
        self.entry_price = []
        self.entry_time = []
        self.exit_time = []
        self.exit_price = []
        self.profits = []
        self.rolling_cap = [self.cap]
        self.commission = 0.000119
        self.open_pos = False
        self.position = 0
        self.win = 30

    def calculate_macd(self, df, short_window=12, long_window=26, signal_window=9):
        if short_window >= long_window:
            raise ValueError("short_window must be strictly less than long_window")
        df["MACD"] = (
            df[self.stock].ewm(span=short_window, adjust=False).mean()
            - df[self.stock].ewm(span=long_window, adjust=False).mean()
        )
        df["MACD_signal"] = df["MACD"].ewm(span=signal_window, adjust=False).mean()
        df["MACD_hist"] = df["MACD"] - df["MACD_signal"]
        return df

    # Calculate RSI
    def calculate_rsi(self, df, window=14):
        delta = df[self.stock].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss.replace(0, np.nan)
        df["RSI"] = 100 - (100 / (1 + rs))
        return df

    # Calculate EMA
    def calculate_ema(self, df, window=20):
        df["EMA"] = df[self.stock].ewm(span=window, adjust=False).mean()
        return df

    def transform_data(self, start_date=None, end_date=None):
        if end_date is None:
            end_date = datetime.now() - timedelta(hours=6)
        if start_date is None:
            start_date = end_date - timedelta(days=30)
        data = self.stock_client.get_stock_bars(
            StockBarsRequest(
                symbol_or_symbols=[self.stock, self.etf],
                start=start_date,
                end=end_date,
                timeframe=TimeFrame(1, TimeFrameUnit.Hour),
            )
        ).df
        data.reset_index(inplace=True)
        stock_df = pd.DataFrame()
        etf_df = pd.DataFrame()
        stock_df[self.stock] = data[data["symbol"] == self.stock].set_index("timestamp")["close"]
        etf_df[self.etf] = data[data["symbol"] == self.etf].set_index("timestamp")["close"]

        df = pd.merge(
            etf_df[[self.etf]],
            stock_df[[self.stock]],
            left_index=True,
            right_index=True,
            how="outer",
        )
        df.bfill(inplace=True)
        return df

    def run_trend(self):
        clock = self.api.get_clock()
        account = self.api.get_account()

        if clock.get("is_open") is True:
            df_trend = self.transform_data()
            df_trend = self.calculate_macd(df_trend)
            df_trend = self.calculate_rsi(df_trend)
            df_trend = self.calculate_ema(df_trend)

            macd_hist = df_trend["MACD_hist"].iloc[-1]
            rsi = df_trend["RSI"].iloc[-1]
            price = df_trend[self.stock].iloc[-1]
            ema = df_trend["EMA"].iloc[-1]

            if not self.open_pos:
                if macd_hist > 0 and price > ema and rsi < 70:
                    self.open_pos = True
                    self.position = 1
                    self.api.submit_order(
                        MarketOrderRequest(
                            symbol=self.stock,
                            qty=int(self.rolling_cap[-1] / price),
                            side=OrderSide.BUY,
                            time_in_force=TimeInForce.DAY,
                        )
                    )
                    time.sleep(1)
                    exec_order = self.api.get_orders()[0]
                    print(f"Going long with average price of {exec_order['filled_avg_price']}")
                    self.entry_price.append(exec_order["filled_avg_price"])
                    self.quantity.append(exec_order["filled_qty"])
                    self.entry_time.append(exec_order["submitted_at"])

                elif macd_hist < 0 and price < ema and rsi > 30:
                    self.open_pos = True
                    self.position = -1
                    self.api.submit_order(
                        MarketOrderRequest(
                            symbol=self.stock,
                            qty=int(self.rolling_cap[-1] / price),
                            side=OrderSide.SELL,
                            time_in_force=TimeInForce.DAY,
                        )
                    )
                    time.sleep(1)
                    exec_order = self.api.get_orders()[0]
                    self.entry_price.append(exec_order["filled_avg_price"])
                    print(f"Going short with average price of {exec_order['filled_avg_price']}")
                    self.quantity.append(exec_order["filled_qty"])
                    self.entry_time.append(exec_order["submitted_at"])

            else:
                if (self.position == 1 and (macd_hist < 0 or rsi > 70)) or (
                    self.position == -1 and (macd_hist > 0 or rsi < 30)
                ):
                    self.open_pos = False
                    self.api.close_all_positions(cancel_orders=True)
                    balance_change = float(account.get("equity")) - float(account.get("last_equity"))
                    self.profits.append(balance_change)

                    exec_order = self.api.get_orders()[0]
                    self.exit_price.append(exec_order["filled_avg_price"])
                    self.quantity.append(exec_order["filled_qty"])
                    self.exit_time.append(exec_order["submitted_at"])
                    self.rolling_cap.append(self.rolling_cap[-1] + self.profits[-1])
                    self.position = 0

                    if len(self.profits) > 100:
                        min_length = min(
                            len(self.entry_time),
                            len(self.entry_price),
                            len(self.exit_time),
                            len(self.exit_price),
                            len(self.profits),
                            len(self.rolling_cap[1:]),
                        )
                        df_pnl = pd.DataFrame(
                            {
                                "Entry_time": self.entry_time[:min_length],
                                "Entry_price": self.entry_price[:min_length],
                                "Exit_time": self.exit_time[:min_length],
                                "Exit_price": self.exit_price[:min_length],
                                "pnl": self.profits[:min_length],
                                "Rolling Capital": self.rolling_cap[1 : min_length + 1],
                            }
                        )
                        print("Logging trade details")
                        df_pnl.to_csv("trading_sheet.csv")
        else:
            balance_change = float(account.get("equity")) - float(account.get("last_equity"))
            print("Market Closed")
            print(f"Today's portfolio balance change is : {balance_change}")


if __name__ == "__main__":
    app = App(DEFAULT_CAP)
    clock = app.api.get_clock()
    while clock.get("is_open"):
        app.run_trend()
        time.sleep(10)
        clock = app.api.get_clock()
    else:
        account = app.api.get_account()
        print(f"Market is closed, Next opens at {clock.get('next_open')}")
        balance_change = float(account.get("equity")) - float(account.get("last_equity"))
        print(f"Today's portfolio balance change is : {balance_change:.2f}")

# Live Trading: Strategy Execution  

import os
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import time
import warnings
warnings.filterwarnings("ignore")

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

from sklearn.linear_model import LinearRegression


# Tokens loaded from environment variables (never hardcode credentials)
DEFAULT_CAP = 1000
DEFAULT_STOCK = "JPM"
DEFAULT_ETF = "XLF"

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
        self.cap = cap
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
        self.rolling_cap = [cap]
        self.commission = 0.000119
        self.open_pos = False
        self.position_side = 0
        self.position = 0
        self.win = 30
        self.s_score = pd.Series(dtype=float)

    # Calculate RSI
    def calculate_rsi(self, df, window=81):
        delta = df[self.stock].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss.replace(0, np.nan)
        df["RSI"] = 100 - (100 / (1 + rs))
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
                timeframe=TimeFrame(15, TimeFrameUnit.Minute),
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
    
    def level_crosses(self,series, level):  #double check
        series=series.values
        change = 0
        if series[1]>level and series[0]<level:
            change=1
        elif series[1]<level and series[0]>level:
            change=-1
        else:
            change=0
        return change
    
    def single_level_crosses(self,series, level):  #single check
        series=series.values
        change = 0
        if series[0]>level:
            change=-1
        elif series[0]<level:
            change=1
        else:
            change=0
        return change

    def run_mean_reversion(self):
        clock = self.api.get_clock()
        account = self.api.get_account()

        if clock.get("is_open") is True:
            df = self.transform_data()
            df = self.calculate_rsi(df)

            df_win = df.iloc[-self.win :].reset_index()
            ret = pd.DataFrame()
            ret[self.stock] = df_win[self.stock].pct_change()
            ret[self.etf] = df_win[self.etf].pct_change()
            ret.dropna(inplace=True)
            ret = ret.iloc[: self.win]

            tmp_ret = (ret - ret.mean()) / ret.std()

            # Perform OLS residual regression for spread
            X = tmp_ret[self.etf]
            y = tmp_ret[self.stock]
            model1 = LinearRegression().fit(X.to_numpy().reshape(-1, 1), y)
            epsilon = y - model1.predict(X.to_numpy().reshape(-1, 1))

            # Fit AR(1) / OU parameters on cumulative residual spread
            Xk = epsilon.cumsum()
            X_ar = Xk[:-1].to_numpy().reshape(-1, 1)
            y_ar = Xk[1:]
            model2 = LinearRegression().fit(X_ar, y_ar)
            a = model2.intercept_
            b = float(np.asarray(model2.coef_).ravel()[0])
            zeta = y_ar - model2.predict(X_ar)

            kappa = -np.log(max(abs(b), 1e-12)) * 252
            kappa_rate = 1 if kappa > (252 / 10) else 0

            m = a / (1 - b)
            sigma_eq = np.sqrt(np.var(zeta) / max(1 - b**2, 1e-12))
            self.s_score = pd.concat([self.s_score, pd.Series([-float(m / sigma_eq)])], ignore_index=True)

            if len(self.s_score) > 1:
                upper_trading = self.single_level_crosses(self.s_score.tail(1), level=1.25)
                lower_trading = self.single_level_crosses(self.s_score.tail(1), level=-1.25)
                upper_stop_loss = self.level_crosses(self.s_score.tail(2), level=1.5)
                lower_stop_loss = self.level_crosses(self.s_score.tail(2), level=-1.5)
                upper_target = self.single_level_crosses(self.s_score.tail(1), level=0.5)
                lower_target = self.single_level_crosses(self.s_score.tail(1), level=-0.5)

                if self.open_pos:
                    if ((upper_stop_loss == 1 or upper_target == 1) and self.position_side == 1) or (
                        (lower_stop_loss == -1 or lower_target == -1) and self.position_side == -1
                    ):
                        self.open_pos = False
                        self.position_side = 0
                        self.api.close_all_positions(cancel_orders=True)

                        balance_change = float(account.get("equity")) - float(account.get("last_equity"))
                        self.profits.append(balance_change)

                        exec_order = self.api.get_orders()[0]
                        self.exit_price.append(exec_order["filled_avg_price"])
                        print(f"Exiting at {self.exit_price[-1]}")
                        self.quantity.append(exec_order["filled_qty"])
                        self.exit_time.append(exec_order["submitted_at"])
                        self.rolling_cap.append(self.rolling_cap[-1] + balance_change)

                        if len(self.profits) > 1000:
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
                            df_pnl.to_csv("trading_sheet_mean.csv")
                else:
                    if (upper_trading == -1 or lower_trading == 1) and kappa_rate == 1:
                        self.open_pos = True
                        price = df_win[self.stock].iloc[-1]

                        if upper_trading == -1:
                            self.api.submit_order(
                                MarketOrderRequest(
                                    symbol=self.stock,
                                    qty=int(self.rolling_cap[-1] / price),
                                    side=OrderSide.SELL,
                                    time_in_force=TimeInForce.DAY,
                                )
                            )
                            self.position_side = 1
                            print("Sell")
                        else:
                            self.api.submit_order(
                                MarketOrderRequest(
                                    symbol=self.stock,
                                    qty=int(self.rolling_cap[-1] / price),
                                    side=OrderSide.BUY,
                                    time_in_force=TimeInForce.DAY,
                                )
                            )
                            self.position_side = -1
                            print("Buy")
                        exec_order = self.api.get_orders()[0]
                        self.entry_price.append(exec_order["filled_avg_price"])
                        self.quantity.append(exec_order["filled_qty"])
                        self.entry_time.append(exec_order["submitted_at"])
        else:
            balance_change = float(account.get("equity")) - float(account.get("last_equity"))
            print("Market Closed")
            print(f"Today's portfolio balance change is : {balance_change}")


if __name__ == "__main__":
    app = App(DEFAULT_CAP)
    clock = app.api.get_clock()
    while clock.get("is_open"):
        app.run_mean_reversion()
        time.sleep(300)
        clock = app.api.get_clock()
    else:
        account = app.api.get_account()
        print(f"Market is closed, Next opens at {clock.get('next_open')}")
        balance_change = float(account.get("equity")) - float(account.get("last_equity"))
        print(f"Today's portfolio balance change is : {balance_change:.2f}")

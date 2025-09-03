import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

# --- 参数 ---
symbol = "3033.HK"   # 你可以换成 "0005.HK" 或其他
start_date = "2020-09-01"
end_date = "2025-09-01"
initial_capital = 300000.0

# --- 下载数据 ---
data = yf.download(symbol, start=start_date, end=end_date, progress=False, auto_adjust=True)
data['MA5'] = data['Close'].rolling(5).mean()
data['MA20'] = data['Close'].rolling(20).mean()

exp1 = data['Close'].ewm(span=12, adjust=False).mean()
exp2 = data['Close'].ewm(span=26, adjust=False).mean()
data['MACD'] = exp1 - exp2
data['Signal'] = data['MACD'].ewm(span=9, adjust=False).mean()

# --- 定义一个通用回测函数 ---
def backtest(data, initial_capital, buy_rule, sell_rule, fee_rate=0.0, fixed_fee=0.0):
    """
    fee_rate: 买入手续费比例，比如印花税 0.00025
    fixed_fee: 每次交易的固定费用，比如 15 元
    """
    capital = initial_capital
    shares = 0
    values = []

    for i in range(len(data)):
        if i == 0:
            values.append(initial_capital)
            continue

        price = float(data['Close'].iloc[i])
        row = {
            'Close': float(data['Close'].iloc[i]),
            'MA5': float(data['MA5'].iloc[i]) if not pd.isna(data['MA5'].iloc[i]) else None,
            'MA20': float(data['MA20'].iloc[i]) if not pd.isna(data['MA20'].iloc[i]) else None,
            'MACD': float(data['MACD'].iloc[i]),
            'Signal': float(data['Signal'].iloc[i])
        }
        prev_row = {
            'Close': float(data['Close'].iloc[i-1]),
            'MA5': float(data['MA5'].iloc[i-1]) if not pd.isna(data['MA5'].iloc[i-1]) else None,
            'MA20': float(data['MA20'].iloc[i-1]) if not pd.isna(data['MA20'].iloc[i-1]) else None,
            'MACD': float(data['MACD'].iloc[i-1]),
            'Signal': float(data['Signal'].iloc[i-1])
        }

        # 买入
        if buy_rule(row, prev_row, shares):
            shares = int(capital / price)
            if shares > 0:
                cost = shares * price
                fee = cost * fee_rate + fixed_fee
                capital -= (cost + fee)

        # 卖出
        elif sell_rule(row, prev_row, shares):
            if shares > 0:
                proceeds = shares * price
                fee = fixed_fee  # 卖出只收固定费用
                capital += (proceeds - fee)
                shares = 0

        values.append(capital + shares * price)

    return pd.Series(values, index=data.index)

fee_rate = 0.0000   # 万分之2.5
fixed_fee = 15.0     # 每次交易扣 15 元


# --- 策略定义 ---
# 买入并持有
buyhold = initial_capital * data['Close'] / data['Close'].iloc[0]

# MA5 策略
ma5_curve = backtest(
    data, initial_capital,
    lambda row, prev, shares: (row['MA5'] is not None) and (row['Close'] > row['MA5']) and shares == 0,
    lambda row, prev, shares: (row['MA5'] is not None) and (row['Close'] < row['MA5']) and shares > 0,
    fee_rate = 0.001,
    fixed_fee = 15
)

# MA20 策略
ma20_curve = backtest(
    data, initial_capital,
    lambda row, prev, shares: (row['MA20'] is not None) and (row['Close'] > row['MA20']) and shares == 0,
    lambda row, prev, shares: (row['MA20'] is not None) and (row['Close'] < row['MA20']) and shares > 0,
    fee_rate=0.001,
    fixed_fee=15
)

# MA5 vs MA20
ma_cross_curve = backtest(
    data, initial_capital,
    lambda row, prev, shares: (prev['MA5'] is not None and prev['MA20'] is not None and row['MA5'] is not None and row['MA20'] is not None)
                              and (prev['MA5'] < prev['MA20']) and (row['MA5'] > row['MA20']) and shares == 0,
    lambda row, prev, shares: (prev['MA5'] is not None and prev['MA20'] is not None and row['MA5'] is not None and row['MA20'] is not None)
                              and (prev['MA5'] > prev['MA20']) and (row['MA5'] < row['MA20']) and shares > 0,
    fee_rate=0.001,
    fixed_fee=15
)

# MACD
macd_curve = backtest(
    data, initial_capital,
    lambda row, prev, shares: (prev['MACD'] < prev['Signal']) and (row['MACD'] > row['Signal']) and shares == 0,
    lambda row, prev, shares: (prev['MACD'] > prev['Signal']) and (row['MACD'] < row['Signal']) and shares > 0,
    fee_rate=0.001,
    fixed_fee=15
)

# --- 定投策略 ---
def dca_strategy_with_fee(data, initial_capital, fee_rate=0.0, fixed_fee=0.0):
    shares = 0
    capital_spent = 0.0
    values = []

    # 每月15号目标日期
    all_15th = pd.date_range(data.index.min(), data.index.max(), freq="MS") + pd.Timedelta(days=14)
    invest_dates = []
    for d in all_15th:
        later = data.index[data.index >= d]
        if len(later) > 0:
            invest_dates.append(later[0])
    invest_dates = sorted(set(invest_dates))

    n_invest = len(invest_dates)
    invest_amount = initial_capital / n_invest

    for date, row in data.iterrows():
        price = float(row['Close'])
        if date in invest_dates:
            buy_shares = int(invest_amount // price)
            if buy_shares > 0:
                cost = buy_shares * price
                fee = cost * fee_rate + fixed_fee
                total_cost = cost + fee
                # 剩余资金不足则调整买入股数
                remaining_cash = initial_capital - capital_spent
                if total_cost > remaining_cash > fixed_fee:
                    buy_shares = int((remaining_cash - fixed_fee) / (price * (1 + fee_rate)))
                    cost = buy_shares * price
                    fee = cost * fee_rate + fixed_fee
                    total_cost = cost + fee
                if buy_shares > 0:
                    shares += buy_shares
                    capital_spent += total_cost
        # 当前总价值
        values.append(shares * price + (initial_capital - capital_spent))

    return pd.Series(values, index=data.index)


dca_curve = dca_strategy_with_fee(data, initial_capital,    fee_rate = 0.001,    fixed_fee = 15)



# --- 画图 ---
plt.figure(figsize=(12,6))
plt.plot(data.index, (buyhold - initial_capital) / initial_capital * 100, label="Buy & Hold", linestyle="--")
plt.plot(data.index, (ma5_curve - initial_capital) / initial_capital * 100, label="MA5")
plt.plot(data.index, (ma20_curve - initial_capital) / initial_capital * 100, label="MA20")
plt.plot(data.index, (ma_cross_curve - initial_capital) / initial_capital * 100, label="MA5 vs MA20 Crossover")
plt.plot(data.index, (macd_curve - initial_capital) / initial_capital * 100, label="MACD")
plt.plot(data.index, (dca_curve - initial_capital) / initial_capital * 100, label="DCA (15th each month)")

plt.axhline(0, color='gray', linestyle=':')
plt.title(f"{symbol} Strategy Yield Curve")
plt.ylabel("Yield (%)")
plt.legend()

# 自动保存到当前路径
plt.savefig(f"{symbol}_strategy_curve.png", dpi=300, bbox_inches='tight')

plt.show()


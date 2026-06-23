import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================================
# PROJECT 2: Moving Average Crossover Strategy
# ============================================

# --- Settings ---
TICKER = "AAPL"
START = "2020-01-01"
END = "2024-01-01"
SHORT_WINDOW = 50   # Fast MA
LONG_WINDOW = 200    # Slow MA
INITIAL_CAPITAL = 10000  # $10,000 se shuru
TRANSACTION_COST = 0.001  # 0.1% per trade (broker fee)

print(f"Data download ho raha hai: {TICKER}")
data = yf.download(TICKER, start=START, end=END)
close = data['Close'].squeeze()
print("Download complete!\n")

# ============================================
# STEP 1: Moving Averages Calculate Karo
# ============================================
short_ma = close.rolling(window=SHORT_WINDOW).mean()
long_ma = close.rolling(window=LONG_WINDOW).mean()

print(f"Short MA ({SHORT_WINDOW} din) - Last 3:")
print(short_ma.tail(3))
print(f"\nLong MA ({LONG_WINDOW} din) - Last 3:")
print(long_ma.tail(3))

# ============================================
# STEP 2: Buy/Sell Signals Banao
# ============================================
signals = pd.DataFrame(index=close.index)
signals['price'] = close
signals['short_ma'] = short_ma
signals['long_ma'] = long_ma

# Signal: 1 = Buy, 0 = Sell/Hold
signals['signal'] = 0
signals.loc[short_ma > long_ma, 'signal'] = 1

# Sirf woh din jab signal BADLA — actual trade
signals['position'] = signals['signal'].diff()
# position =  1 → BUY  signal
# position = -1 → SELL signal

buy_signals = signals[signals['position'] == 1]
sell_signals = signals[signals['position'] == -1]

print(f"\nTotal BUY  trades: {len(buy_signals)}")
print(f"Total SELL trades: {len(sell_signals)}")

# ============================================
# STEP 3: Backtest — Paise Ka Hisaab
# ============================================
capital = INITIAL_CAPITAL
shares = 0
portfolio_value = []
in_trade = False
trades = []

for date, row in signals.iterrows():
    if row['position'] == 1 and not in_trade:
        # BUY
        cost = capital * TRANSACTION_COST
        shares = (capital - cost) / row['price']
        capital = 0
        in_trade = True
        trades.append({
            'Date': date,
            'Type': 'BUY',
            'Price': round(row['price'], 2),
            'Shares': round(shares, 4)
        })

    elif row['position'] == -1 and in_trade:
        # SELL
        capital = shares * row['price']
        cost = capital * TRANSACTION_COST
        capital -= cost
        shares = 0
        in_trade = False
        trades.append({
            'Date': date,
            'Type': 'SELL',
            'Price': round(row['price'], 2),
            'Capital': round(capital, 2)
        })

    # Current portfolio value
    if in_trade:
        portfolio_value.append(shares * row['price'])
    else:
        portfolio_value.append(capital)

# Agar abhi bhi trade mein hain toh close karo
if in_trade:
    capital = shares * close.iloc[-1]

signals['portfolio'] = portfolio_value

# ============================================
# STEP 4: Performance Calculate Karo
# ============================================
total_return = ((capital - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100

# Buy & Hold se compare karo
buy_hold_shares = INITIAL_CAPITAL / close.iloc[0]
buy_hold_final = buy_hold_shares * close.iloc[-1]
buy_hold_return = ((buy_hold_final - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100

# Sharpe Ratio
daily_returns = signals['portfolio'].pct_change().dropna()
sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)

# Max Drawdown
rolling_peak = signals['portfolio'].cummax()
drawdown = (signals['portfolio'] - rolling_peak) / rolling_peak
max_drawdown = drawdown.min() * 100

print("\n" + "="*50)
print("       📊 STRATEGY PERFORMANCE REPORT")
print("="*50)
print(f"  💰 Starting Capital  : ${INITIAL_CAPITAL:,.2f}")
print(f"  💵 Final Capital     : ${capital:,.2f}")
print(f"  📈 Strategy Return   : {total_return:.2f}%")
print(f"  📊 Buy & Hold Return : {buy_hold_return:.2f}%")
print(f"  ⚖️  Sharpe Ratio      : {sharpe:.2f}")
print(f"  📉 Max Drawdown      : {max_drawdown:.2f}%")
print(f"  🔄 Total Trades      : {len(trades)}")
print("="*50)

# Kya strategy ne Buy & Hold ko beat kiya?
if total_return > buy_hold_return:
    print("  ✅ Strategy ne Buy & Hold ko BEAT kiya!")
else:
    print("  ❌ Buy & Hold strategy se BEHTAR tha!")
print("="*50)

# ============================================
# STEP 5: Trades Ki List Print Karo
# ============================================
print("\n📋 TRADE HISTORY:")
trades_df = pd.DataFrame(trades)
print(trades_df.to_string(index=False))

# ============================================
# STEP 6: Graphs Banao
# ============================================
fig, axes = plt.subplots(3, 1, figsize=(14, 14))
fig.suptitle(f'{TICKER} — MA Crossover Strategy (50/200)', 
             fontsize=16, fontweight='bold')

# --- Graph 1: Price + Moving Averages + Signals ---
axes[0].plot(close, label='Price', color='gray', linewidth=1, alpha=0.7)
axes[0].plot(short_ma, label=f'Short MA ({SHORT_WINDOW})', 
             color='blue', linewidth=1.2)
axes[0].plot(long_ma, label=f'Long MA ({LONG_WINDOW})', 
             color='orange', linewidth=1.2)

# Buy signals — green arrow upar
axes[0].scatter(buy_signals.index, buy_signals['price'],
                marker='^', color='green', s=100, 
                label='BUY', zorder=5)

# Sell signals — red arrow neeche
axes[0].scatter(sell_signals.index, sell_signals['price'],
                marker='v', color='red', s=100, 
                label='SELL', zorder=5)

axes[0].set_title('Price + Moving Averages + Buy/Sell Signals')
axes[0].set_ylabel('Price ($)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# --- Graph 2: Portfolio Value vs Buy & Hold ---
buy_hold_portfolio = (close / close.iloc[0]) * INITIAL_CAPITAL

axes[1].plot(signals['portfolio'], label='Our Strategy', 
             color='blue', linewidth=1.5)
axes[1].plot(buy_hold_portfolio, label='Buy & Hold', 
             color='green', linewidth=1.5, linestyle='--')
axes[1].axhline(y=INITIAL_CAPITAL, color='gray', 
                linestyle=':', linewidth=1, label='Starting Capital')
axes[1].set_title('Portfolio Value: Strategy vs Buy & Hold')
axes[1].set_ylabel('Portfolio Value ($)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# --- Graph 3: Drawdown ---
axes[2].fill_between(drawdown.index, drawdown * 100, 0,
                      color='red', alpha=0.4)
axes[2].plot(drawdown * 100, color='red', linewidth=0.8)
axes[2].set_title(f'Strategy Drawdown (Max: {max_drawdown:.2f}%)')
axes[2].set_ylabel('Drawdown (%)')
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('project2_analysis.png', dpi=150)
plt.show()

print("\n✅ Project 2 Mukammal! 'project2_analysis.png' save ho gayi.")
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------------
# STEP 4: Data Download Karo
# -----------------------------------------

# "AAPL" Apple ka stock hai
# Tum koi bhi likh sakte ho jaise:
# "EURUSD=X" forex ke liye
# "BTC-USD" Bitcoin ke liye
# "MSFT" Microsoft ke liye

ticker = "AAPL"

print(f"{ticker}'s Data is downloading...")

data = yf.download(ticker, start="2020-01-01", end="2024-01-01")

print("Data is downloaded!")
print(data.head())  # Pehli 5 rows dekho

# -----------------------------------------
# STEP 5: Daily Returns Calculate Karo
# -----------------------------------------

# "Close" column use karein — din ke aakhri price
close_prices = data['Close']

# Har din ka return calculate karo
# Formula: (Aaj ki price - Kal ki price) / Kal ki price
daily_returns = close_prices.pct_change()

# Pehla row NaN hoga kyunki pehle din se pehle koi din nahi
daily_returns = daily_returns.dropna().squeeze()

print("\nDaily Returns (first 5):")
print(daily_returns.head())

# Positive number = us din profit
# Negative number = us din loss

# -----------------------------------------
# STEP 6: Volatility Calculate Karo
# -----------------------------------------

# Rolling 30-din ki volatility
# Matlab: har din ke liye pichle 30 dino ka deviation dekho
rolling_volatility = daily_returns.rolling(window=30).std()

# Annualize karo (saal ke hisaab se banana)
# Trading days ek saal mein = 252
annualized_volatility = rolling_volatility * np.sqrt(252)

print("\nAnnualized Volatility (last 5 days):")
print(annualized_volatility.tail())

# -----------------------------------------
# STEP 7: Rolling Sharpe Ratio Calculate Karo
# -----------------------------------------

# Risk-free rate = bank mein rakhne se milne wala return
# Usually 2-5% hota hai, hum simplicity ke liye 0.02 lete hain
risk_free_rate = 0.02 / 252  # Daily rate

# Rolling 30-din Sharpe
rolling_sharpe = (
    daily_returns.rolling(window=30).mean() - risk_free_rate
) / daily_returns.rolling(window=30).std()

# Annualize karo
rolling_sharpe = rolling_sharpe * np.sqrt(252)

print("\nRolling Sharpe Ratio (last 5 days):")
print(rolling_sharpe.tail())
# -----------------------------------------
# STEP 8: Max Drawdown Calculate Karo
# -----------------------------------------

# Cumulative returns — paise ka safar over time
cumulative_returns = (1 + daily_returns).cumprod()

# Har waqt ka highest point track karo
rolling_peak = cumulative_returns.cummax()

# Drawdown = ab tak ka giraao peak se
drawdown = (cumulative_returns - rolling_peak) / rolling_peak

# Sabse bura giraao

max_drawdown = float(drawdown.min())

print(f"\nMax Drawdown: {max_drawdown:.2%}")
print("(as much as bigger number means bigger loss)")

# -----------------------------------------
# STEP 9: 4 Graphs Ek Saath Banao
# -----------------------------------------

fig, axes = plt.subplots(4, 1, figsize=(14, 16))
fig.suptitle(f'{ticker} — Complete Analysis', fontsize=16, fontweight='bold')

# --- Graph 1: Stock Price ---
axes[0].plot(close_prices, color='blue', linewidth=1)
axes[0].set_title('Stock Price (Close)')
axes[0].set_ylabel('Price ($)')
axes[0].grid(True, alpha=0.3)

# --- Graph 2: Daily Returns ---
axes[1].bar(daily_returns.index, daily_returns,
            color=['green' if x > 0 else 'red' for x in daily_returns],
            alpha=0.6, width=1)
axes[1].set_title('Daily Returns')
axes[1].set_ylabel('Return (%)')
axes[1].axhline(y=0, color='black', linewidth=0.5)
axes[1].grid(True, alpha=0.3)

# --- Graph 3: Rolling Volatility ---
axes[2].plot(annualized_volatility, color='orange', linewidth=1)
axes[2].set_title('Rolling 30-Day Volatility (Annualized)')
axes[2].set_ylabel('Volatility')
axes[2].grid(True, alpha=0.3)

# --- Graph 4: Drawdown ---
axes[3].fill_between(drawdown.index, drawdown, 0,
                      color='red', alpha=0.4)
axes[3].plot(drawdown, color='red', linewidth=0.8)
axes[3].set_title(f'Drawdown (Max: {max_drawdown:.2%})')
axes[3].set_ylabel('Drawdown (%)')
axes[3].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('analysis.png', dpi=150)  # Image save hogi
plt.show()

print("\n✅ Analysis is completed ! 'analysis.png' saved in current directory.")


# -----------------------------------------
# STEP 10: Clean Summary
# -----------------------------------------

total_return = cumulative_returns.iloc[-1] - 1
avg_daily_return = daily_returns.mean()
avg_volatility = annualized_volatility.mean()
avg_sharpe = rolling_sharpe.mean()

print("\n" + "="*45)
print(f"  📊 {ticker} — FINAL SUMMARY REPORT")
print("="*45)
print(f"  📅 Period       : 2020 se 2024")
print(f"  💰 Total Return : {total_return:.2%}")
print(f"  📈 Avg Daily Return : {avg_daily_return:.4%}")
print(f"  🌊 Avg Volatility   : {avg_volatility:.2%}")
print(f"  ⚖️  Avg Sharpe Ratio : {avg_sharpe:.2f}")
print(f"  📉 Max Drawdown     : {max_drawdown:.2%}")
print("="*45)


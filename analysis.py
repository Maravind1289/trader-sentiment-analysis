import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load datasets
trader_df = pd.read_csv("historical_data.csv")
sentiment_df = pd.read_csv("fear_greed_index.csv")

# Convert timestamps to datetime
trader_df["Timestamp IST"] = pd.to_datetime(trader_df["Timestamp IST"], errors="coerce")
sentiment_df["date"] = pd.to_datetime(sentiment_df["date"], errors="coerce")

# Extract date component for merging
trader_df["Date"] = trader_df["Timestamp IST"].dt.date
sentiment_df["Date"] = sentiment_df["date"].dt.date

# Merge trader activity with daily market sentiment
merged_df = pd.merge(trader_df, sentiment_df, on="Date", how="left")

# --- Profitability analysis ---
avg_pnl = merged_df.groupby("classification")["Closed PnL"].mean()

# --- Trading activity analysis ---
trade_volume = merged_df.groupby("classification")["Size USD"].sum()
trade_count = merged_df["classification"].value_counts()

# --- Risk exposure proxy (position sizing) ---
avg_position_size = merged_df.groupby("classification")["Start Position"].mean()

# --- Directional behaviour (buy vs sell participation) ---
side_distribution = pd.crosstab(merged_df["classification"], merged_df["Side"])

# --- Trader performance concentration ---
top_traders = (
    merged_df.groupby("Account")["Closed PnL"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

# --- Win rate analysis ---
merged_df["Winning Trade"] = merged_df["Closed PnL"] > 0
win_rate = merged_df.groupby("classification")["Winning Trade"].mean() * 100

# Display numerical results
print("\nAverage Closed PnL by Market Sentiment:\n", avg_pnl)
print("\nTotal Trade Volume (USD) by Market Sentiment:\n", trade_volume)
print("\nTrade Count by Market Sentiment:\n", trade_count)
print("\nAverage Position Size by Market Sentiment:\n", avg_position_size)
print("\nBuy vs Sell Distribution:\n", side_distribution)
print("\nTop 10 Traders by Total Profit:\n", top_traders)
print("\nWin Rate (%) by Market Sentiment:\n", win_rate)

# ---------------- Visualizations ----------------

sns.set_style("whitegrid")

# Profit distribution across sentiment regimes
plt.figure(figsize=(9,5))
sns.boxplot(x="classification", y="Closed PnL", data=merged_df)
plt.title("Profit Distribution Across Market Sentiment Regimes")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Aggregate trade volume comparison
volume_df = trade_volume.reset_index()

plt.figure(figsize=(9,5))
sns.barplot(x="classification", y="Size USD", data=volume_df)
plt.title("Total Trade Volume by Market Sentiment")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Directional behaviour visualization
side_distribution.plot(kind="bar", figsize=(9,5))
plt.title("Directional Trading Behaviour Across Sentiment Regimes")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Win rate comparison
win_rate_df = win_rate.reset_index()

plt.figure(figsize=(9,5))
sns.barplot(x="classification", y="Winning Trade", data=win_rate_df)
plt.title("Trade Win Rate Across Market Sentiment")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
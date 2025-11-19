# Mount Drive (if you want to download from your Drive links)
from google.colab import drive
drive.mount('/content/drive')

# Standard imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

# Stats & modeling
from scipy.stats import mannwhitneyu, wilcoxon, ks_2samp
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
Cell 2 — Helper:
# If the provided Drive links are "share" links, you can use gdown to fetch by id.
!pip install --quiet gdown

import gdown
def download_drive(share_url, out_path):
    # extract id
    import re
    m = re.search(r'/d/([a-zA-Z0-9_-]+)/', share_url)
    if not m:
        raise ValueError("Couldn't parse Drive id from URL")
    fid = m.group(1)
    url = f"https://drive.google.com/uc?id={fid}"
    gdown.download(url, out_path, quiet=False)

# example (replace with your links)
hyperliquid_url = "https://drive.google.com/file/d/1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs/view?usp=sharing"
feargreed_url = "https://drive.google.com/file/d/1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf/view?usp=sharing"

os.makedirs('csv_files', exist_ok=True)
download_drive(hyperliquid_url, 'csv_files/hyperliquid_trades.csv')
download_drive(feargreed_url, 'csv_files/fear_greed.csv')

Cell 3 — Load and quick peek
trades = pd.read_csv('csv_files/hyperliquid_trades.csv', low_memory=False)
sent = pd.read_csv('csv_files/fear_greed.csv', low_memory=False)

print("Trades:", trades.shape)
print("Sentiment:", sent.shape)

display(trades.head())
display(sent.head())
Cell 4 — Basic parsing & cleaning
# Parse timestamps (try common columns)
# adjust names based on actual file columns: 'time' or 'Date'
for col in ['time', 'Time', 'timestamp', 'date', 'Date']:
    if col in trades.columns:
        trades['time'] = pd.to_datetime(trades[col], errors='coerce')
        break

if 'Date' in sent.columns:
    sent['date'] = pd.to_datetime(sent['Date'], errors='coerce')
else:
    sent['date'] = pd.to_datetime(sent.get('date', sent.get('time')), errors='coerce')

# Normalize Fear/Greed labels
if 'Classification' in sent.columns:
    sent['sentiment'] = sent['Classification'].str.lower().str.strip()
else:
    sent['sentiment'] = sent.iloc[:,1].astype(str).str.lower().str.strip()

# For trades, ensure numeric columns
for col in ['execution price', 'execution_price', 'price', 'closedPnL', 'closed_pnl', 'size', 'leverage']:
    if col in trades.columns:
        trades.rename(columns={col: col.replace(' ', '_')}, inplace=True)
# ensure closedPnL presence
pnl_cols = [c for c in trades.columns if 'pnl' in c.lower()]
print("possible pnl columns:", pnl_cols)

# If no good time column found, try converting a numeric ms column
if 'time' not in trades or trades['time'].isna().all():
    # try epoch column
    for c in trades.columns:
        if trades[c].dtype in [np.int64, np.float64] and trades[c].max() > 1e12:
            trades['time'] = pd.to_datetime(trades[c], unit='ms', errors='coerce')
            break

trades = trades.sort_values('time').reset_index(drop=True)
Cell 5 — Merge trades with sentiment (by date)
# Aggregate sentiment by date (if multiple rows per date)
sent_by_date = sent.groupby(sent['date'].dt.date).sentiment.first().reset_index()
sent_by_date.columns = ['date', 'sentiment']

# add trade date
trades['trade_date'] = trades['time'].dt.date

df = trades.merge(sent_by_date, left_on='trade_date', right_on='date', how='left')
print("Merged:", df.shape)
display(df[['time', 'trade_date', 'sentiment']].head())
Cell 6 — Key aggregates & EDA visualizations
os.makedirs('outputs', exist_ok=True)

# 1) Trades count by sentiment
counts = df.groupby('sentiment').size().sort_values(ascending=False)
print(counts)

plt.figure(figsize=(6,4))
counts.plot(kind='bar')
plt.title('Number of trades by market sentiment')
plt.ylabel('count')
plt.tight_layout()
plt.savefig('outputs/eda_trades_by_sentiment.png', dpi=150)
plt.show()

# 2) Average closedPnL by sentiment
# pick a pnl column
pnl_col = None
for c in trades.columns:
    if 'pnl' in c.lower():
        pnl_col = c
        break

if pnl_col:
    avg_pnl = df.groupby('sentiment')[pnl_col].agg(['mean','median','std','count']).reset_index()
    display(avg_pnl)

    plt.figure(figsize=(6,4))
    sns.boxplot(data=df, x='sentiment', y=pnl_col)
    plt.title('Distribution of trade closed PnL by sentiment')
    plt.tight_layout()
    plt.savefig('outputs/pnl_by_sentiment.png', dpi=150)
    plt.show()
else:
    print("No PnL column detected; please inspect trades columns and set pnl_col accordingly.")
Cell 7 — Hypothesis testing: profitability vs sentiment
# Define profitable trades (closedPnL > 0)
if pnl_col:
    df['profitable'] = df[pnl_col] > 0
    grp = df[df['sentiment'].notna()].groupby('sentiment')[pnl_col].apply(list)
    # Compare distributions: e.g., Mann-Whitney U between fear and greed
    if 'fear' in grp.index and 'greed' in grp.index:
        stat, p = mannwhitneyu(grp['fear'], grp['greed'], alternative='two-sided')
        print("Mann-Whitney U: stat=%.3f p=%.3e" % (stat, p))
    else:
        print("Need both 'fear' and 'greed' groups")
else:
    print("Define pnl_col first.")
Cell 8 — Rolling aggregate signals (time-series alignment)
# Aggregate per day: total volume, avg leverage, mean pnl
agg = df.groupby('trade_date').agg(
    trades_count=('account', 'count'),
    avg_leverage=('leverage', 'mean') if 'leverage' in df.columns else ('size','mean'),
    total_volume=('size', 'sum') if 'size' in df.columns else ('account','count'),
    mean_pnl=(pnl_col, 'mean') if pnl_col else (pnl_col,'mean')
).reset_index()

agg['trade_date'] = pd.to_datetime(agg['trade_date'])
agg = agg.sort_values('trade_date')

# Join sentiment
agg = agg.merge(sent_by_date, left_on=agg['trade_date'].dt.date, right_on='date', how='left')
agg = agg.set_index('trade_date')

agg['rolling_mean_pnl_7d'] = agg['mean_pnl'].rolling(7, min_periods=1).mean()

plt.figure(figsize=(10,4))
agg['rolling_mean_pnl_7d'].plot(label='7d mean pnl')
# show sentiment as color bands (simple)
for idx,row in sent_by_date.iterrows():
    try:
        if row['sentiment']=='fear':
            plt.axvspan(pd.to_datetime(row['date']), pd.to_datetime(row['date'])+pd.Timedelta(days=1), alpha=0.06, color='red')
        elif row['sentiment']=='greed':
            plt.axvspan(pd.to_datetime(row['date']), pd.to_datetime(row['date'])+pd.Timedelta(days=1), alpha=0.06, color='green')
    except:
        pass
plt.title('7-day rolling mean PnL (with sentiment bands)')
plt.tight_layout()
plt.savefig('outputs/rolling_profit_vs_sentiment.png', dpi=150)
plt.show()
Cell 9 — Predictive modeling quick baseline
# Goal: predict profitable trade (binary) using trade-level features + sentiment
if pnl_col:
    model_df = df.copy()
    model_df = model_df[model_df['sentiment'].notna()]
    # select/engineer features
    # Numeric features: size, leverage, execution_price, start_position, etc.
    candidate_features = []
    for f in ['size','leverage','execution_price','start_position']:
        if f in model_df.columns:
            candidate_features.append(f)
    # Sentiment one-hot
    model_df = pd.get_dummies(model_df, columns=['sentiment'], drop_first=True)
    # Add hour of day
    model_df['hour'] = model_df['time'].dt.hour

    feature_cols = candidate_features + [c for c in model_df.columns if c.startswith('sentiment_')] + ['hour']
    feature_cols = [c for c in feature_cols if c in model_df.columns]

    model_df = model_df.dropna(subset=feature_cols + [pnl_col])
    model_df['y'] = (model_df[pnl_col] > 0).astype(int)

    X = model_df[feature_cols]
    y = model_df['y']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train.fillna(0), y_train)
    preds = clf.predict(X_test.fillna(0))
    print(classification_report(y_test, preds))
    # Feature importance
    importances = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    display(importances.head(20))
    plt.figure(figsize=(6,4))
    importances.head(10).plot(kind='bar')
    plt.title('Top features')
    plt.tight_layout()
    plt.savefig('outputs/model_feature_importance.png', dpi=150)
    plt.show()
else:
    print("Set pnl_col earlier.")
Cell 10 — Save processed CSVs and all outputs
# Save a processed sample for submission
df.to_csv('csv_files/processed_trades_with_sentiment.csv', index=False)
agg.reset_index().to_csv('csv_files/daily_aggregates.csv', index=False)

print("Saved files to csv_files/ and plots to outputs/")



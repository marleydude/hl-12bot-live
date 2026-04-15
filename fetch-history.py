#!/usr/bin/env python3
"""Fetch extended history from Binance — daily (730 days) and 4h (360 days) for all coins."""
import requests, time, json, os

DATA_DIR = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data'

def fetch_binance(symbol, interval, start_time=None, limit=1000):
    url = f"https://api.binance.com/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    if start_time:
        params["startTime"] = start_time
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()

def save_candles(symbol, interval, days, fname):
    path = f"{DATA_DIR}/{fname}"
    if os.path.exists(path):
        print(f"  {fname} already exists, skipping")
        return
    ms_per_day = 86400 * 1000
    all_candles = []
    end_time = int(time.time() * 1000)
    start_time = end_time - days * ms_per_day
    limit = 1000
    
    interval_map = {"1d": "1 day", "4h": "4 hours", "1h": "1 hour"}
    print(f"  Fetching {symbol} {interval} ({days}d = ~{limit*days//8640000}+ requests)...")
    
    while start_time < end_time:
        candles = fetch_binance(symbol, interval, start_time=start_time, limit=limit)
        if not candles:
            break
        all_candles.extend(candles)
        start_time = candles[-1][0] + 1
        if len(candles) < limit:
            break
        time.sleep(0.2)  # be nice to Binance
    
    formatted = []
    for c in all_candles:
        formatted.append({
            "timestamp": c[0],
            "open": float(c[1]),
            "high": float(c[2]),
            "low": float(c[3]),
            "close": float(c[4]),
            "volume": float(c[5])
        })
    
    with open(path, 'w') as f:
        json.dump(formatted, f)
    print(f"  Saved {len(formatted)} candles → {fname} ({os.path.getsize(path)//1024}KB)")
    return formatted

coins = [
    ("BTCUSDT", "btcusdt"),
    ("ETHUSDT", "ethusdt"),
    ("SOLUSDT", "solusdt"),
]

# 1. Daily — 730 days (2 years)
print("=== Fetching DAILY data (2 years) ===")
for symbol, sym in coins:
    save_candles(symbol, "1d", 730, f"{sym}-730d-1d.json")

# 2. 4-hour — 180 days
print("\n=== Fetching 4H data (180 days) ===")
for symbol, sym in coins:
    save_candles(symbol, "4h", 180, f"{sym}-180d-4h.json")

print("\nDone! Run: python3 indicator-optimizer.py --timeframe 4h --days 180")

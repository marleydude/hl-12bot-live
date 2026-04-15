#!/bin/bash
cd /home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts
python3 << 'PYEOF'
import requests, time, json, os

DATA_DIR = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data'
os.makedirs(DATA_DIR, exist_ok=True)

def fetch_binance(symbol, interval, start_time=None, limit=1000):
    url = f"https://api.binance.com/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    if start_time:
        params["startTime"] = start_time
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()

for symbol, sym in [("BTCUSDT","btcusdt"), ("ETHUSDT","ethusdt"), ("SOLUSDT","solusdt")]:
    path = f"{DATA_DIR}/{sym}-90d-1m.json"
    # Get timestamp of last candle we have
    start_ms = None
    if os.path.exists(path):
        with open(path) as f:
            existing = json.load(f)
        if existing:
            start_ms = existing[-1]['timestamp'] + 60_000
            print(f"{sym}: have {len(existing)} candles, fetching more from {time.ctime(start_ms/1000)}")
    else:
        print(f"{sym}: no existing data, fetching 90 days")
    
    all_candles = []
    end_time = int(time.time() * 1000)
    start_time = end_time - 90 * 86400 * 1000
    
    while start_time < end_time:
        try:
            candles = fetch_binance(symbol, "1m", start_time=start_time, limit=1000)
            if not candles: break
            for c in candles:
                all_candles.append({
                    "timestamp": c[0],
                    "open": float(c[1]),
                    "high": float(c[2]),
                    "low": float(c[3]),
                    "close": float(c[4]),
                    "volume": float(c[5])
                })
            start_time = candles[-1][0] + 1
            if len(candles) < 1000: break
            time.sleep(0.15)
        except Exception as e:
            print(f"Error: {e}")
            break
    
    # Deduplicate
    seen = set()
    unique = []
    for c in all_candles:
        if c['timestamp'] not in seen:
            seen.add(c['timestamp'])
            unique.append(c)
    unique.sort(key=lambda x: x['timestamp'])
    
    with open(path, 'w') as f:
        json.dump(unique, f)
    print(f"Saved {len(unique)} candles → {sym}-90d-1m.json ({os.path.getsize(path)//1024}KB)")
print("Done fetching!")
PYEOF

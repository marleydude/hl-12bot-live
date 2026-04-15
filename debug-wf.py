#!/usr/bin/env python3
import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'.')
import importlib.util
spec = importlib.util.spec_from_file_location("wf", "./walkforward.py")
wf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wf)

with open('./data/btcusdt-90d-1m.json') as f: raw = json.load(f)
candles = wf.resample(raw, 5*60_000)
df = pd.DataFrame(candles)
df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
df = df[['datetime','open','high','low','close','volume']].set_index('datetime')

# Replace INDICATORS with just RSI
wf.INDICATORS = {'RSI': wf.INDICATORS['RSI']}

# Run walkforward_coin
print("Calling walkforward_coin('BTC', df)...")
result = wf.walkforward_coin('BTC', df)
print(f"Result: {result}")

# Check what was saved
with open('walkforward_results.json') as f:
    saved = json.load(f)
print(f"Saved: {saved}")

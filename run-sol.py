#!/usr/bin/env python3
"""Run SOL walkforward only"""
import sys; sys.path.insert(0, '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts')
import importlib.util, json, time
spec = importlib.util.spec_from_file_location("wf", "/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/walkforward.py")
wf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wf)

import pandas as pd
with open('/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data/solusdt-90d-1m.json') as f:
    raw = json.load(f)
candles = wf.resample(raw, 5*60_000)
df = pd.DataFrame(candles)
df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
df = df[['datetime','open','high','low','close','volume']].set_index('datetime')
print(f"SOL: {len(df)} bars")

t0 = time.time()
results = wf.walkforward_coin('SOL', df)
t1 = time.time()
print(f"\nSOL done in {t1-t0:.0f}s")

# Append to existing results
import os
if os.path.exists('/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/walkforward_results.json'):
    with open('/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/walkforward_results.json') as f:
        existing = json.load(f)
    existing['SOL'] = results
    with open('/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/walkforward_results.json', 'w') as f:
        json.dump(existing, f, indent=2, default=str)
    print("Saved!")

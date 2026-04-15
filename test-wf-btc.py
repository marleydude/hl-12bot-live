#!/usr/bin/env python3
"""Test walkforward on BTC only to check speed."""
import sys; sys.path.insert(0, '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts')
import importlib.util, json, os, time
import numpy as np, pandas as pd

spec = importlib.util.spec_from_file_location("wf", "/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/walkforward.py")
wf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wf)

with open('/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data/btcusdt-90d-1m.json') as f:
    raw = json.load(f)
candles = wf.resample(raw, 5*60_000)
df = pd.DataFrame(candles)
df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
df = df[['datetime','open','high','low','close','volume']].set_index('datetime')
print(f"BTC: {len(df)} bars")

t0 = time.time()
results = wf.walkforward_coin('BTC', df)
t1 = time.time()
print(f"\nBTC done in {t1-t0:.1f}s")
for name, data in results.items():
    if data:
        print(f"  {name}: Sharpe={data['avg_sharpe']:.2f}, win={data['win_rate']:.0%}")

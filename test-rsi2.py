#!/usr/bin/env python3
import sys; sys.path.insert(0, '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts')
import importlib.util, json, os, itertools, random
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

# Test RSI with fixed backtest
train_bars=60; test_bars=288; step=288; n=len(df); n_windows=max(1,(n-train_bars-test_bars)//step+1)
print(f"Windows: {n_windows}")

fn = wf.INDICATORS['RSI'][1]
for direction, upper, lower in [('long', 60, 40), ('short', 40, 60)]:
    ws = []
    for p in [7, 14, 21]:
        ind_arr = fn(df, {'p': float(p)}).values
        ws_p = []
        for w in range(min(10, n_windows)):
            ts = train_bars + w*step; te = ts + test_bars
            if te > n: break
            r = wf.backtest(df.open.values[ts:te], df.close.values[ts:te], ind_arr[ts:te], upper, lower, direction)
            if r: ws_p.append(r)
        if ws_p:
            avg_s = np.mean([x[0] for x in ws_p])
            print(f"  {direction} p={p}: avg Sharpe={avg_s:.2f}, windows={len(ws_p)}, trades={ws_p[0][2]}")
print("\nOK!")

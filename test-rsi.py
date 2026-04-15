#!/usr/bin/env python3
import sys; sys.path.insert(0, '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts')
import importlib.util, json, os, itertools, random, math
import numpy as np, pandas as pd

# Load walkforward module
spec = importlib.util.spec_from_file_location("wf", "/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/walkforward.py")
wf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wf)

# Load data
with open('/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data/btcusdt-90d-1m.json') as f:
    raw = json.load(f)
candles = wf.resample(raw, 5*60_000)
df = pd.DataFrame(candles)
df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
df = df[['datetime','open','high','low','close','volume']].set_index('datetime')
print(f"BTC: {len(df)} bars, {len(df)//288}d")

# Test just RSI
print("\n=== RSI WALKFORWARD ===")
rsi_def = wf.INDICATORS['RSI']
print(f"RSI def: param_defs={rsi_def[0]}, fn={rsi_def[1]}")
combos = wf.make_combos(rsi_def[0], max_c=40)
print(f"Combos: {combos[:3]}")

# Try calling fn with params
fn = rsi_def[1]
test = fn(df, {'p': 14.0})
print(f"fn result: {test[:5].tolist()}")
print(f"NaN: {test.isna().sum()}/{len(test)}")

# Backtest test
ind_arr = test.values
train_bars=60; test_bars=288; step=288; n=len(df); n_windows = max(1,(n-train_bars-test_bars)//step+1)
ws = []
for w in range(min(5, n_windows)):
    ts = train_bars+w*step; te = ts+test_bars
    if te > n: break
    r = wf.backtest(df.open.values[ts:te], df.close.values[ts:te], ind_arr[ts:te], 60, 40, 'long')
    print(f"  Window {w}: Sharpe={r[0]:.2f}, Return={r[1]:.2%}, Trades={r[2]}")
    if r: ws.append(r[0])
print(f"Avg Sharpe (5 windows): {np.mean(ws):.3f}" if ws else "No results")
print("\nOK!")

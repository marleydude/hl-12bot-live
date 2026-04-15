#!/usr/bin/env python3
"""Quick test of updated mean-rev vs momentum on BTC"""
import sys; sys.path.insert(0, '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts')
import importlib.util, json, time
spec = importlib.util.spec_from_file_location("wf", "/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/walkforward.py")
wf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wf)

import pandas as pd
with open('/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data/btcusdt-90d-1m.json') as f:
    raw = json.load(f)
candles = wf.resample(raw, 5*60_000)
df = pd.DataFrame(candles)
df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
df = df[['datetime','open','high','low','close','volume']].set_index('datetime')
print(f"BTC: {len(df)} bars\n")

# Test RSI with both momentum and mean-rev
fn = wf.INDICATORS['RSI'][1]
train_bars=60; test_bars=288; step=288; n=len(df); n_windows=max(1,(n-train_bars-test_bars)//step+1)

for strategy, bt_fn_name in [('momentum', 'backtest_momentum'), ('meanrev', 'backtest_meanrev')]:
    bt_fn = getattr(wf, bt_fn_name)
    print(f"=== RSI / {strategy.upper()} ===")
    for direction, upper, lower in [('long', 60, 40), ('short', 40, 60)]:
        upper_e = 50 if strategy == 'meanrev' else upper
        lower_e = 50 if strategy == 'meanrev' else lower
        for p in [7, 14, 29]:
            ind_arr = fn(df, {'p': float(p)}).values
            ws = []
            for w in range(n_windows):
                ts = train_bars+w*step; te = ts+test_bars
                if te > n: break
                r = bt_fn(df.open.values[ts:te], df.close.values[ts:te],
                          ind_arr[ts:te], upper_e, lower_e, direction)
                if r: ws.append(r)
            if ws:
                avg_s = sum(x[0] for x in ws)/len(ws)
                avg_wr = sum(x[3] for x in ws)/len(ws)
                print(f"  {direction} p={p:2d}: Sharpe={avg_s:>7.3f}  WR={avg_wr:.0%}  trades/window={ws[0][2]}  (windows={len(ws)})")
    print()

# Also test a few other key indicators with meanrev
print("=== KEY INDICATORS / MEANREV ===")
for ind_name in ['CCI', 'StochK', 'StochD', 'WilliamsR', 'MFI']:
    if ind_name not in wf.INDICATORS: continue
    param_defs, fn = wf.INDICATORS[ind_name]
    combos = wf.make_combos(param_defs, max_c=3)
    for params in combos[:1]:
        ind_arr = fn(df, params).values if hasattr(fn(df, params), 'values') else None
        if ind_arr is None: continue
        for direction in ['long', 'short']:
            ws = []
            for w in range(n_windows):
                ts = train_bars+w*step; te = ts+test_bars
                if te > n: break
                r = wf.backtest_meanrev(df.open.values[ts:te], df.close.values[ts:te],
                          ind_arr[ts:te], 50, 50, direction)
                if r: ws.append(r)
            if ws:
                avg_s = sum(x[0] for x in ws)/len(ws)
                print(f"  {ind_name} {direction}: Sharpe={avg_s:>7.3f}  WR={ws[0][3]:.0%}  windows={len(ws)}")

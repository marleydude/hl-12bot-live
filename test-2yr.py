#!/usr/bin/env python3
"""Walk-forward on 2-year daily BTC data with momentum vs mean-rev"""
import sys; sys.path.insert(0, '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts')
import importlib.util, json, time, math, itertools, random
import numpy as np, pandas as pd
from datetime import datetime

spec = importlib.util.spec_from_file_location("wf", "/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/walkforward.py")
wf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wf)

# Load 2-year daily data
with open('/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data/btcusdt-730d-1d.json') as f:
    candles = json.load(f)
df = pd.DataFrame(candles)
df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
df = df[['datetime','open','high','low','close','volume']].set_index('datetime')
print(f"BTC Daily: {len(df)} bars (~{len(df)}d)")
print(f"Period: {df.index[0].date()} to {df.index[-1].date()}")
print(f"Price: ${df.close.iloc[0]:,.0f} → ${df.close.iloc[-1]:,.0f}")
buy_hold = df.close.iloc[-1]/df.close.iloc[0]-1
print(f"Buy/Hold: {buy_hold:.1%}\n")

# Walkforward parameters: daily bars
# 60d train / 30d test / daily step
train_bars = 60  # 2 months train
test_bars  = 30  # 1 month test
step       = 30  # roll by 1 month
n = len(df)
n_windows = max(1, (n - train_bars - test_bars) // step + 1)
print(f"Walk-forward: train={train_bars}d / test={test_bars}d / step={step}d | {n_windows} windows\n")

# Test top indicators
results_all = []
for ind_name in ['RSI', 'CCI', 'StochK', 'StochD', 'WilliamsR', 'ADX', 'ATR', 'MFI']:
    if ind_name not in wf.INDICATORS: continue
    param_defs, fn = wf.INDICATORS[ind_name]
    combos = wf.make_combos(param_defs, max_c=20)
    best_sharpe = -999; best_overall = None
    
    for params in combos:
        try:
            ind_vals = fn(df, params)
        except:
            continue
        ind_arr = ind_vals.values if hasattr(ind_vals, 'values') else np.array(ind_vals)
        if np.all(np.isnan(ind_arr)): continue
        
        for strategy in ('momentum', 'meanrev'):
            bt_fn = wf.backtest_momentum if strategy == 'momentum' else wf.backtest_meanrev
            for direction, upper, lower in wf.THRESHOLDS:
                upper_e = 50 if strategy == 'meanrev' else upper
                lower_e = 50 if strategy == 'meanrev' else lower
                ws = []
                for w in range(n_windows):
                    ts = train_bars + w*step; te = ts + test_bars
                    if te > n: break
                    r = bt_fn(df.open.values[ts:te], df.close.values[ts:te],
                              ind_arr[ts:te], upper_e, lower_e, direction)
                    if r: ws.append(r[0])
                
                if len(ws) >= 5:
                    avg_s = float(np.mean(ws)); std_s = float(np.std(ws))
                    win_r = sum(1. for s in ws if s > 0) / len(ws)
                    if avg_s > best_sharpe:
                        best_sharpe = avg_s
                        best_overall = {
                            'indicator': ind_name, 'direction': direction,
                            'strategy': strategy, 'upper': upper, 'lower': lower,
                            'params': params,
                            'avg_sharpe': round(avg_s,3), 'std_sharpe': round(std_s,3),
                            'windows': len(ws), 'win_rate': round(float(win_r),3),
                        }
    
    if best_overall:
        results_all.append(best_overall)
        print(f"  {ind_name:<12} [{best_overall['strategy'][:4]}] {best_overall['direction']:<5} "
              f"Sharpe={best_overall['avg_sharpe']:>7.3f}  std={best_overall['std_sharpe']:>6.3f}  "
              f"WR={best_overall['win_rate']:.0%}  windows={best_overall['windows']}  {best_overall['params']}")
    else:
        print(f"  {ind_name:<12} — no robust results")

results_all.sort(key=lambda x: x['avg_sharpe'], reverse=True)
print(f"\n{'='*70}")
print("TOP 10 — BTC Daily 2-Year Walk-Forward")
print(f"{'='*70}")
for i, r in enumerate(results_all[:10], 1):
    print(f"{i:<3} {r['indicator']:<12} {r['strategy']:<8} {r['direction']:<5} "
          f"Sharpe={r['avg_sharpe']:>7.3f}  std={r['std_sharpe']:>6.3f}  "
          f"WR={r['win_rate']:.0%}  {r['params']}")

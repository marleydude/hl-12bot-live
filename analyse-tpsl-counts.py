#!/usr/bin/env python3
"""
TP/SL Trade Count Analysis — 12 Coins
Fine-grained: 0.1% to 1.0% in 0.1% steps
Reports actual trade counts per config
$10 margin × 3x leverage
"""
import json, time, itertools, os, sys
import numpy as np, pandas as pd

DATA_DIR = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data'
OUT_FILE = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/tpsl_12coin_results.json'

def resample(candles, ms):
    by_id = {}
    for c in candles:
        bid = c['timestamp'] // ms
        if bid not in by_id:
            by_id[bid] = dict(timestamp=bid*ms, open=c['open'], high=c['high'], low=c['low'], close=c['close'], volume=c['volume'])
        else:
            b = by_id[bid]
            b['high'] = max(b['high'], c['high']); b['low'] = min(b['low'], c['low'])
            b['close'] = c['close']; b['volume'] += c['volume']
    return sorted(by_id.values(), key=lambda x: x['timestamp'])

def _ema(s, p): return s.ewm(span=p, adjust=False).mean()

def _wavetrend(h, l, c, ap, chlen):
    src = (h + l + c) / 3.0
    esa = _ema(src, int(ap)); d = _ema((src - esa).abs(), int(ap))
    ci = (src - esa) / (0.015 * d + 1e-10); tci = _ema(ci, int(chlen))
    return tci - _ema(tci, 4)

def _rsi(s, p):
    d = s.diff().clip(lower=0)
    rs = d.ewm(alpha=2/(p+1), adjust=False).mean()
    rn = (-s.diff().clip(upper=0)).ewm(alpha=2/(p+1), adjust=False).mean()
    return (100 - 100/(1 + rs/(rn+1e-10))).replace([np.inf,-np.inf], np.nan)

def _macd(s, f=12, ss=26, sig=9):
    e12=s.ewm(alpha=2/(f+1), adjust=False).mean(); e26=s.ewm(alpha=2/(ss+1), adjust=False).mean()
    macd=e12-e26; signal=macd.ewm(alpha=2/(sig+1), adjust=False).mean()
    return pd.DataFrame({'macd':macd,'signal':signal,'hist':macd-signal}, index=s.index)

def bt_count(opens, highs, lows, closes, ind, upper, lower, direction, model,
             tp_pct, sl_pct, trade_size=10.0, leverage=3, comm=0.0004):
    n = len(opens)
    if n < 5: return None
    notional = trade_size * leverage
    pos, entry_price, pnl_total, rets, trade_count = 0.0, 0.0, 0.0, [], 0
    
    for i in range(1, n):
        v = ind[i-1]
        if np.isnan(v): continue
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        
        if pos > 0:  # LONG
            if sl_pct > 0 and l <= entry_price * (1 - sl_pct/100):
                pnl = pos * entry_price * (1 - sl_pct/100) * (1 - comm) - notional
                pnl_total += pnl; rets.append(pnl/trade_size); pos = 0; trade_count += 1; continue
            if tp_pct > 0 and h >= entry_price * (1 + tp_pct/100):
                pnl = pos * entry_price * (1 + tp_pct/100) * (1 - comm) - notional
                pnl_total += pnl; rets.append(pnl/trade_size); pos = 0; trade_count += 1; continue
            long_exit = (model=='meanrev' and v > upper) or (model=='momentum' and v < lower)
            if long_exit:
                pnl = pos * c * (1 - comm) - notional
                pnl_total += pnl; rets.append(pnl/trade_size); pos = 0; trade_count += 1; continue
        elif pos < 0:  # SHORT
            if sl_pct > 0 and h >= entry_price * (1 + sl_pct/100):
                pnl = abs(pos) * entry_price * (1 - sl_pct/100) * (1 - comm) - notional
                pnl_total += pnl; rets.append(pnl/trade_size); pos = 0; trade_count += 1; continue
            if tp_pct > 0 and l <= entry_price * (1 - tp_pct/100):
                pnl = abs(pos) * entry_price * (1 + tp_pct/100) * (1 - comm) - notional
                pnl_total += pnl; rets.append(pnl/trade_size); pos = 0; trade_count += 1; continue
            short_exit = (model=='meanrev' and v < lower) or (model=='momentum' and v > upper)
            if short_exit:
                pnl = abs(pos) * c * (1 - comm) - notional
                pnl_total += pnl; rets.append(pnl/trade_size); pos = 0; trade_count += 1; continue
        
        if pos == 0:
            if model == 'meanrev':
                if direction == 'long' and v < lower:
                    pos = notional / o * (1 - comm); entry_price = o; trade_count += 1
                elif direction == 'short' and v > upper:
                    pos = -notional / o * (1 - comm); entry_price = o; trade_count += 1
            else:
                if direction == 'long' and v > upper:
                    pos = notional / o * (1 - comm); entry_price = o; trade_count += 1
                elif direction == 'short' and v < lower:
                    pos = -notional / o * (1 - comm); entry_price = o; trade_count += 1
    
    if pos > 0:
        pnl = pos * closes[-1] * (1 - comm) - notional
        pnl_total += pnl; rets.append(pnl/trade_size)
    elif pos < 0:
        pnl = abs(pos) * closes[-1] * (1 - comm) - notional
        pnl_total += pnl; rets.append(pnl/trade_size)
    
    if not rets: return None
    m = np.mean(rets); s = np.std(rets) if len(rets) > 1 else 1e-10
    sharpe = (m / (s + 1e-10)) * (252 ** 0.5)
    return {
        'sharpe': round(sharpe, 3), 'win_rate': round(sum(1 for r in rets if r > 0) / len(rets), 3),
        'trades': trade_count, 'wins': sum(1 for r in rets if r > 0), 'losses': sum(1 for r in rets if r <= 0),
        'avg_pnl_pct': round(m, 3),
    }

# Top 3 indicators (fast)
INDS = {
    'WaveTrend': ({'ap':(5,20,3),'ch':(3,15,3)}, lambda df,p: _wavetrend(df.high, df.low, df.close, int(p['ap']), int(p['ch']))),
    'RSI':       ({'p':(5,30,5)}, lambda df,p: _rsi(df.close, int(p['p']))),
    'MACD':      ({'f':(8,20,4),'ss':(20,40,5),'sig':(5,15,2)}, lambda df,p: _macd(df.close, int(p['f']), int(p['ss']), int(p['sig']))['macd']),
}

TFS = [(3, 500, 200, 100), (6, 300, 150, 75), (9, 200, 100, 50), (18, 150, 80, 40)]
THRESHOLDS = [('long', 65, 35), ('long', 70, 30), ('short', 35, 65), ('short', 30, 70)]
# Decoupled TP/SL grid: independent TP and SL values
TP_VALS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
SL_VALS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
TPSLS = [(tp, sl) for tp in TP_VALS for sl in SL_VALS]
TPSLS.append((0.0, 0.0))  # indicator exit only
print(f"Decoupled TP/SL grid: {len(TPSLS)} configs (14×14 matrix + no TP/SL)")
print(f"  TP range: {TP_VALS[0]}% — {TP_VALS[-1]}%, step 0.1%")
print(f"  SL range: {SL_VALS[0]}% — {SL_VALS[-1]}%, step 0.1%")

def make_combos(pd_def, max_c=3):
    if not pd_def: return [{}]
    keys,vals = list(pd_def.keys()),list(pd_def.values())
    ranges = [list(range(int(v[0]), int(v[1])+1, max(1,int(v[2])))) for v in vals]
    combos = [dict(zip(keys, [float(x) for x in r])) for r in itertools.product(*ranges)]
    np.random.shuffle(combos)
    return combos[:max_c]

def find_coins():
    found = {}
    for f in os.listdir(DATA_DIR):
        if not f.endswith('-90d-1m.json'): continue
        path = os.path.join(DATA_DIR, f)
        if os.path.getsize(path) < 1_000_000: continue
        sym = f.replace('-90d-1m.json', '').replace('usdt', '').upper()
        if sym not in found or os.path.getsize(path) > os.path.getsize(os.path.join(DATA_DIR, found[sym])):
            found[sym] = f
    return found

if __name__ == '__main__':
    TOP20 = ["BTC", "ETH", "SOL", "TAO", "XRP", "ZEC", "SUI", "WLD", "BNB", "DOGE", "ENA", "AVAX"]
    coin_files = find_coins()
    coins = [(c, coin_files[c]) for c in TOP20 if c in coin_files]
    
    print(f"TP/SL Trade Count Analysis: {len(coins)} coins")
    print(f"TP/SL grid: 0.1/0.1 to 1.0/1.0 (step 0.1) + no TP/SL")
    print(f"Trade size: $10 margin × 3x = $30 notional")
    print(f"Commission: 0.04%\n")
    
    all_results = {}
    flat_results = []
    t0 = time.time()
    
    for coin, fname in coins:
        with open(os.path.join(DATA_DIR, fname)) as f: raw = json.load(f)
        coin_t0 = time.time()
        print(f"\n{'='*60}\n{coin}")
        print(f"{'='*60}")
        
        for tf, train, test, step in TFS:
            candles = resample(raw, tf*60_000)
            df = pd.DataFrame(candles)
            df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
            df = df[['datetime','open','high','low','close','volume']].set_index('datetime')
            
            n = len(df); n_win = max(1, (n-train-test)//step+1)
            print(f"\n  ── {tf}m ({n} bars, {n_win} windows) ──")
            
            for ind_name, (param_defs, fn) in INDS.items():
                combos = make_combos(param_defs, max_c=3)
                best_overall = None; best_sharpe = -999
                
                for params in combos:
                    try: iv = fn(df, params)
                    except: continue
                    iarr = iv.values
                    if np.all(np.isnan(iarr)): continue
                    
                    for model in ('meanrev', 'momentum'):
                        for direction, upper, lower in THRESHOLDS:
                            for tp, sl in TPSLS:
                                ws = []
                                for w in range(n_win):
                                    ts = train + w*step; te = ts+test
                                    if te > n: break
                                    r = bt_count(df.open.values[ts:te], df.high.values[ts:te],
                                               df.low.values[ts:te], df.close.values[ts:te],
                                               iarr[ts:te], upper, lower, direction, model, tp, sl)
                                    if r: ws.append(r)
                                
                                if len(ws) >= 3:
                                    avg_sharpe = np.mean([x['sharpe'] for x in ws])
                                    total_trades = sum(x['trades'] for x in ws)
                                    avg_wr = np.mean([x['win_rate'] for x in ws])
                                    
                                    if avg_sharpe > best_sharpe and total_trades >= 10:
                                        best_sharpe = avg_sharpe
                                        best_overall = {
                                            'coin': coin, 'tf': tf, 'ind': ind_name,
                                            'model': model, 'dir': direction, 'params': params,
                                            'tp': tp, 'sl': sl, 'sharpe': round(avg_sharpe, 3),
                                            'win_rate': round(avg_wr, 3), 'total_trades': total_trades,
                                            'windows': len(ws),
                                            'avg_pnl': round(np.mean([x['avg_pnl_pct'] for x in ws]), 3),
                                        }
                
                if best_overall:
                    r = best_overall
                    tp_str = f"TP{r['tp']:.1f}/SL{r['sl']:.1f}" if r['tp'] > 0 else "No TP/SL"
                    print(f"    {r['ind']:<12} {r['model'][:4]:<4} {r['dir']:<5} | "
                          f"Sharpe={r['sharpe']:>7.3f} WR={r['win_rate']:.0%} | "
                          f"Trades={r['total_trades']:>5} Wins={r['total_trades']*r['win_rate']:>4.0f} | "
                          f"{tp_str:<13} | {r['params']}")
                    key = f"{r['coin']}_{r['tf']}m_{r['ind']}"
                    all_results[key] = r
                    flat_results.append(r)
                else:
                    print(f"    {ind_name:<12} — no qualifying config")
        
        sys.stdout.flush()
        print(f"\n{coin} done in {time.time()-coin_t0:.0f}s")
        # Checkpoint save
        with open(OUT_FILE, 'w') as f: json.dump({'all': all_results, 'flat': flat_results}, f, indent=2, default=str)
    
    with open(OUT_FILE, 'w') as f: json.dump({'all': all_results, 'flat': flat_results}, f, indent=2, default=str)
    
    # ── RANKED SUMMARY ──
    print(f"\n\n{'='*110}")
    print(f"12-COIN TP/SL ANALYSIS — TOP 3 by TRADE COUNT (per coin) | $10×3x | 0.1-1.0% TP/SL")
    print(f"{'='*110}")
    print(f"{'#':<3} {'Coin':<6} TF {'Ind':<12} {'Str':<4} {'Dir':<5} {'TP/SL':<13} {'Trades':>7} {'Wins':>5} {'WR%':>5} Sharpe    Params")
    print('-'*110)
    
    # Group by coin, take top 3 by trades
    by_coin = {}
    for r in flat_results:
        by_coin.setdefault(r['coin'], []).append(r)
    
    rank = 0
    for coin in TOP20:
        if coin not in by_coin: continue
        coin_rows = sorted(by_coin[coin], key=lambda x: x['total_trades'], reverse=True)[:3]
        for r in coin_rows:
            rank += 1
            tp_str = f"TP{r['tp']:.1f}/SL{r['sl']:.1f}" if r['tp'] > 0 else "None"
            print(f"{rank:<3} {r['coin']:<6} {r['tf']}m {r['ind']:<12} {r['model'][:4]:<4} {r['dir']:<5} "
                  f"{tp_str:<13} {r['total_trades']:>7} {r['total_trades']*r['win_rate']:>5.0f} {r['win_rate']:.0%} "
                  f"{r['sharpe']:>8.1f}  {r['params']}")
    
    # Overall top 10 Sharpe
    print(f"\n\n{'='*110}")
    print(f"TOP 10 OVERALL BY SHARPE")
    print(f"{'='*110}")
    sorted_by_sharpe = sorted(flat_results, key=lambda x: x['sharpe'], reverse=True)[:10]
    for i, r in enumerate(sorted_by_sharpe, 1):
        tp_str = f"TP{r['tp']:.1f}/SL{r['sl']:.1f}" if r['tp'] > 0 else "None"
        print(f"{i:<3} {r['coin']:<6} {r['tf']}m {r['ind']:<12} {r['model'][:4]:<4} {r['dir']:<5} "
              f"{tp_str:<13} {r['total_trades']:>7} {r['total_trades']*r['win_rate']:>5.0f} {r['win_rate']:.0%} "
              f"{r['sharpe']:>8.1f}  {r['params']}")
    
    # Overall top 10 by volume
    print(f"\n\n{'='*110}")
    print(f"TOP 10 BY TRADE VOLUME")
    print(f"{'='*110}")
    sorted_by_vol = sorted(flat_results, key=lambda x: x['total_trades'], reverse=True)[:10]
    for i, r in enumerate(sorted_by_vol, 1):
        tp_str = f"TP{r['tp']:.1f}/SL{r['sl']:.1f}" if r['tp'] > 0 else "None"
        print(f"{i:<3} {r['coin']:<6} {r['tf']}m {r['ind']:<12} {r['model'][:4]:<4} {r['dir']:<5} "
              f"{tp_str:<13} {r['total_trades']:>7} {r['total_trades']*r['win_rate']:>5.0f} {r['win_rate']:.0%} "
              f"{r['sharpe']:>8.1f}  {r['params']}")
    
    # Key findings
    print(f"\n\n--- KEY FINDINGS ---")
    tp_used = [r for r in flat_results if r['tp'] > 0]
    no_tp = [r for r in flat_results if r['tp'] == 0]
    print(f"Configs preferring TP/SL: {len(tp_used)}/{len(flat_results)} | No TP/SL: {len(no_tp)}")
    if tp_used:
        tp_tp_vals = [r['tp'] for r in tp_used]
        print(f"Most common TP: {max(set(tp_tp_vals), key=tp_tp_vals.count):.1f}%")
        print(f"TP range: {min(tp_tp_vals):.1f}% — {max(tp_tp_vals):.1f}%")
        avg_tp_trades = np.mean([r['total_trades'] for r in tp_used])
        avg_no_trades = np.mean([r['total_trades'] for r in no_tp]) if no_tp else 0
        print(f"Avg trades with TP/SL: {avg_tp_trades:.0f} | Avg trades without: {avg_no_trades:.0f}")
    
    print(f"\nSaved → {OUT_FILE}  |  Total time: {time.time()-t0:.0f}s")

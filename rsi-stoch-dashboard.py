#!/usr/bin/env python3
"""RSI + StochK Live Multi-Coin Dashboard — BTC/ETH/SOL 3min."""
import sys, json, time, os, math, requests
import numpy as np, pandas as pd

COINS = ['BTC', 'ETH', 'SOL']
TELEGRAM_TOKEN = "8513903226:AAGcfuGCgW-FVEGw1iRMYO3VBbvcCgVS6jg"
CHAT_ID = "390758254"

STATE_FILE = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/rsi_stoch_state.json'
COMM       = 0.0004
TRADE_SIZE = 25.0
LEVERAGE   = 3

def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE) as f: return json.load(f)
        except: pass
    return {c: {'position': None, 'history': [], 'stats': {'wins': 0, 'losses': 0, 'pnl': 0}} for c in COINS}

def save_state(st):
    with open(STATE_FILE, 'w') as f: json.dump(st, f, indent=2)

def send_telegram(msg):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try: requests.post(url, json={'chat_id': CHAT_ID, 'text': msg, 'parse_mode': 'Markdown'}, timeout=10)
    except: pass

def get_data(coin, limit=500):
    url = "https://min-api.cryptocompare.com/data/v2/histominute"
    params = {'fsym': coin, 'tsym': 'USD', 'limit': limit, 'aggregate': 3}
    try:
        res = requests.get(url, params=params, timeout=15)
        data = res.json().get('Data', {}).get('Data', [])
        if not data: return None
        df = pd.DataFrame(data)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df = df[['time','open','high','low','close','volumefrom']].rename(columns={'volumefrom':'volume'})
        return df.set_index('time').sort_index()
    except: return None

def compute(df):
    delta = df['close'].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / (loss + 1e-10)
    rsi = 100 - (100 / (1 + rs))
    low14 = df['low'].rolling(14).min(); high14 = df['high'].rolling(14).max()
    stochK = 100 * (df['close'] - low14) / (high14 - low14 + 1e-10)
    stochD = stochK.rolling(3).mean()
    return rsi, stochK, stochD

def signal(df):
    rsi, k, d = compute(df)
    idx = k.index.intersection(d.index).intersection(rsi.index)
    rsi = rsi.loc[idx]; k = k.loc[idx]; d = d.loc[idx]
    if len(k) < 4: return None, None, None, None
    curr_rsi, curr_k, curr_d = rsi.iloc[-1], k.iloc[-1], d.iloc[-1]
    prev_k, prev_d = k.iloc[-2], d.iloc[-2]
    price = df.iloc[-1]['close']
    if prev_k <= prev_d and curr_k > curr_d and curr_rsi > 30: return 'LONG', price, curr_rsi, curr_k
    if prev_k >= prev_d and curr_k < curr_d and curr_rsi < 70: return 'SHORT', price, curr_rsi, curr_k
    return None, price, curr_rsi, curr_k

def simulate_trade(direction, entry_px, exit_px, size):
    notional = size * LEVERAGE
    pnl = (exit_px / entry_px - 1) * notional if direction == 'LONG' else (entry_px / exit_px - 1) * notional
    return (pnl - notional * COMM * 2) / TRADE_SIZE

def run():
    st = load_state()
    alerts = []
    print(f"\n{'='*50}")
    print(f"  RSI + StochK Live Dashboard | {pd.Timestamp.now().strftime('%H:%M:%S')}")
    print(f"{'='*50}")
    
    for c in COINS:
        df = get_data(c)
        if df is None: continue
        sig, price, rsi, stochK = signal(df)
        coin_st = st.get(c, {'position': None, 'history': [], 'stats': {'wins': 0, 'losses': 0, 'pnl': 0}})
        
        # Check exit
        if coin_st['position']:
            pos = coin_st['position']
            _, k, d = compute(df)
            curr_k, curr_d = k.iloc[-1], d.iloc[-1]
            exit_trig = (pos['dir'] == 'LONG' and curr_k < curr_d) or (pos['dir'] == 'SHORT' and curr_k > curr_d)
            if exit_trig:
                pnl = simulate_trade(pos['dir'], pos['entry'], price, pos['size'])
                won = pnl > 0
                coin_st['stats']['wins'] += int(won); coin_st['stats']['losses'] += int(not won); coin_st['stats']['pnl'] += pnl
                trade = {'time': str(pd.Timestamp.now()), 'dir': pos['dir'], 'entry': pos['entry'], 'exit': price, 'pnl': round(pnl, 4), 'won': won}
                coin_st['history'].append(trade); coin_st['position'] = None
                alerts.append(f"🔴 {c}: CLOSED {trade['dir']} @ ${price:.2f} (PnL: {trade['pnl']:.2f})")
        
        # Check entry
        elif sig:
            size = round(TRADE_SIZE * LEVERAGE / price, 4)
            coin_st['position'] = {'dir': sig, 'entry': price, 'size': size, 'time': str(pd.Timestamp.now())}
            alerts.append(f"🚨 {c}: {sig} @ ${price:.2f} (RSI: {rsi:.1f}, K: {stochK:.1f})")
        
        st[c] = coin_st
        pos_str = f"{coin_st['position']['dir']} @ {coin_st['position']['entry']:.2f}" if coin_st['position'] else "NONE"
        stats = coin_st['stats']; wr = stats['wins'] / (stats['wins'] + stats['losses']) * 100 if (stats['wins'] + stats['losses']) > 0 else 0
        print(f"  {c:<4}: ${price:>8.2f} | RSI:{rsi:>4.1f} | K:{stochK:>4.1f} | Pos: {pos_str:<12} | {stats['wins']}W/{stats['losses']}L ({wr:>2.0f}%) | Net:${stats['pnl']:>6.2f}")
    
    save_state(st)
    if alerts: send_telegram("\n".join(alerts))
    print(f"{'='*50}")

if __name__ == '__main__': run()

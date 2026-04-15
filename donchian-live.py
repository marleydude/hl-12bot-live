#!/usr/bin/env python3
"""DonchianBO Live Monitor — BTC/ETH/SOL, 3min, auto-trade."""
import sys, json, time, os, requests, math
import numpy as np, pandas as pd

# Config
TELEGRAM_TOKEN = "8513903226:AAGcfuGCgW-FVEGw1iRMYO3VBbvcCgVS6jg"
CHAT_ID = "390758254"
TRADE_SIZE = 25.0
LEVERAGE = 3

COINS = [
    {'sym': 'BTC', 'pair': 'BTCUSD', 'p': 200},
    {'sym': 'ETH', 'pair': 'ETHUSD', 'p': 150},
    {'sym': 'SOL', 'pair': 'SOLUSD', 'p': 150}
]

STATE_FILE = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/donchian_state.json'

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f: return json.load(f)
    return {}

def save_state(st):
    with open(STATE_FILE, 'w') as f: json.dump(st, f, indent=2)

def send(msg):
    """Send telegram alert."""
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        requests.post(url, json={'chat_id': CHAT_ID, 'text': msg, 'parse_mode': 'Markdown'})
    except: pass

def get_3m_data(pair):
    """Fetch 3min candles (crypto-compare)."""
    sym = pair[:3]
    url = "https://min-api.cryptocompare.com/data/v2/histominute"
    params = {'fsym': sym, 'tsym': 'USD', 'limit': 800, 'aggregate': 3}
    res = requests.get(url, params=params, timeout=20)
    data = res.json().get('Data', {}).get('Data', [])
    if not data: return None
    df = pd.DataFrame(data)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df = df[['time','open','high','low','close','volumefrom']].rename(columns={'volumefrom':'volume'})
    df = df.set_index('time').sort_index()
    return df

def check_signal(df, p):
    """Check for Donchian breakout. Returns 'LONG', 'SHORT', or None."""
    if len(df) < p + 2: return None
    hh = df['high'].rolling(p).max().iloc[-2]
    ll = df['low'].rolling(p).min().iloc[-2]
    current = df.iloc[-1]
    if current['close'] > hh: return 'LONG'
    elif current['close'] < ll: return 'SHORT'
    return None

def execute_trade(sym, direction, price):
    """Execute trade via hyperliquid.mjs script."""
    import subprocess
    size = round(TRADE_SIZE * LEVERAGE / price, 4)
    
    if direction == 'LONG':
        cmd = ["node", "hyperliquid.mjs", "market-buy", sym, str(size)]
    else:
        cmd = ["node", "hyperliquid.mjs", "market-sell", sym, str(size)]
    
    try:
        # Try market order first, if fails use limit at 1% worse
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30, 
                               cwd='/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts')
        if "invalid price" in result.stdout.lower():
            # Try limit order at current price
            px = int(price * (0.995 if direction == 'LONG' else 1.005))
            side = 'limit-buy' if direction == 'LONG' else 'limit-sell'
            cmd2 = ["node", "hyperliquid.mjs", side, sym, str(size), str(px)]
            result = subprocess.run(cmd2, capture_output=True, text=True, timeout=30,
                                   cwd='/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts')
        
        return result.stdout
    except Exception as e:
        return f"Error: {e}"

def main():
    state = load_state()
    alerts = []
    trades = []
    
    for c in COINS:
        df = get_3m_data(c['pair'])
        if df is None:
            alerts.append(f"❌ {c['sym']}: Data fetch failed")
            continue
        
        price = df.iloc[-1]['close']
        hh = df['high'].rolling(c['p']).max().iloc[-1]
        ll = df['low'].rolling(c['p']).min().iloc[-1]
        
        sig = check_signal(df, c['p'])
        last_sig = state.get(f"{c['sym']}_last", None)
        last_trade = state.get(f"{c['sym']}_trade", None)
        
        # Check if we already have an open position
        if last_trade and last_trade['open']:
            # Check exit condition
            mid = (hh + ll) / 2
            if last_trade['dir'] == 'LONG' and price < mid:
                # Close LONG
                execute_trade(c['sym'], 'SHORT', price)  # Close by selling
                alerts.append(f"🔴 {c['sym']}: CLOSED LONG at ${price:.2f} (PnL pending)")
                state[f"{c['sym']}_trade"] = None
            elif last_trade['dir'] == 'SHORT' and price > mid:
                # Close SHORT
                execute_trade(c['sym'], 'LONG', price)  # Close by buying
                alerts.append(f"🔴 {c['sym']}: CLOSED SHORT at ${price:.2f} (PnL pending)")
                state[f"{c['sym']}_trade"] = None
            continue
        
        # Check for entry signal
        if sig and sig != last_sig:
            msg = f"🚨 **{c['sym']} SIGNAL: {sig}** at ${price:.2f}\n"
            msg += f"  Donchian High: ${hh:.2f}\n"
            msg += f"  Donchian Low:  ${ll:.2f}\n"
            msg += f"  Size: ${TRADE_SIZE} × {LEVERAGE}x"
            alerts.append(msg)
            
            # Execute trade
            result = execute_trade(c['sym'], sig, price)
            state[f"{c['sym']}_trade"] = {
                'sym': c['sym'],
                'dir': sig,
                'entry': price,
                'open': True,
                'time': time.time()
            }
            trades.append(f"{c['sym']} {sig} filled at ${price:.2f}")
            
        state[f"{c['sym']}_last"] = sig
    
    save_state(state)
    
    # Send alerts
    if alerts:
        send("\n\n".join(alerts))
        print("Alerts sent")
    else:
        print("No signals")
    
    if trades:
        print(f"Trades: {', '.join(trades)}")

if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Hyperliquid 19-Coin Live Bot with Trailing TP
$10/coin, 3x lev, GTC limit orders.
Fixed TP as floor, trailing TP activates above entry+fixed+trail%.
"""
import sys, json, time, os, requests
import numpy as np, pandas as pd
from datetime import datetime

# === CONFIG ===
KEY_FILE = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/.key'
if os.path.exists(KEY_FILE):
    with open(KEY_FILE) as f:
        PRIVATE_KEY = f.read().strip()
elif os.environ.get('HYPERLIQUID_KEY'):
    PRIVATE_KEY = os.environ['HYPERLIQUID_KEY']
else:
    PRIVATE_KEY = None

TRADE_SIZE = 10.0
INTERVAL = 60
STATE_FILE = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/12bot_state.json'
LOG_FILE = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/12bot_live.log'
HL_EX = 'https://api.hyperliquid.xyz'
HL_INFO = 'https://api.hyperliquid.xyz'
HL_INFO_URL = 'https://api.hyperliquid.xyz/info'

# 12 coin configs: tp=fixed TP%, sl=stop%, trail=trailing activation (entry + fixed + trail)% triggers trailing
COINS = [
    # Original 12
    {'coin':'AVAX', 'tf':3, 'ind':'StochRSI', 'model':'meanrev', 'dir':'long',  'params':{'p':14,'smooth':3},  'upper':70,'lower':30,'tp':0.3,'sl':1.5,'trail':0.3,'trail_sl':0.3},
    {'coin':'BNB',  'tf':3, 'ind':'StochRSI', 'model':'meanrev', 'dir':'long',  'params':{'p':9, 'smooth':3},  'upper':70,'lower':30,'tp':0.3,'sl':1.1,'trail':0.3,'trail_sl':0.3},
    {'coin':'BTC',  'tf':3, 'ind':'StochRSI', 'model':'meanrev', 'dir':'long',  'params':{'p':21,'smooth':9},  'upper':70,'lower':30,'tp':0.2,'sl':1.3,'trail':0.3,'trail_sl':0.3},
    {'coin':'DOGE', 'tf':3, 'ind':'StochRSI', 'model':'meanrev', 'dir':'long',  'params':{'p':14,'smooth':3},  'upper':70,'lower':30,'tp':0.8,'sl':1.1,'trail':0.3,'trail_sl':0.3},
    {'coin':'ENA',  'tf':3, 'ind':'MACD',     'model':'momentum','dir':'short', 'params':{'f':12,'ss':25,'sig':9},'upper':70,'lower':30,'tp':0.8,'sl':1.4,'trail':0.3,'trail_sl':0.3},
    {'coin':'ETH',  'tf':3, 'ind':'StochRSI', 'model':'meanrev', 'dir':'long',  'params':{'p':21,'smooth':9},  'upper':70,'lower':30,'tp':0.3,'sl':1.3,'trail':0.3,'trail_sl':0.3},
    {'coin':'SOL',  'tf':3, 'ind':'MACD',     'model':'momentum','dir':'short', 'params':{'f':16,'ss':35,'sig':11},'upper':70,'lower':30,'tp':0.6,'sl':1.5,'trail':0.3,'trail_sl':0.3},
    {'coin':'SUI',  'tf':6, 'ind':'MACD',     'model':'momentum','dir':'short', 'params':{'f':8, 'ss':25,'sig':9},'upper':70,'lower':30,'tp':0.6,'sl':1.2,'trail':0.3,'trail_sl':0.3},
    {'coin':'TAO',  'tf':3, 'ind':'StochRSI', 'model':'meanrev', 'dir':'long',  'params':{'p':7, 'smooth':3},  'upper':70,'lower':30,'tp':0.3,'sl':1.5,'trail':0.3,'trail_sl':0.3},
    {'coin':'WLD',  'tf':9, 'ind':'MACD',     'model':'momentum','dir':'short', 'params':{'f':16,'ss':35,'sig':11},'upper':70,'lower':30,'tp':0.9,'sl':1.5,'trail':0.3,'trail_sl':0.3},
    {'coin':'XRP',  'tf':3, 'ind':'MACD',     'model':'momentum','dir':'short', 'params':{'f':8, 'ss':30,'sig':9},'upper':70,'lower':30,'tp':0.4,'sl':1.5,'trail':0.3,'trail_sl':0.3},
    {'coin':'ZEC',  'tf':9, 'ind':'MACD',     'model':'momentum','dir':'short', 'params':{'f':20,'ss':40,'sig':9},'upper':70,'lower':30,'tp':1.1,'sl':1.4,'trail':0.3,'trail_sl':0.3},
    # New 7 from top 20
    {'coin':'ARB',  'tf':3, 'ind':'StochRSI', 'model':'meanrev', 'dir':'long',  'params':{'p':21,'smooth':9},  'upper':70,'lower':30,'tp':0.8,'sl':0.6,'trail':0.3,'trail_sl':0.3},
    {'coin':'UNI',  'tf':3, 'ind':'BollingerBands','model':'meanrev','dir':'long','params':{'p':30,'numStd':2.5},'upper':70,'lower':30,'tp':0.2,'sl':0.2,'trail':0.3,'trail_sl':0.3},
    {'coin':'LINK', 'tf':3, 'ind':'RSI',      'model':'meanrev', 'dir':'long',  'params':{'p':14},             'upper':70,'lower':30,'tp':0.2,'sl':0.3,'trail':0.3,'trail_sl':0.3},
    {'coin':'AAVE', 'tf':3, 'ind':'StochRSI', 'model':'meanrev', 'dir':'long',  'params':{'p':14,'smooth':3},  'upper':70,'lower':30,'tp':0.5,'sl':0.6,'trail':0.3,'trail_sl':0.3},
    {'coin':'APT',  'tf':3, 'ind':'CCI',      'model':'meanrev', 'dir':'long',  'params':{'p':20},             'upper':70,'lower':30,'tp':0.4,'sl':0.9,'trail':0.3,'trail_sl':0.3},
    {'coin':'BCH',  'tf':3, 'ind':'StochRSI', 'model':'meanrev', 'dir':'short', 'params':{'p':14,'smooth':3},  'upper':70,'lower':30,'tp':0.3,'sl':0.2,'trail':0.3,'trail_sl':0.3},
    {'coin':'LTC',  'tf':6, 'ind':'Stochastic','model':'meanrev','dir':'long',  'params':{'p':14},             'upper':70,'lower':30,'tp':0.2,'sl':0.2,'trail':0.3,'trail_sl':0.3},
]


def log(msg):
    ts = datetime.now().strftime('%m-%d %H:%M:%S')
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_FILE, 'a') as f: f.write(line + '\n')

def send_telegram(msg):
    """Send a Telegram message to the user."""
    bot_token = "8513903226:AAGcfuGCgW-FVEGw1iRMYO3VBbvcCgVS6jg"
    chat_id = "390758254"
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    try:
        requests.post(url, json={"chat_id": chat_id, "text": msg, "parse_mode": "HTML"}, timeout=10)
    except Exception as e:
        log(f"[TG ERROR] {e}")


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f: return json.load(f)
    return {}

def save_state(st):
    try:
        with open(STATE_FILE, 'w') as f: json.dump(st, f, indent=2)
        with open(STATE_FILE) as f: verified = json.load(f)
    except Exception as e:
        print(f"[STATE WRITE ERROR] {e}")

def load_state():
    try:
        if os.path.exists(STATE_FILE):
            with open(STATE_FILE) as f: return json.load(f)
    except Exception as e:
        print(f"[STATE READ ERROR] {e}")
    return {}

def get_portfolio():
    addr = '0x14A809bc485F1a100b8946Dd5ae6477b4EB30D27'
    try:
        r = requests.post(HL_INFO_URL, json={'type':'portfolio','user':addr}, timeout=10)
        data = r.json()
        entries = data[0][1]['accountValueHistory']
        return float(entries[-1][1])
    except: return None

def get_all_mids():
    try:
        r = requests.post(HL_INFO_URL, json={'type':'allMids'}, timeout=10)
        return r.json()
    except: return {}

def _rsi(s, p):
    d = s.diff().clip(lower=0); rn = (-s.diff().clip(upper=0)).ewm(alpha=2/(p+1),adjust=False).mean()
    rs = d.ewm(alpha=2/(p+1),adjust=False).mean()
    return (100-100/(1+rs/(rn+1e-10))).replace([np.inf,-np.inf],np.nan)

def _macd(s, f, ss, sig):
    e12=s.ewm(alpha=2/(f+1),adjust=False).mean(); e26=s.ewm(alpha=2/(ss+1),adjust=False).mean()
    return e12-e26

def _stoch_rsi(s, p, smooth):
    rv=_rsi(s,int(p)); rm,rx=rv.rolling(int(p)).min(),rv.rolling(int(p)).max()
    st=100*(rv-rm)/(rx-rm+1e-10)
    return st.ewm(span=int(smooth),adjust=False).mean()

def _stoch(h, l, c, p):
    hh=h.rolling(p).max(); ll=l.rolling(p).min()
    return 100*(c-ll)/(hh-ll+1e-10)

def _cci(h, l, c, p):
    tp=(h+l+c)/3; sma=tp.rolling(p).mean(); mad=(tp-sma).abs().rolling(p).mean()
    return (tp-sma)/(0.015*mad+1e-10)

def _williams(h, l, c, p):
    hh=h.rolling(p).max(); ll=l.rolling(p).min()
    return -100*(hh-c)/(hh-ll+1e-10)

def _bb(s, p, nstd):
    m=s.rolling(p).mean(); std=s.rolling(p).std()
    u=m+nstd*std; l=m-nstd*std
    return (s-l)/(u-l+1e-10)*100

def calc_ind(closes, ind, params, high=None, low=None):
    if ind == 'RSI': return _rsi(closes, int(params['p']))
    if ind == 'StochRSI': return _stoch_rsi(closes, params['p'], params['smooth'])
    if ind == 'MACD': return _macd(closes, params['f'], params['ss'], params['sig'])
    if ind == 'Stochastic': return _stoch(high, low, closes, int(params['p']))
    if ind == 'CCI': return _cci(high, low, closes, int(params['p']))
    if ind == 'WilliamsR': return _williams(high, low, closes, int(params['p']))
    if ind == 'BollingerBands': return _bb(closes, int(params['p']), params['numStd'])
    return None

def fetch_ohlcv(coin, tf_min, limit=300):
    sym_map = {'BTC':'BTC','ETH':'ETH','SOL':'SOL','BNB':'BNB','XRP':'XRP',
               'DOGE':'DOGE','AVAX':'AVAX','ADA':'ADA','DOT':'DOT','LINK':'LINK',
               'TAO':'TAO','SUI':'SUI','WLD':'WLD','ZEC':'ZEC','ENA':'ENA','TRX':'TRX',
               'ARB':'ARB','UNI':'UNI','AAVE':'AAVE','APT':'APT','BCH':'BCH','LTC':'LTC'}
    sym = sym_map.get(coin, coin[:3])
    try:
        url = f"https://min-api.cryptocompare.com/data/v2/histominute?fsym={sym}&tsym=USD&limit={limit}&aggregate={tf_min}"
        r = requests.get(url, timeout=15)
        data = r.json().get('Data',{}).get('Data',[])
        if not data: return None
        df = pd.DataFrame(data)
        df = df[['time','open','high','low','close','volumefrom']].rename(columns={'volumefrom':'volume'})
        df['time'] = pd.to_datetime(df['time'], unit='s')
        return df.set_index('time').sort_index()
    except Exception as e:
        log(f"  FETCH ERR {coin}: {e}"); return None

# === Exchange init ===
exchange = None
info = None

def init_exchange(key_hex):
    global exchange, info
    from hyperliquid.exchange import Exchange, LocalAccount
    from hyperliquid.info import Info
    from eth_keys import keys
    from eth_account import Account
    from eth_account.signers.local import LocalAccount as EthLocalAccount
    from eth_account.datastructures import SignedMessage
    from eth_account.messages import SignableMessage
    def _patched_sign(self, sm): return Account.sign_message(sm, private_key=self.key)
    EthLocalAccount.sign_message = _patched_sign
    pk = keys.PrivateKey(bytes.fromhex(key_hex))
    acct = Account.from_key(key_hex)
    local = LocalAccount(pk, acct)
    exchange = Exchange(local, base_url=HL_EX)
    info = Info(base_url=HL_INFO, skip_ws=True)
    log(f"Exchange ready | {local.address}")

def sz_to_contracts(coin, px, usd):
    if px is None or px <= 0: return 0
    if coin == 'BTC': return round(usd / px, 5)
    if coin == 'ETH': return round(usd / px, 3)
    if coin in ['BNB','SOL','ZEC','AVAX']: return round(usd / px, 2)
    return round(usd / px, 1)

def place_order(coin, is_buy, sz, px, reduce_only=False):
    if exchange is None: return None
    try:
        o = exchange.order(coin, is_buy, sz, px, {'limit': {'tif': 'Gtc'}}, reduce_only=reduce_only)
        if o and o.get('status') == 'ok':
            statuses = o.get('response',{}).get('data',{}).get('statuses',[])
            oid = ''
            for s in statuses:
                if isinstance(s, dict):
                    for k, v in s.items():
                        if isinstance(v, dict) and 'oid' in v:
                            oid = str(v['oid'])
            log(f"  {'BUY' if is_buy else 'SELL'} {sz} {coin} @ {px} [oid:{oid}]")
            return oid
        else:
            log(f"  ORDER ERR: {o}"); return None
    except Exception as e:
        log(f"  EX {e}"); return None

def place_tp_sl(coin, is_buy, entry_px, tp_pct, sl_pct, sz):
    if tp_pct > 0:
        tp_px = entry_px * (1 - tp_pct/100) if not is_buy else entry_px * (1 + tp_pct/100)
        place_order(coin, not is_buy, sz, round(tp_px, 4), reduce_only=True)
    if sl_pct > 0:
        sl_px = entry_px * (1 + sl_pct/100) if not is_buy else entry_px * (1 - sl_pct/100)
        place_order(coin, not is_buy, sz, round(sl_px, 4), reduce_only=True)

def set_leverage(coin):
    try: exchange.update_leverage(3, coin)
    except: pass

def cancel_oid(coin, oid):
    try: exchange.cancel(coin, int(oid))
    except: pass

def get_positions():
    try:
        state = info.user_state('0x14A809bc485F1a100b8946Dd5ae6477b4EB30D27')
        result = {}
        for p in state.get('assetPositions', []):
            pos = p['position']
            coin = pos['coin']
            sz = float(pos['szi'])
            if abs(sz) > 0:
                result[coin] = {
                    'sz': abs(sz),
                    'side': 'long' if sz > 0 else 'short',
                    'entryPx': float(pos['entryPx']),
                }
        return result
    except: return {}

def get_open_order_oids(coin):
    """Return list of OIDs for open orders on this coin."""
    try:
        orders = info.open_orders('0x14A809bc485F1a100b8946Dd5ae6477b4EB30D27')
        return [str(o['oid']) for o in orders if o['coin'] == coin]
    except: return []



def trailing_sl_scan(px, entry_px, side, trail_pct, st):
    """
    Trailing SL: activates when position is +trail_pct in profit.
    Then SL trails the price, always sitting trail_pct behind current price.
    For longs: SL = current_px * (1 - trail_pct). Moves UP as price goes up.
    For shorts: SL = current_px * (1 + trail_pct). Moves DOWN as price goes down.
    Returns (action, trail_sl_px, tracked_peak_trough)
    """
    trail_frac = trail_pct / 100
    if side == 'long':
        # Activation: price must be trail_pct ABOVE entry
        activation_px = entry_px * (1 + trail_pct / 100)
        if px < activation_px:
            return 'none', None, None
        if st.get('tsl_active') != 'long':
            # First activation: SL at entry + trail buffer (breakeven-ish)
            return 'activate', entry_px * (1 + trail_frac), px
        # Trailing: SL always trails current price by trail_pct
        current_peak = max(st.get('tsl_peak', entry_px), px)
        # For longs: new SL = current peak * (1 - trail_pct)
        new_sl = current_peak * (1 - trail_frac)
        last_sl = st.get('tsl_last', 0)
        # Only update if new SL is meaningfully better (higher, for longs)
        if new_sl > last_sl:
            return 'update', new_sl, current_peak
        return 'update', last_sl, current_peak
    else:  # short
        # Activation: price must be trail_pct BELOW entry
        activation_px = entry_px * (1 - trail_pct / 100)
        if px > activation_px:
            return 'none', None, None
        if st.get('tsl_active') != 'short':
            # First activation: SL at entry - trail buffer
            return 'activate', entry_px * (1 - trail_frac), px
        # Trailing: SL always trails current price by trail_pct
        current_trough = min(st.get('tsl_peak', entry_px), px)
        # For shorts: new SL = current trough * (1 + trail_pct)
        new_sl = current_trough * (1 + trail_frac)
        last_sl = st.get('tsl_last', 0)
        # Only update if new SL is meaningfully better (lower, for shorts)
        if new_sl < last_sl:
            return 'update', new_sl, current_trough
        return 'update', last_sl, current_trough

def trailing_scan(px, entry_px, side, trail_pct, fixed_tp_pct, st):
    """
    Returns (action, trail_tp_px):
      'none'     - nothing to do
      'activate' - price crossed activation threshold, place first trailing TP
      'update'   - trailing active, update TP to new trail level
      'exit'     - trailing TP hit, exit now
    """
    activation_pct = fixed_tp_pct + trail_pct  # e.g. 0.3+0.3=0.6% above entry for long
    trail_frac = trail_pct / 100

    if side == 'long':
        # Trailing activates when price rises to entry + activation_pct
        # Then trails the peak; exit if price drops trail% from peak
        activation_px = entry_px * (1 + activation_pct / 100)
        if px < activation_px:
            return 'none', None
        if st.get('trailing') != 'long':
            return 'activate', px * (1 - trail_frac)
        peak = max(st.get('peak', entry_px), px)
        trail_tp = peak * (1 - trail_frac)
        if px <= peak * (1 - trail_frac):
            return 'exit', trail_tp
        return 'update', trail_tp
    else:  # short
        # Trailing activates when price drops to entry - activation_pct (favorable move)
        # Then trails the low; exit if price rises trail% from the tracked low
        activation_px = entry_px * (1 - activation_pct / 100)
        if px > activation_px:
            return 'none', None
        if st.get('trailing') != 'short':
            return 'activate', px * (1 + trail_frac)
        trough = min(st.get('peak', entry_px), px)
        trail_tp = trough * (1 + trail_frac)
        if px >= trough * (1 + trail_frac):
            return 'exit', trail_tp
        return 'update', trail_tp

def scan():
    state = load_state()
    log(f"[STATE] loaded={len(state)} entries: {list(state.keys())}")
    portfolio = get_portfolio()
    mids = get_all_mids()
    positions = get_positions()
    log(f"=== PORTFOLIO: ${portfolio} | POSITIONS: {len(positions)} ===")

    for cfg in COINS:
        coin = cfg['coin']
        pair = coin

        px_str = mids.get(coin)
        if not px_str:
            for k in [coin, f"{coin}-PERP", f"{coin}USD"]:
                if k in mids: px_str = mids[k]; break
        if not px_str: log(f"  {coin}: no price"); continue
        px = float(px_str)

        # === EXISTING POSITION: trailing TP logic ===
        if coin in positions:
            pos = positions[coin]
            entry_px = pos['entryPx']
            pos_side = pos['side']
            pos_sz = pos['sz']
            is_buy = (pos_side == 'long')
            trail = cfg.get('trail', 0)
            fixed_tp = cfg['tp']

            # --- Trailing SL: moves SL up as profit increases ---
            trail_sl_pct = cfg.get('trail_sl', 0)
            if trail_sl_pct > 0:
                st = state.get(coin, {})
                tsl_action, tsl_px, tsl_peak = trailing_sl_scan(px, entry_px, pos_side, trail_sl_pct, st)
                if tsl_action == 'activate':
                    log(f"  TSL ACTIVATE {coin}: px={px} | trail_sl={round(tsl_px,4)} (+{trail_sl_pct}% profit)")
                    send_telegram(f"🔔 <b>TSL ACTIVATED</b>: {coin}\nPrice: {px:.4f}\nNew SL: {round(tsl_px,4)}\nProfit buffer: +{trail_sl_pct}%")
                    for oid in get_open_order_oids(coin): cancel_oid(coin, oid)
                    place_order(coin, not is_buy, pos_sz, round(tsl_px, 4), reduce_only=True)
                    st['tsl_active'] = pos_side; st['tsl_peak'] = tsl_peak; st['tsl_last'] = tsl_px
                    state[coin] = st
                elif tsl_action == 'update':
                    last_sl = st.get('tsl_last', 0)
                    if tsl_px and abs(tsl_px - last_sl) > 0.0001:
                        log(f"  TSL UPDATE {coin}: new_sl={round(tsl_px,4)} peak={round(tsl_peak,4)}")
                        send_telegram(f"📈 <b>TSL UPDATED</b>: {coin}\nNew SL: {round(tsl_px,4)}\nPeak: {round(tsl_peak,4)}")
                        for oid in get_open_order_oids(coin): cancel_oid(coin, oid)
                        place_order(coin, not is_buy, pos_sz, round(tsl_px, 4), reduce_only=True)
                    st['tsl_peak'] = tsl_peak; st['tsl_last'] = tsl_px
                    state[coin] = st

            # --- Trailing TP ---
            if trail > 0:
                st = state.get(coin, {})
                action, trail_tp_px = trailing_scan(px, entry_px, pos_side, trail, fixed_tp, st)

                if action == 'activate':
                    log(f"  TRAIL ACTIVATE {coin}: px={px} | trail_tp={round(trail_tp_px,4) if trail_tp_px else None}")
                    send_telegram(f"🎯 <b>TTP ACTIVATED</b>: {coin}\nPrice: {px:.4f}\nTrail TP: {round(trail_tp_px,4) if trail_tp_px else 'N/A'}")
                    for oid in get_open_order_oids(coin): cancel_oid(coin, oid)
                    place_order(coin, not is_buy, pos_sz, round(trail_tp_px, 4), reduce_only=True)
                    st['trailing'] = pos_side; st['peak'] = px; st['prev_tp'] = trail_tp_px
                    state[coin] = st
                elif action == 'update':
                    prev_tp = st.get('prev_tp', 0)
                    if prev_tp and abs(trail_tp_px - prev_tp) > 0.0001:
                        log(f"  TRAIL UPDATE {coin}: peak updated, new_tp={round(trail_tp_px,4)}")
                        for oid in get_open_order_oids(coin): cancel_oid(coin, oid)
                        place_order(coin, not is_buy, pos_sz, round(trail_tp_px, 4), reduce_only=True)
                    st['peak'] = px; st['prev_tp'] = trail_tp_px; state[coin] = st
                elif action == 'exit':
                    log(f"  TRAIL EXIT {coin}! px={px} hit trailing stop")
                    send_telegram(f"🛑 <b>TTP EXIT FIRED</b>: {coin}\nPrice: {px:.4f}\nTrail stop hit - position closed!")
                    for oid in get_open_order_oids(coin): cancel_oid(coin, oid)
                    place_order(coin, not is_buy, pos_sz, round(trail_tp_px, 4), reduce_only=True)
                    state.pop(coin, None)
                else:
                    log(f"  {coin}: {pos_side} | px={px} | entry={round(entry_px,4)} | trail pending...")
                save_state(state)
                continue
            else:
                log(f"  {coin}: {pos_side} | px={px} | entry={round(entry_px,4)}")
                continue

        # === NEW SIGNAL ===
        df = fetch_ohlcv(coin, cfg['tf'])
        if df is None: continue
        closes = df['close']; high = df['high']; low = df['low']
        ind_vals = calc_ind(closes, cfg['ind'], cfg['params'], high, low)
        if ind_vals is None or len(ind_vals) < 5 or ind_vals.isna().all(): continue
        v = float(ind_vals.iloc[-1])
        if np.isnan(v): continue
        upper = cfg['upper']; lower = cfg['lower']
        model = cfg['model']; direction = cfg['dir']
        signal = None
        if model == 'meanrev':
            if direction == 'long' and v < lower: signal = 'long'
            elif direction == 'short' and v > upper: signal = 'short'
        else:
            if direction == 'long' and v > upper: signal = 'long'
            elif direction == 'short' and v < lower: signal = 'short'

        if signal:
            sz = sz_to_contracts(coin, px, TRADE_SIZE)
            if sz < 0.0001: log(f"  {coin}: size {sz} too small"); continue
            log(f"  SIGNAL {coin}: {signal} | {cfg['ind']}={v:.1f} | px={px}")
            
            set_leverage(coin)
            oid = place_order(pair, signal == 'long', sz, round(px, 4))
            if oid:
                place_tp_sl(pair, signal == 'long', px, cfg['tp'], cfg['sl'], sz)
                state.pop(coin, None)  # clear trailing state on fresh entry
                save_state(state)
        else:
            log(f"  {coin}: hold | {cfg['ind']}={v:.1f}")

if __name__ == '__main__':
    if not PRIVATE_KEY:
        log("ERROR: No key"); sys.exit(1)
    log(f"=== 12-BOT LIVE | ${TRADE_SIZE}/coin | interval={INTERVAL}s | TRAILING TP ENABLED ===")
    init_exchange(PRIVATE_KEY)
    count = 0
    while True:
        count += 1
        log(f"=== SCAN #{count} ===")
        scan()
        log(f"=== SCAN #{count} DONE | sleeping {INTERVAL}s ===")
        time.sleep(INTERVAL)

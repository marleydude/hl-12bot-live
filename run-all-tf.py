#!/usr/bin/env python3
"""BTC + ETH + SOL multi-timeframe walkforward"""
import sys, json, time, itertools, random, math
import numpy as np, pandas as pd

DATA_DIR = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data'
OUT_FILE = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/multi_tf_results.json'

def resample(candles, ms):
    by_id = {}
    for c in candles:
        bid = c['timestamp'] // ms
        if bid not in by_id:
            by_id[bid] = dict(timestamp=bid*ms, open=c['open'], high=c['high'], low=c['low'], close=c['close'], volume=c['volume'])
        else:
            b = by_id[bid]
            b['high'] = max(b['high'], c['high'])
            b['low'] = min(b['low'], c['low'])
            b['close'] = c['close']
            b['volume'] += c['volume']
    return sorted(by_id.values(), key=lambda x: x['timestamp'])

# ── Indicators ───────────────────────────────────────────────────────────────
def _rsi(s, p):
    d = s.diff().clip(lower=0)
    rs = d.ewm(alpha=2/(p+1), adjust=False).mean()
    rn = (-s.diff().clip(upper=0)).ewm(alpha=2/(p+1), adjust=False).mean()
    return (100 - 100/(1 + rs/(rn+1e-10))).replace([np.inf,-np.inf], np.nan)

def _atr(h, l, c, p):
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=2/(p+1), adjust=False).mean()

def _macd(s, f=12, ss=26, sig=9):
    e12=s.ewm(alpha=2/(f+1), adjust=False).mean(); e26=s.ewm(alpha=2/(ss+1), adjust=False).mean()
    macd=e12-e26; signal=macd.ewm(alpha=2/(sig+1), adjust=False).mean()
    return pd.DataFrame({'macd':macd,'signal':signal,'hist':macd-signal}, index=s.index)

def _adx(h, l, c, p):
    plus_dm = h.diff().clip(lower=0); minus_dm = (-l.diff()).clip(lower=0)
    plus_dm = plus_dm.where(plus_dm > minus_dm, 0.); minus_dm = minus_dm.where(minus_dm > plus_dm, 0.)
    tr = _atr(h,l,c,1)
    plus_di = 100*plus_dm.ewm(alpha=1/p, adjust=False).mean()/tr
    minus_di = 100*minus_dm.ewm(alpha=1/p, adjust=False).mean()/tr
    dx = 100*(plus_di-minus_di).abs()/(plus_di+minus_di+1e-10)
    return dx.ewm(alpha=1/p, adjust=False).mean()

def _kst(s, r1=10, r2=15, r3=20, r4=30, s_=10, sig=9):
    kst = (s.pct_change(r1)*100).rolling(s_).mean()*1+(s.pct_change(r2)*100).rolling(s_).mean()*2+(s.pct_change(r3)*100).rolling(s_).mean()*3+(s.pct_change(r4)*100).rolling(s_).mean()*4
    return kst - kst.rolling(sig).mean()

def _lorentzian(h, l, c,
                f1_p=14, f2_ema1=10, f2_ema2=21, f2_sig=9,
                f3_p=20, f4_p=14, f5_p=9,
                lookback=200, k=8, n_forward=4):
    """
    Lorentzian Classification — faithful port of jdehorty's PineScript.
    Features: RSI(14), WaveTrend(10,21,9), CCI(20), ADX(14), RSI(9).
    All features normalized to [0,1] before Lorentzian distance calc.

    Training label: +1 if close[4] > close[0], -1 if close[4] < close[0], else 0.
    Positive output = bullish prediction.
    """
    n = len(c)
    k = min(k, lookback - 1)
    n_f = max(4, n_forward)

    # ── Feature 1: RSI ────────────────────────────────────────────────
    delta = c.diff()
    gain = delta.clip(lower=0); loss = (-delta.clip(upper=0))
    rs = gain.ewm(alpha=1/f1_p, adjust=False).mean() / \
         (loss.ewm(alpha=1/f1_p, adjust=False).mean() + 1e-10)
    rsi = (100 - 100/(1 + rs)).replace([np.inf,-np.inf], np.nan)

    # ── Feature 2: Wave Trend ───────────────────────────────────────
    # WT = EMA(ema(hlc3, ema1), ema2) difference, signal = EMA(WT, sig)
    hlc3 = (h + l + c) / 3.0
    ema1 = hlc3.ewm(span=f2_ema1, adjust=False).mean()
    ema2 = hlc3.ewm(span=f2_ema2, adjust=False).mean()
    wt    = ema1 - ema2
    wt_ema = wt.ewm(span=f2_sig, adjust=False).mean()
    wt_line  = wt     # raw WT (ema1 - ema2)
    wt_sig   = wt_ema # signal line
    # Normalize WT: typical range roughly [-50, 50]
    wt_norm = ((wt_line + 50) / 100.0).clip(0, 1)


    # ── Feature 3: CCI ──────────────────────────────────────────────
    tp = (h + l + c) / 3.0
    tp_sma = tp.rolling(f3_p).mean()
    mad = tp.rolling(f3_p).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    cci_raw = (tp - tp_sma) / (0.015 * mad + 1e-10)
    cci_norm = ((cci_raw + 200) / 400.0).clip(0, 1)

    # ── Feature 4: ADX ──────────────────────────────────────────────
    plus_dm = h.diff().clip(lower=0).where(h.diff() > (-l.diff()), 0.)
    minus_dm = (-l.diff()).clip(lower=0).where((-l.diff()) > h.diff(), 0.)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    adx_tr = tr.ewm(alpha=2/(f4_p+1), adjust=False).mean()
    plus_di  = 100 * plus_dm.ewm(alpha=1/f4_p, adjust=False).mean() / adx_tr
    minus_di = 100 * minus_dm.ewm(alpha=1/f4_p, adjust=False).mean() / adx_tr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    adx_raw = dx.ewm(alpha=1/f4_p, adjust=False).mean()
    adx_norm = (adx_raw / 100.0).clip(0, 1)

    # ── Feature 5: RSI(9) ───────────────────────────────────────────
    rs9 = gain.ewm(alpha=1/f5_p, adjust=False).mean() / \
          (loss.ewm(alpha=1/f5_p, adjust=False).mean() + 1e-10)
    rsi9 = (100 - 100/(1 + rs9)).replace([np.inf,-np.inf], np.nan)
    rsi9_norm = (rsi9 / 100.0).clip(0, 1)

    # ── Normalize RSI to [0, 1] ───────────────────────────────────
    rsi_norm = (rsi / 100.0).clip(0, 1)

    # ── Training labels: +1 LONG, -1 SHORT, 0 NEUTRAL ──────────────
    # PineScript: y_train_series = src[4] < src[0] ? short : src[4] > src[0] ? long : neutral
    c_vals = c.values
    labels = np.full(n, 0, dtype=np.int32)
    for i in range(n_f, n):
        if c_vals[i] > c_vals[i - n_f]: labels[i] =  1
        elif c_vals[i] < c_vals[i - n_f]: labels[i] = -1
        else: labels[i] = 0

    # ── Lorentzian KNN (ANN algorithm) ────────────────────────────────
    # Iterate every 4 bars (i%4==0) to ensure chronological diversity
    # Maintain predictions[] and distances[] arrays of max size k
    # When size > k: evict from position round(k*3/4) (lower 25% of array)

    f1v = rsi_norm.values;   f2v = wt_norm.values
    f3v = cci_norm.values;   f4v = adx_norm.values;  f5v = rsi9_norm.values

    result = np.full(n, np.nan)
    start_i = lookback  # first valid bar to compute

    for i in range(start_i, n - n_f):
        feat_i = np.array([f1v[i], f2v[i], f3v[i], f4v[i], f5v[i]])
        if np.any(np.isnan(feat_i)): continue

        up_dists, dn_dists = [], []

        # Search neighbors with i%4 spacing (chronological diversity)
        for j in range(i - lookback + 1, i):
            if j < 0 or (i - j) % 4 != 0: continue
            feat_j = np.array([f1v[j], f2v[j], f3v[j], f4v[j], f5v[j]])
            if np.any(np.isnan(feat_j)): continue
            # Lorentzian distance = ln(1 + Σ|f_i - f_j|)
            d = float(np.log1p(np.abs(feat_i - feat_j).sum()))
            if labels[j] == 1 and len(up_dists) < k: up_dists.append(d)
            elif labels[j] == -1 and len(dn_dists) < k: dn_dists.append(d)

        if up_dists and dn_dists:
            denom = np.mean(up_dists) + np.mean(dn_dists) + 1e-10
            result[i] = (np.mean(dn_dists) - np.mean(up_dists)) / denom

    return pd.Series(result, index=c.index)

def _binary_classifier(h, l, c, v,
                    mom_p=17, vol_p=16, trend_p=21, osc_p=32, vel_p=28,
                    res_fac=2.4, res_p=6,
                    adaptation_rate=0.15,
                    bias_node=1.0,
                    w_mom=1, w_vol=4, w_trend=1, w_osc=2, w_vel=5, w_res=4):
    """
    Binary Classifier — online gradient-descent learning with sigmoid activation.
    Faithful port of jdehorty v6.
    Features: momentum(RSI>50), volatility(CCI crossover), trend(DMI), 
              oscillation(Aroon), velocity(EMA), resistance(Supertrend).
    Target: market_direction = standardize_data(close) > 0.
    Output: (final_prediction - 0.5) * 2  →  range [-1, 1]  (positive = bullish).
    """
    n = len(c)
    cv = c.values.copy(); hv = h.values.copy(); lv = l.values.copy()

    # ── Shifted close (close[1] in PineScript) ────────────────────────
    cv_prev = np.concatenate([[cv[0]], cv[:-1]])

    # ── Feature 1: Momentum (RSI > 50) ──────────────────────────────
    delta = cv - cv_prev
    gain = np.clip(delta, 0, None); loss = np.clip(-delta, 0, None)
    rs_arr = np.zeros(n)
    alpha = 1/mom_p
    e_gain = gain.copy(); e_loss = loss.copy()
    for i in range(1, n):
        e_gain[i] = alpha*gain[i] + (1-alpha)*e_gain[i-1]
        e_loss[i] = alpha*loss[i] + (1-alpha)*e_loss[i-1]
    rs_arr = e_gain / (e_loss + 1e-10)
    rsi_vals = 100 - 100/(1 + rs_arr)
    f1 = (rsi_vals > 50).astype(float)

    # ── Feature 2: Volatility (CCI — crossover 100 / crossunder -100) ──
    tp_vals = (hv + lv + cv) / 3.0
    cci_vals = np.full(n, np.nan)
    for i in range(vol_p-1, n):
        window = tp_vals[i-vol_p+1:i+1]
        sma = window.mean()
        mad = np.abs(window - sma).mean()
        cci_vals[i] = (tp_vals[i] - sma) / (0.015 * mad + 1e-10)
    # Persistent: 1.0 on CCI > 100 crossover, 0.0 on CCI < -100 crossunder, else 0.5
    f2 = np.full(n, 0.5)
    for i in range(1, n):
        if cci_vals[i] > 100 and cci_vals[i-1] <= 100:
            f2[i] = 1.0
        elif cci_vals[i] < -100 and cci_vals[i-1] >= -100:
            f2[i] = 0.0
        else:
            f2[i] = f2[i-1]  # persist prior state

    # ── Feature 3: Trend (DMI+ > DMI-) ──────────────────────────────
    plus_dm = np.clip(hv - np.concatenate([[hv[0]], hv[:-1]]), 0, None)
    minus_dm = np.clip(lv - np.concatenate([[lv[0]], lv[:-1]]), 0, None)
    tr_arr = np.maximum(hv - lv, np.maximum(np.abs(hv - cv_prev), np.abs(lv - cv_prev)))
    adx_tr = np.zeros(n)
    alpha_tr = 2/(trend_p+1)
    adx_tr[0] = tr_arr[:trend_p].mean() if n >= trend_p else tr_arr.mean()
    for i in range(1, n):
        adx_tr[i] = alpha_tr*tr_arr[i] + (1-alpha_tr)*adx_tr[i-1]
    ep_plus = plus_dm.copy(); ep_minus = minus_dm.copy()
    alpha_dm = 1/trend_p
    for i in range(1, n):
        ep_plus[i] = alpha_dm*plus_dm[i] + (1-alpha_dm)*ep_plus[i-1]
        ep_minus[i] = alpha_dm*minus_dm[i] + (1-alpha_dm)*ep_minus[i-1]
    plus_di = 100 * ep_plus / (adx_tr + 1e-10)
    minus_di = 100 * ep_minus / (adx_tr + 1e-10)
    f3 = (plus_di > minus_di).astype(float)

    # ── Feature 4: Oscillation (Aroon — highest/lowest position) ──────
    f4 = np.zeros(n)
    for i in range(osc_p-1, n):
        start = i - osc_p + 1
        h_idx = np.argmax(hv[start:i+1])
        l_idx = np.argmin(lv[start:i+1])
        aroon_up = ((osc_p - h_idx) / osc_p) * 100
        aroon_dn = ((osc_p - l_idx) / osc_p) * 100
        f4[i] = 1.0 if aroon_up > aroon_dn else 0.0

    # ── Feature 5: Velocity (EMA fast > slow) ───────────────────────
    ema_fast = np.zeros(n); ema_slow = np.zeros(n)
    alpha_f = 2/(vel_p+1); alpha_s = 2/(max(vel_p-10,1)+1)
    ema_fast[0] = cv[0]; ema_slow[0] = cv[0]
    for i in range(1, n):
        ema_fast[i] = alpha_f*cv[i] + (1-alpha_f)*ema_fast[i-1]
        ema_slow[i] = alpha_s*cv[i] + (1-alpha_s)*ema_slow[i-1]
    f5 = (ema_fast > ema_slow).astype(float)

    # ── Feature 6: Resistance (Supertrend direction) ─────────────────
    p_atr = np.zeros(n)
    alpha_atr = 2/(res_p+1)
    for i in range(1, n):
        tr_i = max(hv[i]-lv[i], abs(hv[i]-cv_prev[i]), abs(lv[i]-cv_prev[i]))
        p_atr[i] = alpha_atr*tr_i + (1-alpha_atr)*p_atr[i-1]
    hl2 = (hv + lv) / 2.0
    upper = hl2 + res_fac * p_atr
    lower = hl2 - res_fac * p_atr
    in_up = True; dir_arr = np.full(n, -1.0)
    for i in range(1, n):
        if cv[i] > upper[i-1]: in_up = True
        elif cv[i] < lower[i-1]: in_up = False
        dir_arr[i] = -1.0 if in_up else 1.0
    f6 = (dir_arr == -1.0).astype(float)

    # ── Target: market_direction = standardize_data(close) > 0 ──────────
    # standardize_data = (close - SMA) / stdev
    adp = max(vol_p, 3)
    market_dir = np.zeros(n)
    for i in range(adp-1, n):
        window = cv[i-adp+1:i+1]
        mean_b = window.mean(); std_b = window.std(ddof=0)
        market_dir[i] = 1.0 if (cv[i] - mean_b) / (std_b + 1e-10) > 0 else 0.0

    # ── Online Learning: Forward + Backward Pass ───────────────────────
    # State variables (equivalent to PineScript `var`)
    adj_mom = 0.0; adj_vol = 0.0; adj_trend = 0.0
    adj_osc = 0.0; adj_vel = 0.0; adj_res = 0.0

    ai_pred = np.full(n, 0.0)

    for i in range(adp, n):
        if np.isnan(cv[i]) or np.isnan(hv[i]) or np.isnan(lv[i]): continue

        # Current adapted weights
        c_mom = w_mom + adj_mom
        c_vol = w_vol + adj_vol
        c_trend = w_trend + adj_trend
        c_osc = w_osc + adj_osc
        c_vel = w_vel + adj_vel
        c_res = w_res + adj_res

        # Forward pass: sigmoid
        neural_in = (bias_node + c_mom * f1[i] + c_vol * f2[i] +
                     c_trend * f3[i] + c_osc * f4[i] +
                     c_vel * f5[i] + c_res * f6[i])
        initial_pred = 1.0 / (1.0 + np.exp(-np.clip(neural_in, -500, 500)))

        # Backward pass: gradient descent
        pred_grad = initial_pred - market_dir[i]
        adj_mom   = adj_mom   - adaptation_rate * pred_grad * f1[i]
        adj_vol   = adj_vol   - adaptation_rate * pred_grad * f2[i]
        adj_trend = adj_trend - adaptation_rate * pred_grad * f3[i]
        adj_osc   = adj_osc   - adaptation_rate * pred_grad * f4[i]
        adj_vel   = adj_vel   - adaptation_rate * pred_grad * f5[i]
        adj_res   = adj_res   - adaptation_rate * pred_grad * f6[i]

        # Final prediction with adapted weights
        neural_in2 = (bias_node + c_mom * f1[i] + c_vol * f2[i] +
                      c_trend * f3[i] + c_osc * f4[i] +
                      c_vel * f5[i] + c_res * f6[i])
        final_pred = 1.0 / (1.0 + np.exp(-np.clip(neural_in2, -500, 500)))

        # Transform to bipolar [-1, 1]
        ai_pred[i] = (final_pred - 0.5) * 2.0

    return pd.Series(ai_pred, index=c.index)


def _zf_wavelet(h, l, c,
                short_len=15, long_len=54, smooth_len=3, norm_lb=3, atr_len=9,
                use_wavelet=True, noise_red=True, wn_min=3, wn_max=30):
    """
    ZF Wavelet Trend Pattern Recognition — high-pass filter with noise reduction.
    Signal: positive = bullish, negative = bearish.
    """
    n = len(c)
    cv = c.values; hv = h.values; lv = l.values

    # ── ATR ─────────────────────────────────────────────────────────
    tr_arr = np.zeros(n)
    for i in range(1, n):
        tr_arr[i] = max(hv[i]-lv[i], abs(hv[i]-cv[i-1]), abs(lv[i]-cv[i-1]))
    atr_vals = np.zeros(n)
    alpha_a = 2/(atr_len+1)
    atr_vals[0] = tr_arr[:atr_len].mean() if n >= atr_len else tr_arr.mean()
    for i in range(1, n):
        atr_vals[i] = alpha_a*tr_arr[i] + (1-alpha_a)*atr_vals[i-1]

    # ── High-pass filter ────────────────────────────────────────────
    pi = 3.14159265359

    def hp_filter(src, length):
        alpha = (1 - math.sin(2*pi / length)) / math.cos(2*pi / length)
        hp = np.zeros(len(src))
        for i in range(1, len(src)):
            hp[i] = (1 - alpha/2) * (src[i] - src[i-1]) + (1 - alpha) * hp[i-1]
        # Final smoothing
        smoothed = np.zeros(len(src))
        alpha_s = 2/(smooth_len+1)
        smoothed[0] = hp[0]
        for i in range(1, len(src)):
            smoothed[i] = alpha_s*hp[i] + (1-alpha_s)*smoothed[i-1]
        return smoothed

    def ema(src, length):
        ema_vals = np.zeros(len(src))
        alpha_e = 2/(length+1)
        ema_vals[0] = src[0]
        for i in range(1, len(src)):
            ema_vals[i] = alpha_e*src[i] + (1-alpha_e)*ema_vals[i-1]
        return ema_vals

    if use_wavelet:
        fast = hp_filter(cv, short_len)
        slow = hp_filter(cv, long_len)
    else:
        fast = ema(cv, short_len)
        slow = ema(cv, long_len)

    scale_ratio = long_len / short_len
    raw_signal = (fast - slow) * scale_ratio

    # ── ATR-adjusted + normalized ───────────────────────────────────
    result = np.full(n, 0.0)
    for i in range(norm_lb, n):
        sig = raw_signal[i]
        atr_adj = sig / max(atr_vals[i] * scale_ratio, 0.001)
        window = np.abs(raw_signal[max(i-norm_lb+1,0):i+1])
        abs_max = window.max() if len(window) > 0 else 1.0
        norm = atr_adj / max(abs_max, 0.001)
        result[i] = max(-1.0, min(1.0, norm))

    return pd.Series(result, index=c.index)


def _dpo(s, p):
    return s.shift(int(p//2+1)) - s.rolling(p).mean()

def _fisher(h, l, p):
    hl = (h.rolling(p).max()+l.rolling(p).min())/2
    val = 0.66*(h-hl)/(hl+1e-10)
    fish = val.clip(-0.999,0.999).replace(0,np.nan).ewm(alpha=0.1, adjust=False).mean()
    return 0.5*(2*fish - fish.shift(1))

def _supertrend(h, l, c, p, m):
    p=int(p); m=float(m); hl2=(h+l)/2; tr=_atr(h,l,c,p)
    upper=hl2+m*tr; lower=hl2-m*tr
    in_up=pd.Series(True, index=h.index); st=pd.Series(np.nan, index=h.index)
    for i in range(1,len(h)):
        if pd.isna(upper.iloc[i]): continue
        if c.iloc[i]>upper.iloc[i-1]: in_up.iloc[i]=True
        elif c.iloc[i]<lower.iloc[i-1]: in_up.iloc[i]=False
        else: in_up.iloc[i]=in_up.iloc[i-1]
        st.iloc[i]=upper.iloc[i] if in_up.iloc[i] else lower.iloc[i]
    return st

def _chandelier(h, l, c, p):
    p=int(p); up=h.rolling(p).max()-_atr(h,l,c,p); down=l.rolling(p).min()+_atr(h,l,c,p)
    trend=pd.Series(1, index=h.index)
    for i in range(p,len(h)):
        if c.iloc[i-p]<up.iloc[i-p]: trend.iloc[i]=-1
        elif c.iloc[i-p]>down.iloc[i-p]: trend.iloc[i]=1
        else: trend.iloc[i]=trend.iloc[i-1]
    return up.where(trend==1, down)

def _bb(s, p, n):
    mid=s.rolling(p).mean(); std=s.rolling(p).std()
    return (s-mid+n*std)/(2*n*std+1e-10)

def _kc(h, l, c, p, n):
    mid=c.rolling(p).mean()
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    kc_atr=tr.ewm(alpha=2/(p+1), adjust=False).mean()
    return {'upper':mid+n*kc_atr,'middle':mid,'lower':mid-n*kc_atr}

def _ppo(s, f=12, ss=26, sig=9):
    fast=s.ewm(alpha=2/(f+1), adjust=False).mean()
    slow=s.ewm(alpha=2/(ss+1), adjust=False).mean()
    ppo=(fast-slow)/slow*100
    signal=ppo.ewm(alpha=2/(sig+1), adjust=False).mean()
    return pd.DataFrame({'ppo':ppo,'signal':signal,'hist':ppo-signal}, index=s.index)

def _ichimoku(h, l, c, p1=9, p2=26):
    h9=h.rolling(p1).max(); l9=l.rolling(p1).min()
    h26=h.rolling(p2).max(); l26=l.rolling(p2).min()
    tenkan=(h9+l9)/2; kijun=(h26+l26)/2
    span_a=((tenkan+kijun)/2).shift(p2)
    span_b=((h.rolling(52).max()+l.rolling(52).min())/2).shift(p2)
    return (span_a+span_b)/2

def _donchian_bo(h, l, c, p):
    """Donchian Breakout Signal. +1=long breakout, -1=short breakout."""
    hh = h.rolling(p).max()
    ll = l.rolling(p).min()
    mid = (hh + ll) / 2
    # Signal: +1 if close > upper band, -1 if close < lower band
    sig = np.where(c > hh.shift(), 1.0, np.where(c < ll.shift(), -1.0, 0.0))
    return pd.Series(sig, index=c.index)


def _fib(c, p):
    p=int(p); low=c.rolling(p).min(); high=c.rolling(p).max()
    return (c-low)/(high-low+1e-10)

def _williams(s, p):
    p=int(p); hh=s.rolling(p).max(); ll=s.rolling(p).min()
    return -100+200*(s-hh)/(hh-ll+1e-10)

def _psar(h, l, c, p):
    p=float(p); af=p; psar_val=float(c.iloc[0])
    up=True; ph=float(h.iloc[0]); pl=float(l.iloc[0])
    result=[]
    for i in range(len(h)):
        if i<2: result.append(float(c.iloc[i])); continue
        psar_new=psar_val+af*(ph-psar_val) if up else psar_val-af*(psar_val-pl)
        if up and h.iloc[i]>ph: ph=float(h.iloc[i]); af=min(af+p,0.2)
        elif not up and l.iloc[i]<pl: pl=float(l.iloc[i]); af=min(af+p,0.2)
        if (up and l.iloc[i]<psar_new) or (not up and h.iloc[i]>psar_new):
            up=not up; af=p; psar_new=ph if up else pl
            if up: pl=min(pl,float(l.iloc[i]))
            else: ph=max(ph,float(h.iloc[i]))
        else:
            if up: pl=min(pl,float(l.iloc[i]))
            else: ph=max(ph,float(h.iloc[i]))
        psar_val=psar_new; result.append(psar_val)
    return pd.Series(result, index=h.index)

def _ttm(h, l, c, v, bb_p, bb_n, kc_p, kc_n):
    bb_p=int(bb_p); bb_n=float(bb_n); kc_p=int(kc_p); kc_n=float(kc_n)
    mid=c.rolling(bb_p).mean(); std=c.rolling(bb_p).std()
    bb_u=mid+bb_n*std; bb_l=mid-bb_n*std
    kc_mid=c.rolling(kc_p).mean()
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    kc_atr=tr.ewm(alpha=2/(kc_p+1), adjust=False).mean()
    kc_u=kc_mid+kc_n*kc_atr; kc_l=kc_mid-kc_n*kc_atr
    squeezed=(bb_l>kc_l)&(bb_u<kc_u)
    return (mid-kc_mid).where(squeezed, 0.0)

# ── NEW: TV Editor's Choice Implementations ─────────────────────────────────

def _ema(s, p): return s.ewm(span=p, adjust=False).mean()

def _wavetrend(h, l, c, ap, chlen, ob, os):
    ap = int(ap); chlen = int(chlen)
    src = (h + l + c) / 3.0
    esa = _ema(src, ap)
    d = _ema((src - esa).abs(), ap)
    ci = (src - esa) / (0.015 * d + 1e-10)
    tci = _ema(ci, chlen)
    return tci - _ema(tci, 4)

def _qqe(s, rsi_p, sf, qqe_mult):
    rsi_val = _rsi(s, int(rsi_p))
    rsi_ma = rsi_val.ewm(span=int(sf), adjust=False).mean()
    rsi_tr = rsi_ma.diff().abs().ewm(span=int(sf), adjust=False).mean()
    dar = float(qqe_mult) * rsi_tr.shift(1)
    up_trend = pd.Series(np.nan, index=rsi_ma.index)
    dn_trend = pd.Series(np.nan, index=rsi_ma.index)
    newshort = rsi_ma + dar
    newlong = rsi_ma - dar
    up_trend.iloc[0], dn_trend.iloc[0] = newlong.iloc[0], newshort.iloc[0]
    for i in range(1, len(rsi_ma)):
        up_trend.iloc[i] = max(up_trend.iloc[i-1], newlong.iloc[i]) if rsi_ma.iloc[i] > up_trend.iloc[i-1] else newlong.iloc[i]
        dn_trend.iloc[i] = min(dn_trend.iloc[i-1], newshort.iloc[i]) if rsi_ma.iloc[i] < dn_trend.iloc[i-1] else newshort.iloc[i]
    qqe_line = up_trend.where(rsi_ma > up_trend.shift(1), dn_trend)
    return rsi_ma - qqe_line

def _aroon(h, l, p):
    p = int(p)
    up = h.rolling(p).apply(lambda x: x[::-1].argmax() / (p-1) * 100, raw=True)
    dn = l.rolling(p).apply(lambda x: x[::-1].argmin() / (p-1) * 100, raw=True)
    return up - dn

def _mfi(h, l, c, v, p):
    tp = (h + l + c) / 3
    mf = tp * v
    d = mf.diff()
    p_mf = d.clip(lower=0).rolling(int(p)).sum()
    n_mf = d.clip(upper=0).abs().rolling(int(p)).sum()
    return 100 - 100 / (1 + p_mf / (n_mf + 1e-10))

def _cmf(h, l, c, v, p):
    mfm = ((c - l) - (h - c)) / (h - l + 1e-10)
    return (mfm * v).rolling(int(p)).sum() / (v.rolling(int(p)).sum() + 1e-10)

def _vortex(h, l, c, p):
    p = int(p)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1).rolling(p).sum()
    v_pos = (h - l.shift()).abs().rolling(p).sum() / tr
    v_neg = (l - h.shift()).abs().rolling(p).sum() / tr
    return v_pos - v_neg

def _stoch_rsi(s, p, smooth, dsmooth):
    rsi_val = _rsi(s, int(p))
    r_min, r_max = rsi_val.rolling(int(p)).min(), rsi_val.rolling(int(p)).max()
    stoch = 100 * (rsi_val - r_min) / (r_max - r_min + 1e-10)
    return stoch.ewm(span=int(smooth), adjust=False).mean()

def _coppock(s, r1, r2, ema_p):
    return (s.pct_change(int(r1)) + s.pct_change(int(r2))).ewm(span=int(ema_p), adjust=False).mean()

def _trix(s, p, sig_p):
    e1 = _ema(s, int(p))
    e2 = _ema(e1, int(p))
    e3 = _ema(e2, int(p))
    t = e3.pct_change() * 100
    return t - t.ewm(span=int(sig_p), adjust=False).mean()

def _ultimate_osc(h, l, c, p1, p2, p3):
    pc = c.shift()
    tr = pd.concat([h-l, (h-pc).abs(), (l-pc).abs()], axis=1).max(axis=1)
    bp = c - pd.concat([l, pc], axis=1).min(axis=1)
    def rel_avg(p): return bp.rolling(p).sum() / tr.rolling(p).sum()
    return 100 * (4*rel_avg(int(p1)) + 2*rel_avg(int(p2)) + rel_avg(int(p3))) / 7

INDICATORS = {
    'RSI':         ({'p':(5,30,2)},              lambda df,p: _rsi(df.close, int(p['p']))),
    'CCI':          ({'p':(5,30,2)},               lambda df,p: (df.close-df.close.rolling(int(p['p'])).mean())/(0.015*df.close.rolling(int(p['p'])).std().replace(0,np.nan))),
    'StochK':      ({'p':(5,30,2)},               lambda df,p: 100*(df.close-df.low.rolling(int(p['p'])).min())/(df.high.rolling(int(p['p'])).max()-df.low.rolling(int(p['p'])).min()+1e-10)),
    'StochD':      ({'p':(5,30,2)},               lambda df,p: 100*(df.close-df.low.rolling(int(p['p'])).min())/(df.high.rolling(int(p['p'])).max()-df.low.rolling(int(p['p'])).min()+1e-10).rolling(3).mean()),
    'ADX':          ({'p':(7,30,2)},                lambda df,p: _adx(df.high, df.low, df.close, int(p['p']))),
    'KST':          ({'r1':(5,20,5),'r2':(10,25,5),'r3':(15,30,5),'r4':(20,40,5),'s_':(5,15,2),'sig':(5,15,2)},
                                                           lambda df,p: _kst(df.close, int(p['r1']), int(p['r2']), int(p['r3']), int(p['r4']), int(p['s_']), int(p['sig']))),
    'DPO':          ({'p':(10,40,5)},              lambda df,p: _dpo(df.close, int(p['p']))),
    'Fisher':       ({'p':(10,30,5)},              lambda df,p: _fisher(df.high, df.low, int(p['p']))),
    'Supertrend':  ({'p':(7,20,1),'m':(10,40,5)}, lambda df,p: _supertrend(df.high, df.low, df.close, int(p['p']), p['m']/10)),
    'Chandelier':  ({'p':(15,40,5)},              lambda df,p: _chandelier(df.high, df.low, df.close, int(p['p']))),
    'ATR':          ({'p':(5,30,2)},               lambda df,p: _atr(df.high, df.low, df.close, int(p['p']))),
    'Momentum':    ({'p':(5,30,2)},              lambda df,p: df.close.diff(int(p['p']))),
    'ROC':           ({'p':(5,30,2)},               lambda df,p: df.close.pct_change(int(p['p']))*100),
    'WilliamsR':    ({'p':(5,30,2)},               lambda df,p: _williams(df.close, int(p['p']))),
    # MACD with tunable fast/slow/signal
    'MACDHist':    ({'f':(8,20,4),'ss':(20,40,5),'sig':(5,15,2)},
                                                            lambda df,p: _macd(df.close, int(p['f']), int(p['ss']), int(p['sig']))['hist']),
    'MACDSignal': ({'f':(8,20,4),'ss':(20,40,5),'sig':(5,15,2)},
                                                            lambda df,p: _macd(df.close, int(p['f']), int(p['ss']), int(p['sig']))['signal']),
    'MACD':         ({'f':(8,20,4),'ss':(20,40,5),'sig':(5,15,2)},
                                                            lambda df,p: _macd(df.close, int(p['f']), int(p['ss']), int(p['sig']))['macd']),
    # AO with tunable fast/slow
    'AO':           ({'fast':(3,15,2),'slow':(15,40,5)},
                                                            lambda df,p: (df.high+df.low).rolling(int(p['fast'])).mean()-(df.high+df.low).rolling(int(p['slow'])).mean()),
    # PPO with tunable fast/slow/signal
    'PPO':          ({'f':(8,20,4),'ss':(20,40,5),'sig':(5,15,2)},
                                                            lambda df,p: _ppo(df.close, int(p['f']), int(p['ss']), int(p['sig']))['ppo']),
    'PPOSignal':   ({'f':(8,20,4),'ss':(20,40,5),'sig':(5,15,2)},
                                                            lambda df,p: _ppo(df.close, int(p['f']), int(p['ss']), int(p['sig']))['signal']),
    'PPOHist':     ({'f':(8,20,4),'ss':(20,40,5),'sig':(5,15,2)},
                                                            lambda df,p: _ppo(df.close, int(p['f']), int(p['ss']), int(p['sig']))['hist']),
    # Bollinger Bands with tunable period and std mult
    'BB_PctB':     ({'p':(10,50,5),'n':(1,4,1)},   lambda df,p: _bb(df.close, int(p['p']), int(p['n']))),
    # Keltner Channel
    'KC_Upper':   ({'p':(10,40,5),'n':(1,4,1)},    lambda df,p: _kc(df.high, df.low, df.close, int(p['p']), float(p['n']))['upper']),
    'KC_Lower':   ({'p':(10,40,5),'n':(1,4,1)},    lambda df,p: _kc(df.high, df.low, df.close, int(p['p']), float(p['n']))['lower']),
    'KC_Middle':  ({'p':(10,40,5),'n':(1,4,1)},    lambda df,p: _kc(df.high, df.low, df.close, int(p['p']), float(p['n']))['middle']),
    # VWAP with tunable window
    'VWAP':         ({'p':(1,30,5)},               lambda df,p: (df.high+df.low+df.close).rolling(int(p['p'])).mean()),
    # Donchian Channel Width (original)
    'Donchian':    ({'p':(10,60,10)},             lambda df,p: (df.high.rolling(int(p['p'])).max()-df.low.rolling(int(p['p'])).min())/(df.high.rolling(int(p['p'])).max()+1e-10)),
    # Donchian Breakout Signal (1=long breakout, -1=short breakout)
    'DonchianBO':  ({'p':(10,60,10)},             lambda df,p: _donchian_bo(df.high, df.low, df.close, int(p['p']))),
    # TTM Squeeze — all 4 params tunable
    'TTMSqueeze': ({'bb_p':(10,30,5),'bb_n':(15,30,5),'kc_p':(10,25,5),'kc_n':(10,25,5)},
                                                            lambda df,p: _ttm(df.high, df.low, df.close, df.volume, int(p['bb_p']), p['bb_n']/10, int(p['kc_p']), p['kc_n']/10)),
    # Ichimoku
    'Ichimoku':    ({'p1':(5,15,2),'p2':(20,40,5)},
                                                            lambda df,p: _ichimoku(df.high, df.low, df.close, int(p['p1']), int(p['p2']))),
    # Parabolic SAR
    'ParabolicSAR':({'p':(1,5,1)},                   lambda df,p: _psar(df.high, df.low, df.close, p['p']/100)),
    # Fib Retracement lookback
    'FibRetracement': ({'p':(20,80,10)},           lambda df,p: _fib(df.close, int(p['p']))),
    # Inside Bar
    'InsideBar':    ({},                            lambda df,p: ((df.high.shift(1)<df.high)&(df.low.shift(1)>df.low)).astype(float)),
    # OBV (no params, raw)
    'OBV':          ({},                            lambda df,p: (np.sign(df.close.diff())*df.volume.replace(0,np.nan)).cumsum().fillna(0)),
    # Highest/Lowest
    'Highest':     ({'p':(5,40,5)},               lambda df,p: df.close.rolling(int(p['p'])).max()),
    'Lowest':      ({'p':(5,40,5)},               lambda df,p: df.close.rolling(int(p['p'])).min()),
    # Lorentzian Classification (KNN with Lorentzian distance metric)
    # Features: RSI, CCR (range compression), CCI, ADX
    # Positive output = more UP class neighbors (bullish)
    # Lorentzian KNN (jdehorty PineScript port) — 5 features: RSI, WaveTrend, CCI, ADX, RSI9
    'Lorentzian': ({'f1_p':(7,21,2),'f2_ema1':(5,20,3),'f2_ema2':(15,35,5),'f2_sig':(5,15,2),
                    'f3_p':(10,30,5),'f4_p':(10,25,3),'f5_p':(5,21,2),
                    'lb':(100,400,100),'k':(4,16,2)},
                                  lambda df,p: _lorentzian(df.high, df.low, df.close,
                                                          f1_p=int(p['f1_p']), f2_ema1=int(p['f2_ema1']),
                                                          f2_ema2=int(p['f2_ema2']), f2_sig=int(p['f2_sig']),
                                                          f3_p=int(p['f3_p']), f4_p=int(p['f4_p']), f5_p=int(p['f5_p']),
                                                          lookback=int(p['lb']), k=int(p['k']))),

    # ZF Wavelet Trend Pattern Recognition — high-pass filter + noise reduction
    'ZFWavelet': ({'short_len':(10,30,5),'long_len':(40,80,10),'smooth':(2,10,2),
                   'norm_lb':(3,20,5),'atr_len':(5,20,3),
                   'wn_min':(3,15,3),'wn_max':(20,50,10)},
                                  lambda df,p: _zf_wavelet(df.high, df.low, df.close,
                                                          short_len=int(p['short_len']),
                                                          long_len=int(p['long_len']),
                                                          smooth_len=int(p['smooth']),
                                                          norm_lb=int(p['norm_lb']),
                                                          atr_len=int(p['atr_len']),
                                                          wn_min=int(p['wn_min']),
                                                          wn_max=int(p['wn_max']))),

    # Binary Classifier — online gradient-descent sigmoid NN (jdehorty v6)
    'BinaryClass': ({'mom_p':(10,25,3),'vol_p':(10,25,3),'trend_p':(14,30,4),
                     'osc_p':(20,50,10),'vel_p':(18,40,6),'res_fac':(1.5,4.0,0.5),'res_p':(4,15,2),
                     'adapt_rate':(0.05,0.20,0.05),'bias_node':(-2.0,4.0,1.0),
                     'w_mom':(1,5,1),'w_vol':(2,8,2),'w_trend':(1,5,1),
                     'w_osc':(1,5,1),'w_vel':(3,10,2),'w_res':(2,8,2)},
                                  lambda df,p: _binary_classifier(df.high, df.low, df.close, df.volume,
                                                          mom_p=int(p['mom_p']), vol_p=int(p['vol_p']),
                                                          trend_p=int(p['trend_p']), osc_p=int(p['osc_p']),
                                                          vel_p=int(p['vel_p']), res_fac=float(p['res_fac']),
                                                          res_p=int(p['res_p']),
                                                          adaptation_rate=float(p['adapt_rate']),
                                                          bias_node=float(p['bias_node']),
                                                          w_mom=int(p['w_mom']), w_vol=int(p['w_vol']),
                                                          w_trend=int(p['w_trend']), w_osc=int(p['w_osc']),
                                                          w_vel=int(p['w_vel']), w_res=int(p['w_res']))),

    # ── NEW: TV Editor's Choice additions ───────────────────────────────────
    'WaveTrend':   ({'ap':(5,20,3),'ch':(3,15,3),
                     'ob':(50,70,5),'os':(-70,-30,5)},
                    lambda df,p: _wavetrend(df.high, df.low, df.close,
                                            int(p['ap']), int(p['ch']),
                                            float(p['ob']), float(p['os']))),

    'QQE':         ({'rsi_p':(5,20,3),'sf':(3,10,2),'qqe_m':(1.0,6.0,1.0)},
                    lambda df,p: _qqe(df.close, int(p['rsi_p']),
                                     int(p['sf']), float(p['qqe_m']))),

    'AroonOsc':    ({'p':(10,40,5)},
                    lambda df,p: _aroon(df.high, df.low, int(p['p']))),

    'MFI':         ({'p':(10,30,5)},
                    lambda df,p: _mfi(df.high, df.low, df.close,
                                     df.volume, int(p['p']))),

    'CMF':         ({'p':(10,40,5)},
                    lambda df,p: _cmf(df.high, df.low, df.close,
                                     df.volume, int(p['p']))),

    'Vortex':      ({'p':(10,40,5)},
                    lambda df,p: _vortex(df.high, df.low, df.close,
                                        int(p['p']))),

    'StochRSI':    ({'p':(7,21,2),'smooth':(3,10,2),'dsmooth':(3,10,2)},
                    lambda df,p: _stoch_rsi(df.close, int(p['p']),
                                           int(p['smooth']),
                                           int(p['dsmooth']))),

    'Coppock':     ({'r1':(8,16,2),'r2':(10,20,3),'ema':(5,15,3)},
                    lambda df,p: _coppock(df.close,
                                         int(p['r1']), int(p['r2']),
                                         int(p['ema']))),

    'TRIX':        ({'p':(10,25,5),'sig':(5,15,2)},
                    lambda df,p: _trix(df.close, int(p['p']),
                                      int(p['sig']))),

    'UltimateOsc': ({'p1':(5,14,3),'p2':(15,28,3),'p3':(25,50,5)},
                    lambda df,p: _ultimate_osc(df.high, df.low, df.close,
                                              int(p['p1']), int(p['p2']),
                                              int(p['p3']))),
}

THRESHOLDS = [
    ('long',  60, 40), ('long',  65, 35), ('long',  70, 30), ('long',  80, 20),
    ('short', 40, 60), ('short', 35, 65), ('short', 30, 70), ('short', 20, 80),
]

def bt(opens, closes, ind, upper, lower, direction, model='momentum', cash0=10000.0, comm=0.0004,
       trade_size=25.0, leverage=3):
    """Fixed $25 margin × leverage per trade. Returns don't compound across trades."""
    n = len(opens)
    if n < 5: return None
    notional = trade_size * leverage  # $75 position size
    cash = cash0  # cash is never fully committed — fixed size per trade
    pos = 0.0
    entry = 0.0
    pnl_total = 0.0
    rets = []
    for i in range(1, n):
        v = ind[i-1]
        if np.isnan(v) or np.isnan(opens[i]) or np.isnan(closes[i]): continue
        if model == 'meanrev':
            if direction == 'long':
                if pos == 0 and v < lower:
                    pos = notional / opens[i] * (1 - comm)
                    entry = opens[i]
                elif pos > 0 and v > upper:
                    exit_val = pos * closes[i] * (1 - comm)
                    pnl = exit_val - notional
                    pnl_total += pnl
                    rets.append(pnl / trade_size)  # return on margin
                    pos = 0
            else:
                if pos == 0 and v > upper:
                    pos = -notional / opens[i] * (1 - comm)
                    entry = -opens[i]
                elif pos < 0 and v < lower:
                    exit_val = abs(pos) * closes[i] * (1 - comm)
                    pnl = exit_val - notional
                    pnl_total += pnl
                    rets.append(pnl / trade_size)
                    pos = 0
        else:  # momentum
            if direction == 'long':
                if pos == 0 and v > upper:
                    pos = notional / opens[i] * (1 - comm)
                    entry = opens[i]
                elif pos > 0 and v < lower:
                    exit_val = pos * closes[i] * (1 - comm)
                    pnl = exit_val - notional
                    pnl_total += pnl
                    rets.append(pnl / trade_size)
                    pos = 0
            else:
                if pos == 0 and v < lower:
                    pos = -notional / opens[i] * (1 - comm)
                    entry = -opens[i]
                elif pos < 0 and v > upper:
                    exit_val = abs(pos) * closes[i] * (1 - comm)
                    pnl = exit_val - notional
                    pnl_total += pnl
                    rets.append(pnl / trade_size)
                    pos = 0
    # Close remaining position
    if pos != 0 and n > 1:
        exit_val = abs(pos) * closes[-1] * (1 - comm)
        pnl_total += exit_val - notional
        rets.append(pnl_total / trade_size)
    # Close any final untracked position
    if pos != 0:
        pass  # already handled above
    if len(rets) < 3: return None
    m = sum(rets) / len(rets)
    s = (sum((r - m) ** 2 for r in rets) / len(rets)) ** 0.5
    sharpe = (m / (s + 1e-10)) * (252 ** 0.5)
    return (float(sharpe), float(max(pnl_total / (trade_size * len(rets)), -0.95)), len(rets), float(sum(1 for r in rets if r > 0) / len(rets)))

def make_combos(pd_def, max_c=30):
    if not pd_def: return [{}]
    keys,vals = list(pd_def.keys()),list(pd_def.values())
    starts=[int(v[0]) for v in vals]; ends=[int(v[1]) for v in vals]; steps=[max(1,int(v[2])) for v in vals]
    ranges=[list(range(s,e+1,st)) for s,e,st in zip(starts,ends,steps)]
    combos=[dict(zip(keys,[float(x) for x in r])) for r in itertools.product(*ranges)]
    random.shuffle(combos)
    return combos[:max_c]

def walkforward(df, coin, tf_min, train, test, step):
    n=len(df); n_win=max(1,(n-train-test)//step+1)
    print(f"  [{coin} {tf_min}m] {n} bars | {n_win} windows")
    results={}

    for idx,(ind_name,(param_defs,fn)) in enumerate(INDICATORS.items()):
        combos = make_combos(param_defs, max_c=15)
        best_s=-999; best=None

        for params in combos:
            try: iv=fn(df, params)
            except: continue
            iarr=iv.values if hasattr(iv,'values') else np.array(iv)
            if np.all(np.isnan(iarr)): continue
            oa=df.open.values; ca=df.close.values

            for model in ('meanrev','momentum'):
                for direction,upper,lower in THRESHOLDS:
                    ue = 50 if model=='meanrev' else upper
                    le = 50 if model=='meanrev' else lower
                    ws=[]
                    for w in range(n_win):
                        ts=train+w*step; te=ts+test
                        if te>n: break
                        r=bt(oa[ts:te],ca[ts:te],iarr[ts:te],ue,le,direction,model)
                        if r: ws.append(r[0])
                    if len(ws)>=3:
                        avg_s=float(np.mean(ws)); std_s=float(np.std(ws))
                        wr=sum(1. for s in ws if s>0)/len(ws)
                        if avg_s>best_s and wr>=0.40:
                            best_s=avg_s
                            best={'indicator':ind_name,'direction':direction,'strategy':model,
                                  'params':params,'avg_sharpe':round(avg_s,3),'std_sharpe':round(std_s,3),
                                  'windows':len(ws),'win_rate':round(float(wr),3)}

        results[ind_name]=best
        if best:
            o=best
            print(f"    {ind_name:<14} [{o['strategy'][:4]}] {o['direction']:<5} Sharpe={o['avg_sharpe']:>7.3f}  WR={o['win_rate']:.0%}  n={o['windows']}  {o['params']}")
        sys.stdout.flush()
    return results

# ── MAIN ─────────────────────────────────────────────────────────────────────
coins=[('BTC','btcusdt'),('ETH','ethusdt'),('SOL','solusdt')]
TFS = [(3,500,200,100),(6,300,150,75),(9,200,100,50),(18,150,80,40)]
all_results={}
t0=time.time()

for coin,sym in coins:
    t1=time.time()
    with open(f'{DATA_DIR}/{sym}-90d-1m.json') as f: raw=json.load(f)
    print(f"\n{'='*55}")
    print(f"{coin}: {len(raw)} raw 1m candles")
    coin_results={}
    for tf,train,test,step in TFS:
        candles=resample(raw, tf*60_000)
        dff=pd.DataFrame(candles)
        dff['datetime']=pd.to_datetime(dff['timestamp'],unit='ms',utc=True)
        dff=dff[['datetime','open','high','low','close','volume']].set_index('datetime')
        print(f"\n  ── {tf}m ({len(dff)} bars) ──")
        key=f"{coin}_{tf}m"
        coin_results[key]=walkforward(dff,coin,tf,train,test,step)
    all_results.update(coin_results)
    print(f"\n{coin} done in {time.time()-t1:.0f}s")
    # Checkpoint: save intermediate results so they survive SIGKILL
    with open(OUT_FILE,'w') as f: json.dump(all_results,f,indent=2,default=str)
    print(f"Saved checkpoint → {OUT_FILE}")

# Save
with open(OUT_FILE,'w') as f: json.dump(all_results,f,indent=2,default=str)

# Ranked summary
print(f"\n\n{'='*80}")
print("MULTI-TIMEFRAME RESULTS — BTC+ETH+SOL | 3m+6m+9m+18m")
print(f"{'='*80}")
all_r=[]
for key,inds in all_results.items():
    for name,data in inds.items():
        if data: all_r.append({**data,'tf_key':key})
all_r.sort(key=lambda x: x['avg_sharpe'], reverse=True)
print(f"{'#':<4}  {'Timeframe':<12}  {'Indicator':<14}  {'Model':<8}  {'Dir':<6}  {'Sharpe':>7}  {'Std':>6}  {'WR%':>5}  Wins  Params")
print('-'*80)
for i,r in enumerate(all_r[:30],1):
    print(f"{i:<4}  {r['tf_key']:<12}  {r['indicator']:<14}  {r['strategy']:<8}  {r['direction']:<6}  "
          f"{r['avg_sharpe']:>7.3f}  {r['std_sharpe']:>6.3f}  {r['win_rate']:.0%}  {r['windows']:>4}  {r['params']}")
print(f"\nSaved → {OUT_FILE}  |  Total time: {time.time()-t0:.0f}s")

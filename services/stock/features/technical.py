import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

EPS = 1e-10

def div(a, b):
    return a / b.replace(0, np.nan) if hasattr(b, 'replace') else a / np.where(b == 0, np.nan, b)

def ema(x, span):
    return x.ewm(span=span, adjust=False, min_periods=span).mean()

def rsi(close, period):
    diff = close.diff()
    gains = diff.clip(lower=0).ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    losses = (-diff.clip(upper=0)).ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    return (100 * gains / (gains + losses).replace(0, np.nan)).fillna(50) / 100.0

def engineering(aligned, tickers, market_ticker='SPY'):
    raw = aligned.copy().sort_values(['ticker','date'])
    spy = raw.loc[raw.ticker == market_ticker].sort_values('date').set_index('date')
    market = pd.DataFrame(index=spy.index)
    sr = spy.close.pct_change(fill_method=None)
    market['spy_daily_return'] = sr
    market['spy_volatility20'] = sr.rolling(20).std() * np.sqrt(252)
    for w in [3,5,10,20,40,60]:
        market[f'spy_return_{w}d'] = spy.close.pct_change(w, fill_method=None)
        market[f'spy_volatility_{w}d'] = sr.rolling(w).std() * np.sqrt(252)
        market[f'spy_ma_distance_{w}d'] = spy.close / spy.close.rolling(w).mean() - 1
    spy_ema12=ema(spy.close,12);spy_ema26=ema(spy.close,26)
    market['spy_macd']=(spy_ema12-spy_ema26)/spy.close
    market['spy_rsi14']=rsi(spy.close,14)
    market['spy_day_range']=(spy.high-spy.low)/spy.close.shift(1)
    market=market.reset_index()
    frames=[]
    for ticker in tickers:
        z=raw.loc[raw.ticker==ticker].sort_values('date').copy().reset_index(drop=True)
        c,o,h,l,v = [z[col].astype(float) for col in ('close','open','high','low','volume')]
        prev=c.shift(1)
        ret=c.pct_change(fill_method=None)
        logr=np.log(c/prev)
        day_range=(h-l).replace(0,np.nan)
        z['close_return']=ret
        z['open_gap']=o/prev-1
        z['intraday_return']=c/o-1
        z['high_low_range']=(h-l)/prev
        z['volume_change']=v/v.shift(1)-1
        z['log_return']=logr
        z['log_volume_change']=np.log1p(v)-np.log1p(v.shift(1))
        z['candle_body']=(c-o)/prev
        z['candle_upper_shadow']=(h-np.maximum(c,o))/prev
        z['candle_lower_shadow']=(np.minimum(c,o)-l)/prev
        z['close_location']=(c-l)/day_range
        z['open_location']=(o-l)/day_range
        z['true_range'] = pd.concat([(h-l),(h-prev).abs(),(l-prev).abs()],axis=1).max(axis=1)
        z['true_range_pct']=z.true_range/prev
        for lag in [1,2,3,5,10,20]:
            z[f'lag_return_{lag}']=ret.shift(lag)
            z[f'lag_volume_change_{lag}']=z['volume_change'].shift(lag)
        for w in [3,5,10,20,40,60]:
            rolling=c.rolling(w)
            z[f'return_{w}d']=c.pct_change(w,fill_method=None)
            z[f'sma{w}_distance']=c/rolling.mean()-1
            z[f'ema{w}_distance']=c/ema(c,w)-1
            z[f'volatility_{w}d']=ret.rolling(w).std()*np.sqrt(252)
            z[f'volume_ratio{w}']=v/v.rolling(w).mean()-1
            z[f'volume_volatility{w}']=z.log_volume_change.rolling(w).std()
            z[f'high_breakout_{w}'] = c/h.rolling(w).max()-1
            z[f'low_distance_{w}'] = c/l.rolling(w).min()-1
            z[f'return_mean_{w}']=ret.rolling(w).mean()
            z[f'return_skew_{w}']=ret.rolling(w).skew()
            z[f'price_range_{w}']=(h.rolling(w).max()-l.rolling(w).min())/prev
            z[f'momentum_rank_{w}']=c.sub(l.rolling(w).min()).div((h.rolling(w).max()-l.rolling(w).min()).replace(0,np.nan))
        # Preserve V5 baseline indicator names as equivalent 20-day computations.
        z['rsi14']=rsi(c,14)
        z['stock_volatility20']=z['volatility_20d']
        for w in [7,14,21]:
            z[f'rsi{w}']=rsi(c,w)
        fast=ema(c,12);slow=ema(c,26)
        macd=fast-slow; signal=ema(macd,9)
        z['macd_pct']=macd/c
        z['macd_signal_pct']=signal/c
        z['macd_hist_pct']=(macd-signal)/c
        for w in [10,20,40]:
            mid=c.rolling(w).mean();std=c.rolling(w).std()
            z[f'bb_z_{w}']=(c-mid)/(2*std.replace(0,np.nan))
            z[f'bb_width_{w}']=4*std/mid
        for w in [10,14,20]:
            high_n=h.rolling(w).max();low_n=l.rolling(w).min()
            stochastic=100*(c-low_n)/(high_n-low_n).replace(0,np.nan)
            z[f'stoch_k_{w}']=stochastic/100
            z[f'stoch_d_{w}']=stochastic.rolling(3).mean()/100
            z[f'williams_r_{w}']=(high_n-c)/(high_n-low_n).replace(0,np.nan)
            typical=(h+l+c)/3
            mean=typical.rolling(w).mean()
            mad=typical.rolling(w).apply(lambda a: np.mean(np.abs(a-a.mean())),raw=True)
            z[f'cci_{w}']=(typical-mean)/(.015*mad.replace(0,np.nan))
            z[f'atr_pct_{w}']=z.true_range.rolling(w).mean()/c
            pos_flow=typical*v
            mf_plus=pos_flow.where(typical.diff()>0,0).rolling(w).sum()
            mf_minus=pos_flow.where(typical.diff()<0,0).rolling(w).sum()
            z[f'mfi_{w}']=mf_plus/(mf_plus+mf_minus).replace(0,np.nan)
        # ADX using Wilder-smoothed directional movement.
        up=h.diff();down=-l.diff()
        plus_dm=up.where((up>down)&(up>0),0)
        minus_dm=down.where((down>up)&(down>0),0)
        atr=z.true_range.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
        plus_di=100*plus_dm.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/atr
        minus_di=100*minus_dm.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/atr
        dx=100*(plus_di-minus_di).abs()/(plus_di+minus_di).replace(0,np.nan)
        z['adx14']=dx.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/100
        z['plus_di14']=plus_di/100; z['minus_di14']=minus_di/100
        obv=np.sign(c.diff()).fillna(0).mul(v).cumsum()
        z['obv_delta5']=obv.diff(5)/(v.rolling(20).mean()*5).replace(0,np.nan)
        z['obv_delta20']=obv.diff(20)/(v.rolling(20).mean()*20).replace(0,np.nan)
        money_flow_multiplier=((c-l)-(h-c))/day_range
        mf_volume=money_flow_multiplier*v
        for w in [10,20]:
            z[f'chaikin_flow_{w}']=mf_volume.rolling(w).sum()/v.rolling(w).sum()
        z['accumulation_distribution_delta5']=mf_volume.rolling(5).sum()/v.rolling(5).sum()
        z=z.merge(market,on='date',how='left',sort=False,validate='many_to_one')
        for w in [5,10,20,40,60]:
            benchmark=z.spy_daily_return
            beta=ret.rolling(w).cov(benchmark)/benchmark.rolling(w).var().replace(0,np.nan)
            z[f'beta_spy_{w}']=beta
            z[f'correlation_spy_{w}']=ret.rolling(w).corr(benchmark)
            z[f'relative_spy_return_{w}']=z[f'return_{w}d']-z[f'spy_return_{w}d']
            z[f'residual_return_{w}']=(ret-beta*benchmark).rolling(w).mean()
        frames.append(z)
    full=pd.concat(frames,ignore_index=True)
    # Cross-sectional channels are known at market close, across the fixed 10 stocks.
    for col in ['close_return','return_5d','return_10d','return_20d',
                'volatility_20d','volume_change','rsi14']:
        groups=full.groupby('date')[col]
        avg=groups.transform('mean'); sd=groups.transform('std').replace(0,np.nan)
        full[f'cs_z_{col}']=(full[col]-avg)/sd
        full[f'cs_rank_{col}']=groups.rank(pct=True,method='average')
    ignored={'date','ticker','open','high','low','close','volume','target_return','target_date',
             'true_range','log_volume_change'}
    # Eliminate exact duplicated indicator aliases while preserving V5 names.
    ignored.update({'volatility_20d','spy_volatility_20d','momentum_rank_10','momentum_rank_20'})
    features=[col for col in full.columns if col not in ignored]
    # Exclude redundant exact aliases, and columns with serious warm-up after 80 days.
    full[features]=full[features].replace([np.inf,-np.inf],np.nan)
    return full,features

import numpy as np
import pandas as pd

ADDITIONAL_FEATURES = [
    "momentum_126d", "momentum_252d_skip21", "distance_52w_high",
    "downside_vol_63d", "negative_day_frac_63d", "amihud_illiq_21d",
    "relative_spy_126d", "downside_beta_spy_63d",
]

def build_features(aligned: pd.DataFrame):
    aligned = aligned.sort_values(['ticker', 'date']).copy()
    spy = aligned.loc[aligned['ticker'] == 'SPY', ['date', 'close']].copy()
    spy['spy_return'] = spy['close'].pct_change(fill_method=None)
    spy['spy_126'] = spy['close'].pct_change(126, fill_method=None)
    spy = spy[['date', 'spy_return', 'spy_126']]
    stocks = aligned.loc[aligned['ticker'] != 'SPY'].copy().merge(
        spy, on='date', how='left', validate='many_to_one'
    )
    frames = []
    for ticker, t in stocks.groupby('ticker', sort=False):
        t = t.sort_values('date').copy()
        c, high = t['close'], t['high']
        ret = c.pct_change(fill_method=None)
        spy_r = t['spy_return']
        t['momentum_126d'] = c.pct_change(126, fill_method=None)
        t['momentum_252d_skip21'] = c.shift(21) / c.shift(252) - 1
        t['distance_52w_high'] = c / high.rolling(252, min_periods=252).max() - 1
        t['downside_vol_63d'] = (ret.clip(upper=0).pow(2).rolling(63, min_periods=63).mean() ** 0.5) * np.sqrt(252)
        t['negative_day_frac_63d'] = ret.lt(0).astype(float).rolling(63, min_periods=63).mean()
        # Absolute daily return relative to dollar trading volume (Amihud inspired).
        # raw_close is used as it corresponds to nominal traded share volume.
        dolvol = t['raw_close'] * t['volume']
        daily_illiq = ret.abs().div(dolvol.replace(0, np.nan))
        t['amihud_illiq_21d'] = np.log1p(1e9 * daily_illiq.rolling(21, min_periods=21).mean())
        t['relative_spy_126d'] = t['momentum_126d'] - t['spy_126']
        # Beta during down-market days, estimated only from the past 63 observations.
        neg = spy_r.lt(0) & spy_r.notna() & ret.notna()
        count = neg.astype(float).rolling(63, min_periods=63).sum()
        sx = ret.where(neg, 0).rolling(63, min_periods=63).sum()
        sy = spy_r.where(neg, 0).rolling(63, min_periods=63).sum()
        sxy = (ret * spy_r).where(neg, 0).rolling(63, min_periods=63).sum()
        syy = spy_r.pow(2).where(neg, 0).rolling(63, min_periods=63).sum()
        numerator = sxy - sx * sy / count.replace(0, np.nan)
        denominator = syy - sy.pow(2) / count.replace(0, np.nan)
        t['downside_beta_spy_63d'] = (numerator / denominator.where(denominator > 1e-14)).where(count >= 10)
        features = t[['ticker', 'date'] + ADDITIONAL_FEATURES].copy()
        for name in ADDITIONAL_FEATURES:
            features[f'{name}__mean20'] = t[name].rolling(20, min_periods=20).mean()
            features[f'{name}__std20'] = t[name].rolling(20, min_periods=20).std(ddof=0)
        frames.append(features)
    return pd.concat(frames, ignore_index=True)


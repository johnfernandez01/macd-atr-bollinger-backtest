#!/usr/bin/env python3
"""MACD + Bollinger squeeze + ATR stop backtest on public daily price data (demo).

Strategy (long-only, one position per ticker, daily bars):
  Entry  : MACD histogram crosses above 0 (momentum turns up)
           AND Bollinger band width is in the lowest 25% of its last 120 days (a squeeze)
           AND close is above its 100-day average (trend filter).
           Signal is computed at the close; the trade fills at the NEXT day's open
           (no look-ahead).
  Exit   : close below entry - 2*ATR(14) trailing stop (ratcheted up), or after 20 days,
           whichever comes first; fills at the next day's open.
  Costs  : 5 bps per side.
This is an educational demo of the workflow, not trading advice.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TICKERS = ["SPY", "AAPL", "MSFT", "JPM", "XOM", "NVDA"]
COST = 0.0005  # per side


def load(ticker: str, start: str, data_dir: Path) -> pd.DataFrame:
    path = data_dir / f"{ticker}.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import yfinance as yf
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.to_csv(path)
    return df


def indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    ema12 = d.Close.ewm(span=12, adjust=False).mean()
    ema26 = d.Close.ewm(span=26, adjust=False).mean()
    d["macd"] = ema12 - ema26
    d["signal"] = d.macd.ewm(span=9, adjust=False).mean()
    d["macd_hist"] = d.macd - d.signal
    ma20 = d.Close.rolling(20).mean()
    sd20 = d.Close.rolling(20).std()
    d["bb_up"], d["bb_lo"] = ma20 + 2 * sd20, ma20 - 2 * sd20
    d["bb_width"] = (d.bb_up - d.bb_lo) / ma20
    d["bb_pct"] = d.bb_width.rolling(120).rank(pct=True)
    tr = pd.concat([d.High - d.Low, (d.High - d.Close.shift()).abs(),
                    (d.Low - d.Close.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d["sma100"] = d.Close.rolling(100).mean()
    d["entry_sig"] = ((d["macd_hist"] > 0) & (d["macd_hist"].shift() <= 0) &
                      (d.bb_pct <= 0.25) & (d.Close > d.sma100))
    return d


def run_ticker(d: pd.DataFrame, ticker: str, max_hold: int = 20, atr_mult: float = 2.0):
    trades, i, n = [], 0, len(d)
    while i < n - 1:
        if d.entry_sig.iloc[i]:
            e_i = i + 1
            entry = d.Open.iloc[e_i] * (1 + COST)
            stop = d.Close.iloc[i] - atr_mult * d.atr.iloc[i]
            x_i, reason = None, "time"
            for j in range(e_i, min(e_i + max_hold, n - 1)):
                stop = max(stop, d.Close.iloc[j] - atr_mult * d.atr.iloc[j])
                if d.Close.iloc[j] < stop:
                    x_i, reason = j + 1, "atr_stop"; break
            if x_i is None:
                x_i = min(e_i + max_hold, n - 1)
            exit_ = d.Open.iloc[x_i] * (1 - COST)
            trades.append(dict(ticker=ticker, signal_date=d.index[i].date(),
                               entry_date=d.index[e_i].date(), entry=round(entry, 2),
                               exit_date=d.index[x_i].date(), exit=round(exit_, 2),
                               days=x_i - e_i, ret=exit_ / entry - 1, reason=reason))
            i = x_i
        else:
            i += 1
    return pd.DataFrame(trades)


def stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return {}
    w, l = t[t.ret > 0].ret, t[t.ret <= 0].ret
    return dict(trades=len(t), win_rate=(t.ret > 0).mean(), avg_ret=t.ret.mean(),
                median_ret=t.ret.median(), profit_factor=(w.sum() / -l.sum()) if len(l) and l.sum() else np.nan,
                avg_days=t.days.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--tickers", nargs="*", default=TICKERS)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="output")
    a = ap.parse_args()
    data_dir, out = Path(a.data_dir), Path(a.out_dir)
    data_dir.mkdir(exist_ok=True); out.mkdir(exist_ok=True)

    frames, all_trades, rows = {}, [], []
    for tk in a.tickers:
        d = indicators(load(tk, a.start, data_dir))
        frames[tk] = d
        t = run_ticker(d, tk)
        all_trades.append(t)
        bh = d.Close.iloc[-1] / d.Close.iloc[0] - 1
        s = stats(t); s.update(ticker=tk, buy_hold=bh, first=d.index[0].date(), last=d.index[-1].date())
        rows.append(s)
    trades = pd.concat(all_trades, ignore_index=True)
    trades.to_csv(out / "trades.csv", index=False, float_format="%.5f")
    summ = pd.DataFrame(rows).set_index("ticker")
    tot = stats(trades); tot.update(buy_hold=np.nan)
    summ.loc["ALL"] = pd.Series(tot)
    summ.to_csv(out / "summary.csv", float_format="%.4f")
    # baseline: random entries with same hold lengths on same tickers
    rng = np.random.default_rng(7)
    base = []
    for _ in range(300):
        r = []
        for tk, t in trades.groupby("ticker"):
            d = frames[tk]
            for h in t.days:
                k = rng.integers(100, len(d) - h - 2)
                r.append(d.Open.iloc[k + 1 + h] * (1 - COST) / (d.Open.iloc[k + 1] * (1 + COST)) - 1)
        base.append(np.mean(r))
    base = np.array(base)
    sig_avg = trades.ret.mean()
    pctile = (base < sig_avg).mean()
    (out / "baseline.txt").write_text(
        f"Signal avg trade return: {sig_avg:.4%}\n"
        f"Random-entry baseline (300 runs, same tickers and hold lengths): mean {base.mean():.4%}, "
        f"5th-95th pct {np.percentile(base,5):.4%} to {np.percentile(base,95):.4%}\n"
        f"Signal beats {pctile:.0%} of random runs\n")
    print(summ.round(4).to_string()); print((out / "baseline.txt").read_text())

    # --- charts ---
    tk = "AAPL" if "AAPL" in frames else a.tickers[0]
    d = frames[tk].loc["2024-01-01":]
    t = trades[trades.ticker == tk]
    fig, ax = plt.subplots(4, 1, figsize=(13, 9.5), sharex=True,
                           gridspec_kw=dict(height_ratios=[3, 1, 1, 1]))
    ax[0].plot(d.index, d.Close, color="#0f2a4a", lw=1.2, label="Close")
    ax[0].fill_between(d.index, d.bb_lo, d.bb_up, color="#6aa5d8", alpha=.2, label="Bollinger(20,2)")
    ax[0].plot(d.index, d.sma100, color="#999", lw=.8, label="SMA100")
    for _, r in t.iterrows():
        e, x = pd.Timestamp(r.entry_date), pd.Timestamp(r.exit_date)
        if e < d.index[0]: continue
        ax[0].scatter(e, r.entry, marker="^", color="#1a9850", s=70, zorder=5)
        ax[0].scatter(x, r.exit, marker="v", color="#d73027", s=70, zorder=5)
    ax[0].set_title(f"{tk}: MACD + Bollinger-squeeze + ATR-stop entries (green = buy, red = sell)")
    ax[0].legend(loc="upper left", fontsize=8)
    ax[1].bar(d.index, d["macd_hist"], color=np.where(d["macd_hist"] >= 0, "#1a9850", "#d73027"), width=1)
    ax[1].plot(d.index, d.macd, lw=.8, color="#0f2a4a"); ax[1].plot(d.index, d.signal, lw=.8, color="#e08214")
    ax[1].set_ylabel("MACD")
    ax[2].plot(d.index, d.atr, color="#7b3294"); ax[2].set_ylabel("ATR(14)")
    ax[3].plot(d.index, d.bb_pct, color="#1b7837"); ax[3].axhline(.25, ls="--", color="#999")
    ax[3].set_ylabel("BB width\npercentile")
    fig.tight_layout(); fig.savefig(Path("screenshots") / f"{tk}-signals.png", dpi=110); plt.close(fig)

    # results panel: per-ticker average trade return + distribution vs random baseline
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    pt = trades.groupby("ticker").ret.agg(["mean", "count"]).reindex(a.tickers)
    bars = ax[0].bar(pt.index, pt["mean"] * 100, color=np.where(pt["mean"] >= 0, "#1a9850", "#d73027"))
    for b_, n_ in zip(bars, pt["count"]):
        ax[0].text(b_.get_x() + b_.get_width() / 2, b_.get_height(), f"n={n_}", ha="center", va="bottom", fontsize=8)
    ax[0].set_title("Average trade return by ticker (%, after 5 bps/side costs)")
    ax[1].hist(base, bins=30, color="#bbb", label="random entries")
    ax[1].axvline(sig_avg, color="#d73027", label=f"signal avg {sig_avg:.2%}")
    ax[1].set_title("Avg trade return: signal vs random-entry baseline"); ax[1].legend()
    fig.tight_layout(); fig.savefig(Path("screenshots") / "results-summary.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()

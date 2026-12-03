# Hybrid ARIMA + Random Forest: Multi-Asset Walk-Forward Backtest

MATLAB research code for a cross-sectional equity strategy. It runs on five stock universes
(DAX daily, DAX weekly, FTSE MIB mid-caps, S&P 500 daily, S&P 500 weekly).

Each stock gets a two-stage forecast:

```
returns --> ARIMA(p,0,q) --> linear one-step forecast
                 |
                 +--> residuals --> Random Forest regressor --> residual forecast
                                         ^
                                technical features (30, or 33 with volume)

ExpRet = ARIMA forecast + RF residual forecast
```

A portfolio layer ranks all stocks in the universe by `ExpRet` and holds the top 5 long
positions with rank-based weights. It rebalances every 21 trading days (or every 4 weeks for
weekly universes) and pays transaction costs on turnover.

## Method

**Walk-forward.** Training and test blocks don't overlap and move forward in time, with a
1-bar gap between them. Each block is processed in parallel (`parfor`) with a fixed seed.

| | Daily | Weekly |
|-|-------|--------|
| Train window | 500 bars (750 for S&P 500) | 152 bars (~3 years) |
| Test window | 100 bars | 56 bars (~1 year) |

**Per block (training data only):**
1. ARIMA(p,0,q) grid search, p,q ∈ {0,1,2}, chosen by AIC. In practice the winner is
   almost always AR(1).
2. In-sample ARIMA innovations become the RF target.
3. Spearman feature screening keeps the 5 features with the highest |ρ| to the innovations.
   Constant columns are skipped (for example, day-of-week on weekly bars).
4. RF hyperparameters (`nTrees` × `MinLeafSize`) are tuned with forward-chaining CV.
   The metric is the **Spearman IC**, not MSE. MSE on a near-white-noise target rewards
   predictions near zero, which pushes every run to the largest `MinLeafSize`.

**Forecast.** The ARIMA forecast is rolling one-step-ahead: the presample grows by one actual
return each step. The RF residual is added to it.

**Leakage control.** All features are lagged by one bar, so the forecast for day *t* only
uses prices up to *t−1*.

**Features.** RSI, stochastics, Williams %R, momentum, SMA/EMA distance, MACD, Bollinger
%B and width, ATR, realised volatility, ±DI/ADX, lagged returns, month, day-of-week,
volatility ratio, intraday range and 52-week position. Universes with volume data (the CSV
files) also get OBV, CMF and VPT.

**Portfolio.** Weights are rank-based, `(n:-1:1)/sum(1:n)`, so with 5 holdings the largest
position is 33%. The strategy goes to cash when no stock has a positive `ExpRet`. Costs are
10 bp commission plus 1 bp spread per side, charged on turnover. Weights stay fixed between
rebalances.

## Results

These results come from a full run of this code (`RunFullAnalysis(pwd, true, true, true, true, true)`,
about 2.3 hours on 6 workers) and are stored in `cache/`. All returns are out-of-sample.
"Return" is the **sum of per-bar returns (not compounded)**, for both the strategy and the
benchmark. The benchmark is an **equal-weight basket of the same stocks, rebalanced every
bar**. Sharpe ratios are annualised with the actual bars per year (≈252 daily, ≈52 weekly).

| Universe | Stocks | OOS bars | Net return | Benchmark | Net Sharpe | Benchmark Sharpe |
|----------|-------:|---------:|-----------:|----------:|-----------:|-----------------:|
| **S&P 500 daily** | 30 | 15,438 d | +1,319% | +1,124% | 0.87 | 1.03 |
| FTSE MIB mid-cap daily | 61 | 635 d | +15% | +34% | 0.29 | 0.95 |
| DAX daily | 27 | 4,814 d | +175% | +179% | 0.36 | 0.43 |
| DAX weekly | 27 | 906 w | +199% | +228% | 0.47 | 0.61 |
| S&P 500 weekly *(diagnostic)* | 35 | 3,696 w | +1,255% | +1,375% | 0.81 | 1.06 |

The four production universes combined (1/4 each, S&P 500 weekly excluded) return +427% net
against +391% for the benchmark, with a Sharpe of 0.79 against 0.89 and a max drawdown of −54%.

**Data cleaning.** The raw DAX files contain broken prints. For example, SAP shows +305% one
day and −75% the next on several days in 2001, Fresenius Medical Care shows +771% on
2001-03-14, and Henkel is quoted at one third of its price on about 20 days in 2003–2006.
The loader repairs these (`local_bad_ticks`: a move of 2× or more that reverts to within 15%
of the prior price inside 5 bars is treated as a bad print and forward-filled). Before this
fix the DAX daily run showed +400% net, almost all of it from a handful of bad days.

**Reading the results honestly:**
- S&P 500 daily is the only universe with a clear return edge (about +195 pp over the
  benchmark). It is not driven by outliers: the 10 best days make up about 10% of the net
  return. DAX daily roughly matches its benchmark; DAX weekly and FTSE MIB trail theirs.
- **On a risk-adjusted basis the strategy does not beat the benchmark in any universe.**
  Net Sharpe is below the equal-weight benchmark's Sharpe everywhere. The extra return of a
  concentrated 5-stock book comes with more risk.
- Per-stock ICs are small (median +0.004 to +0.022 per universe) and about a third of stocks
  have negative IC. Directional accuracy is around 50%. Any edge comes from cross-sectional
  ranking, not from calling direction.
- Results are sensitive to small model changes on short samples: the fixes in this version
  (±DI/ADX formula, CV tree depth, bad-print filter) moved FTSE MIB (only 635 days) from
  +35% to +15%.
- The universes use today's index members, so there is survivorship bias. Dividends are
  ignored.

## Usage

Requires MATLAB with the Statistics and Machine Learning Toolbox and the Econometrics
Toolbox. Parallel Computing Toolbox is optional; without it the code runs serially.

```matlab
% Load all caches and regenerate every plot into images/ (no model fitting)
RunFullAnalysis()

% Re-run one universe; flag order is DAX_D, SPMIB, DAX_W, SP500D, SP500W
RunFullAnalysis(pwd, true)                               % DAX daily
RunFullAnalysis(pwd, false, false, false, false, true)   % S&P 500 weekly
RunFullAnalysis(pwd, true, true, true, true, true)       % everything (hours)

% Call the pipeline directly
R = HybridARIMAForest_MultiAsset(pwd, 500, 100, [], [], 5, 5, 0, ...
        [50 100 200 300 400], [30 50 70 100 120], 5, 21, 'DAX_D');
R.Portfolio.Sharpe, R.Assets(1).IC
```

`gen_portfolio_splits()` builds separate daily-only and weekly-only aggregate curves from
the cache.

## Repository layout

```
HybridARIMAForest_MultiAsset.m   pipeline: data, features, walk-forward, portfolio
RunFullAnalysis.m                runs or loads all universes and writes the plots
gen_portfolio_splits.m           daily / weekly aggregate curves from cache
cache/                           cached results per universe (cache_<TAG>.mat)
Data/                            price data: DAX 30 (.mat), FTSE MIB mid-cap and S&P 500 (.csv)
images/                          generated plots (not tracked; RunFullAnalysis writes them)
research/                        earlier single-stock RF / GBT / LSTM direction classifiers
```

The S&P 500 and FTSE MIB CSVs were downloaded from Yahoo Finance. The DAX `.mat` files
contain `[datenum open high low close]`.

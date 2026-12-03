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

These results come from the cached runs in `cache/`. All returns are out-of-sample.
"Return" is the **sum of per-bar returns (not compounded)**, for both the strategy and the
benchmark. The benchmark is an **equal-weight basket of the same stocks, rebalanced every
bar**. Sharpe ratios are annualised with the actual bars per year (≈252 daily, ≈52 weekly).

| Universe | Stocks | OOS bars | Net return | Benchmark | Net Sharpe | Benchmark Sharpe |
|----------|-------:|---------:|-----------:|----------:|-----------:|-----------------:|
| **S&P 500 daily** | 30 | 15,438 d | +1,324% | +1,124% | 0.87 | 1.03 |
| FTSE MIB mid-cap daily | 61 | 635 d | +35% | +34% | 0.70 | 0.94 |
| DAX daily, as cached | 27 | 4,814 d | +400% | +240% | 0.50 | 0.54 |
| DAX daily, bad days removed¹ | | | +47% | +128% | 0.09 | 0.32 |
| DAX weekly, as cached | 27 | 906 w | +432% | +265% | 0.62 | 0.69 |
| DAX weekly, bad days removed¹ | | | +176% | +229% | 0.48 | 0.80 |
| S&P 500 weekly *(diagnostic)* | 35 | 3,696 w | +1,194% | +1,375% | 0.72 | 0.98 |

¹ **The cached DAX results are driven by bad price data.** The raw DAX files contain broken
prints. For example, SAP shows +305% one day and −75% the next on several days in 2001,
Fresenius Medical Care shows +771% on 2001-03-14, and Henkel is quoted at one third of its
price on about 20 days in 2003–2006. The 10 best days make up 96% of the DAX daily net
return and 80% of the DAX weekly one. The "bad days removed" rows simply drop days with
|strategy return| > 25% or |benchmark return| > 8% from the cached returns. That is a rough
check, not a re-run. The loader now repairs these prints (`local_bad_ticks`), so a re-run
will give clean DAX numbers.

**Reading the results honestly:**
- S&P 500 daily is the only universe with a clear return edge (about +200 pp over the
  benchmark). That edge survives removing extreme days. The FTSE MIB
  mid-cap edge (+1.5 pp) is negligible.
- **On a risk-adjusted basis the strategy does not beat the benchmark in any universe.**
  Net Sharpe is below the equal-weight benchmark's Sharpe everywhere. The extra return of a
  concentrated 5-stock book comes with more risk.
- Per-stock ICs are small and some stocks have negative IC. Directional accuracy is around
  50%. Any edge comes from cross-sectional ranking, not from calling direction.
- The universes use today's index members, so there is survivorship bias. Dividends are
  ignored.
- **Reproducibility:** the cached results come from the code *before* four changes: weekly
  Sharpe annualisation (corrected in the table from the cached returns), the bad-tick
  filter, the ±DI/ADX directional-movement formula, and the CV models' `MaxNumSplits` now
  matching the final model. The last three change the model inputs. Run
  `RunFullAnalysis(pwd, true, true, true, true, true)` to get results that match this code.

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

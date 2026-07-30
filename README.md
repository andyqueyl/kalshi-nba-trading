# Kalshi NBA Micro-Trading Project

This project is built for one goal: **fast buy/sell trading around short-term market inefficiencies**, not long-horizon winner prediction.

The two core signals are:
1. **Possession Length Rolling Average**
2. **Bench Impact (stint-based)**

Both signals are computed from normalized NBA play-by-play events and fed into a replayable Kalshi strategy.

## What You Can Do Right Now

- Generate sample NBA + market replay data
- Run a full backtest end-to-end
- Export fills, equity, and feature tables for analysis
- Run a dry bot loop that uses the same strategy code path as live mode

## Project Structure

- `kalshi_algo/` core package
- `kalshi_algo/features.py` possession + bench feature engine
- `kalshi_algo/strategy.py` entry/exit logic
- `kalshi_algo/execution.py` simulation fills and portfolio accounting
- `kalshi_algo/backtest.py` replay engine and metrics
- `kalshi_algo/live/` Kalshi + feed adapters for dry/live mode
- `scripts/generate_sample_data.py` synthetic replay data generator
- `scripts/run_backtest.py` main replay backtest command
- `scripts/run_live_bot.py` dry/live bot runner
- `scripts/run_strategy_sweep.py` isolated 10-strategy simulation sweep
- `configs/strategy.example.json` replay config template
- `configs/live.example.json` live/dry config template
- `tests/` unit and integration-style tests

## Quickstart

### 1) Create sample replay data

```bash
python3 scripts/generate_sample_data.py
```

Outputs:
- `data/sample_nba_events.jsonl`
- `data/sample_market_quotes.jsonl`

### 2) Run backtest

```bash
python3 scripts/run_backtest.py \
  --config configs/strategy.example.json \
  --nba-events data/sample_nba_events.jsonl \
  --market-quotes data/sample_market_quotes.jsonl \
  --outdir outputs/latest
```

Outputs:
- `outputs/latest/metrics.json`
- `outputs/latest/fills.csv`
- `outputs/latest/equity.csv`
- `outputs/latest/features.csv`

### 3) Run tests

```bash
python3 -m unittest discover -s tests -v
```

### 4) Run 10-strategy sweep (10x games)

```bash
python3 scripts/run_strategy_sweep.py \
  --games 10 \
  --seed-start 100 \
  --order-profile conservative \
  --outdir outputs/strategy_sweep
```

Outputs:
- `outputs/strategy_sweep/strategy_runs.csv`
- `outputs/strategy_sweep/strategy_summary.csv`

Notes:
- Sweep now includes 15 isolated strategies: the original 10 plus 5 new low-frequency maker-style variants.
- `--order-profile conservative` enables stricter cooldown/caps and maker-style entry simulation for `maker_*` strategies.
- For robustness checks, increase `--games` to `50` or `100`.

## How Features Are Calculated

### Possession Length Rolling Average

- Uses explicit `possession_duration_seconds` when available.
- Otherwise infers duration from `possession_id` transitions.
- Maintains rolling window of the last `N` possessions.

### Bench Impact (stint-based)

- Detects starters from first full lineup on each side.
- Splits game into stints between `substitution` / `period_start` / `period_end` events.
- For each closed stint, records:
  - bench differential (`home_bench_count - away_bench_count`)
  - score swing (`delta(home-away score differential)`)
- Computes rolling regression slope (`bench_beta`) and correlation (`bench_corr`).

## Strategy Logic (Fast Trading)

- Entry only on stint boundaries (where bench signal changes matter most)
- Combines:
  - bench edge = `bench_beta * current_bench_diff * abs(bench_corr)`
  - pace edge relative to benchmark possession length
- Opens YES/NO when absolute edge crosses `entry_threshold`
- Exits quickly when edge decays/flips or `max_hold_seconds` is reached

## Live / Demo Usage

`configs/live.example.json` defaults to `dry_run: true` and replay mode.

To connect to Kalshi demo:
1. Install SDK: `pip install kalshi_python_sync`
2. Copy `configs/live.example.json` and fill:
   - `kalshi.api_key_id`
   - `kalshi.private_key_path`
   - `kalshi.market_ticker`
3. Set `dry_run` to `false` when ready.

Run:

```bash
python3 scripts/run_live_bot.py --config configs/live.example.json
```

Note: this repo includes a **Live NBA feed stub** (`LiveNBAPoller`) that you should wire to your chosen play-by-play source.

## Replay Data Contract

### NBA events JSONL

Each line must include at least:
- `timestamp`
- `event_type`
- `period`
- `game_clock`
- `home_score`
- `away_score`

Optional but recommended:
- `home_lineup` / `away_lineup` (for bench counts)
- `possession_id`
- `possession_duration_seconds`

### Market quotes JSONL

Each line must include:
- `timestamp`
- `yes_bid`
- `yes_ask`

## What a Run Produces

- Backtest metrics JSON (P&L, drawdown, fill count)
- Fills and equity CSVs
- Feature CSV for event studies

## Disclaimer

This is a research/backtesting project. Nothing here is financial advice, and live trading against real markets is at your own risk.

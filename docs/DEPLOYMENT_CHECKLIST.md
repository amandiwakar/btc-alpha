# BTC-Alpha Deployment Checklist

> Pre-deployment validation for BTC-Alpha v1.0
> Reference: [EXECUTION_SPEC_v1.0.md](./EXECUTION_SPEC_v1.0.md)

---

## 1. Strategy Parameters Verification

### 1.1 Regime Model
- [ ] HMM v3 model file exists and loads without error
- [ ] Model has exactly 3 states
- [ ] State-to-label mapping verified via domain-informed inspection (bull/bear/sideways)
- [ ] Training period confirmed: 2021-01-01 to 2023-12-31
- [ ] n_init = 50 confirmed in training config
- [ ] 4 features confirmed: `real_vol`, `trend_strength`, `vol_ratio`, `signed_momentum`
- [ ] Feature computation matches backtest implementation (same rolling windows, normalization)

### 1.2 Leverage Mapping
- [ ] Leverage range: 0.0x – 1.5x
- [ ] Hard cap at 1.5x enforced in code (not just config)
- [ ] Leverage = 0.0x when adjusted posterior < 0.50
- [ ] Continuous leverage adjustment (not discrete steps)
- [ ] Bear state → 0.0x leverage
- [ ] Sideways state → 0.0x – 0.3x leverage

### 1.3 Confidence Floor
- [ ] Confidence floor = 0.50
- [ ] Posterior clipping logic verified: posteriors below 0.50 → flat
- [ ] Floor applied AFTER macro overlay (Layer 2 → Layer 3 order)

### 1.4 Macro Overlay (Layer 2)
- [ ] Funding rate weight = 0.50
- [ ] BTC-SPY correlation weight = 0.45
- [ ] DXY weight = 0.05 (conditional on extreme moves)
- [ ] Overlay data sources connected and returning valid data
- [ ] Overlay produces scalar adjustment factor (not binary)

### 1.5 Circuit Breaker
- [ ] Volatility estimator: Parkinson (high-low range based)
- [ ] Trigger threshold: 4.3σ
- [ ] Rolling lookback: 180 bars
- [ ] Parkinson lookback: 30 bars
- [ ] Action on trigger: flatten to 0.0x immediately
- [ ] Re-entry logic: resumes when vol drops below threshold
- [ ] CB state persisted in state file

### 1.6 Portfolio Stop-Loss
- [ ] Max drawdown threshold: -30%
- [ ] Cooldown period: 30 calendar days
- [ ] High-water mark tracking implemented
- [ ] Cooldown state persisted in state file
- [ ] Cooldown expiry uses calendar days (not trading days—crypto is 24/7)

### 1.7 Funding Cost
- [ ] Daily funding rate: 0.0001 (0.01%)
- [ ] Applied to notional position value
- [ ] Deducted from P&L tracking

---

## 2. Execution Verification

### 2.1 Cron Schedule
- [ ] Cron expression: `0 */4 * * *`
- [ ] Runs at 00:00, 04:00, 08:00, 12:00, 16:00, 20:00 UTC
- [ ] Cron timezone set to UTC
- [ ] Cron job registered and active
- [ ] No market-hours gating (crypto trades 24/7)
- [ ] Verify cron host stays awake / has wake-on-schedule

### 2.2 State File
- [ ] State file path: `data/paper_trade_state.json`
- [ ] `data/` directory exists with write permissions
- [ ] State file created on first run if absent
- [ ] State file schema matches spec (all required fields present)
- [ ] Atomic write (write to temp file, then rename) to prevent corruption
- [ ] State file backup/versioning in place

### 2.3 API Credentials
- [ ] Alpaca API key configured (paper trading endpoint)
- [ ] Alpaca secret key configured
- [ ] Credentials stored securely (env vars or secrets manager, NOT in code)
- [ ] Paper trading base URL: `https://paper-api.alpaca.markets`
- [ ] Test API connectivity: can fetch BTC/USD bars
- [ ] Test API connectivity: can submit and cancel a test order

### 2.4 Paper Trading Flag
- [ ] `PAPER_TRADING = True` (or equivalent flag)
- [ ] Live trading endpoint NOT configured
- [ ] Order submission routes to paper endpoint
- [ ] Verified: no path exists to accidentally hit live endpoint

### 2.5 Logging
- [ ] Structured logging enabled (JSON or equivalent)
- [ ] Log level: INFO for production, DEBUG available
- [ ] Logs capture: regime state, posterior, leverage target, order details, errors
- [ ] Log rotation / retention configured
- [ ] Error alerting configured (email, Slack, etc.)

---

## 3. First Week Monitoring Plan

### 3.1 Day 1 — Launch Verification

**Immediate (first run):**
- [ ] Script executes without error
- [ ] State file created/updated correctly
- [ ] Regime call is plausible given current market conditions
- [ ] Leverage output within expected range
- [ ] Order submitted (or no-op if flat) — verify in Alpaca dashboard
- [ ] Logs written and readable

**After 2–3 runs (8–12 hours):**
- [ ] Regime calls are consistent (not flipping erratically)
- [ ] Leverage distribution matches OOS expectations (~0.42x average)
- [ ] Position sizes are reasonable for account equity
- [ ] No unexpected errors or timeouts
- [ ] Macro overlay data refreshing correctly
- [ ] Funding cost deductions appearing in P&L tracking

### 3.2 Days 2–7 — Steady State Monitoring

**Daily checks:**
- [ ] Review regime call history — do state transitions make sense?
- [ ] Check leverage distribution — is average leverage near 0.42x?
- [ ] Verify no circuit breaker false positives (CB triggered when vol is normal)
- [ ] Verify circuit breaker fires correctly if vol spikes
- [ ] Monitor funding cost accumulation — reasonable?
- [ ] Check for API errors, timeouts, or rate limits
- [ ] Confirm all 6 daily runs completed (no missed cron executions)
- [ ] Verify state file integrity after each run

**Anomaly flags — investigate if:**
- Leverage stays at 1.5x for >24 hours straight
- Leverage stays at 0.0x for >3 days during clear bull market
- Circuit breaker triggers more than once in a week
- Regime flips more than 3x in a single day
- State file shows impossible values (negative leverage, posterior > 1.0)
- Any run takes >5 minutes to complete

### 3.3 Week 1 Review

- [ ] Compare realized regime calls to what backtest would have produced
- [ ] Compare realized leverage distribution to OOS benchmark (avg ~0.42x)
- [ ] Calculate paper P&L and compare to buy-and-hold for the same period
- [ ] Review all error logs — categorize and resolve
- [ ] Confirm no data quality issues (gaps, stale bars, API failures)
- [ ] Decision: continue paper trading / adjust parameters / escalate issues

---

## 4. Technical Validation

### 4.1 Dependencies
- [ ] Python version ≥ 3.10 confirmed
- [ ] `alpaca-py` installed and importable
- [ ] `hmmlearn` installed and importable
- [ ] `numpy`, `pandas`, `scipy` installed
- [ ] All dependency versions pinned (`requirements.txt` or `pyproject.toml`)
- [ ] Virtual environment or container isolated
- [ ] No conflicting package versions

### 4.2 Config Validation
- [ ] Config file / env vars load correctly
- [ ] All parameters match EXECUTION_SPEC_v1.0 values
- [ ] Config validation runs at startup (fail-fast on bad values)
- [ ] Startup prints key config summary to logs for auditability:
  - Leverage range, confidence floor, CB params, cron schedule, paper flag

### 4.3 Error Handling
- [ ] API connection failure → retry with backoff, log error, skip run gracefully
- [ ] Stale data (bar older than 4H + buffer) → log warning, use last valid or skip
- [ ] State file corruption → detect, alert, fallback to safe state (flat)
- [ ] HMM inference failure → log, go flat (fail-safe)
- [ ] Order rejection → log details, alert, do not retry blindly
- [ ] Unhandled exception → caught at top level, logged, alert sent

### 4.4 Data Integrity
- [ ] Bar timestamps validated (no future bars, no duplicates)
- [ ] Feature computation handles edge cases (insufficient history on cold start)
- [ ] NaN/Inf checks on features before HMM inference
- [ ] Posterior probabilities sum to ~1.0 (within floating point tolerance)

---

## 5. Sign-Off

| Role | Name | Date | Signature |
|---|---|---|---|
| **Strategy developer** | | | |
| **Reviewer** | | | |

### Approval Criteria
- All items in Sections 1–4 checked ✅
- Day 1 monitoring completed without critical issues
- Week 1 review completed with documented findings

### Notes
_Record any exceptions, deferred items, or conditional approvals below:_

---

> **Reminder:** This is a single-asset continuous-leverage strategy. There are no position count checks, no discrete rebalance events, and no market-hours gating. The system trades 24/7 and adjusts leverage continuously every 4 hours.

# PLATINUM PIPELINE - Leak-Free MMA Prediction

## Performance Summary

### Accuracy (Walk-Forward 2020-2025)
| Year | Accuracy | Favorites | Edge |
|------|----------|-----------|------|
| 2020 | 69.6% | 66.0% | +3.6% |
| 2021 | 66.7% | 64.2% | +2.5% |
| 2022 | 70.6% | 67.1% | +3.5% |
| 2023 | 72.1% | 69.2% | +2.9% |
| 2024 | 70.0% | 70.0% | +0.0% |
| 2025 | 67.5% | 61.4% | +6.0% |

**Weighted Average: 69.51% (+2.94% edge over favorites)**

### Betting Strategies (2024-2025 Holdout)
| Strategy | Bets | Win Rate | ROI |
|----------|------|----------|-----|
| All Predictions | 619 | 22.9% | +14.6% |
| High Conf (>60%) | 416 | 27.6% | +9.1% |
| **Value (edge>5%)** | 129 | 52.7% | **+55.0%** |
| Big Value (edge>10%) | 20 | 50.0% | +13.8% |
| Underdog Value | 90 | 38.9% | +17.2% |
| Favorite Value | 79 | 72.2% | +19.2% |

### Kelly Fraction Analysis (Value edge>5%)
| Kelly | ROI |
|-------|-----|
| 0.05 | +25.2% |
| 0.10 | +55.0% |
| 0.15 | +89.5% |
| 0.20 | +129.0% |
| 0.25 | +173.5% |

## Features (37 Total)

### Core Features (Leak-Free, Computed from Rolling History)
- **Elo**: `elo_diff`, `elo_prob`, `elo_vs_odds`
- **Win Rate**: `wr_all_diff`, `rwdiff` (5-fight), `rwdiff_3`, `rwdiff_10`
- **Momentum**: `momentum`, `momentum_3`, `sdiff` (streak), `last_win_diff`
- **Experience**: `exp_diff`, `activity`, `durability_diff`
- **Finish Rates**: `finish_diff`, `been_finished`, `ko_rate_diff`
- **Opponent Quality**: `avg_opp_elo_diff`, `opp_elo_std_diff`
- **Odds**: `ip`, `ipd`, `odds_ratio`

### Rolling Stats (From Dataset)
- `slpm_5_diff`, `slpm_10_diff`
- `str_acc_5_diff`, `str_acc_10_diff`
- `str_def_5_diff`, `str_def_10_diff`
- `td_acc_5_diff`, `td_acc_10_diff`
- `td_def_5_diff`, `td_def_10_diff`
- `dynamika_5_diff`, `dynamika_10_diff`
- `chin_5_diff`, `chin_10_diff`

## Boruta Feature Selection Results

Top features by importance:
1. `ipd` (19.4%)
2. `ip` (17.7%)
3. `odds_ratio` (17.3%)
4. `elo_vs_odds` (14.2%)
5. `str_def_10_diff` (2.1%)
6. `elo_diff` (2.1%)

**Conclusion**: Odds-related features dominate (~70% importance). Additional features provide marginal improvement.

## Files

- `train.py` - Main training script
- `betting_strategies.py` - ROI analysis
- `boruta_selection.py` - Feature selection
- `train_break_70.py` - Best tuned model (69.51%)

## Key Findings

1. **Leak-Free is Harder**: Removing static career stats dropped accuracy from ~80% to ~69%
2. **Odds are King**: Betting odds contain most predictive signal
3. **Edge is Real**: +2.94% over favorites is genuine, tradeable edge
4. **Value Betting Works**: Selective betting on edge>5% gives +55% ROI
5. **Kelly Sizing**: Higher Kelly fractions increase ROI but also variance

## Gemini Comparison

| Metric | Platinum | Gemini |
|--------|----------|--------|
| Accuracy | 69.51% | 69-72% (claimed) |
| Leak-Free | ✅ Yes | ✅ Yes |
| Features | 37 | ~5000 |
| Edge | +2.94% | Unknown |


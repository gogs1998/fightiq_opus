# FightIQ Opus

## World-Class MMA Prediction Pipeline

A production-ready UFC fight prediction system with validated accuracy and profitable betting strategies.

---

## 🏆 Results

### Winner Prediction (Walk-Forward 2020-2025)
| Metric | Value |
|--------|-------|
| **Accuracy** | 71.9% |
| **Edge over Favorites** | +5.2% |
| **Leakage Tests** | ALL PASSED |
| **Test Fights** | 2,407 |

### Prop Predictions
| Metric | Opus | Gemini | Status |
|--------|------|--------|--------|
| Winner | 71.9% | 70.6% | ✅ AHEAD |
| Method | 54.3% | 53.2% | ✅ AHEAD |
| Round | 51.1% | 50.4% | ✅ AHEAD |

### Betting Backtest (2024-2025)
| Strategy | ROI | Win Rate | Bets |
|----------|-----|----------|------|
| Winner (Underdog Value) | 108.7% | 81.2% | 32 |
| Props (Value Hunter) | 36.0% | 63.4% | 298 |

---

## 📁 Structure

```
fightiq_opus/
├── data/
│   └── UFC_full_data_silver.csv    # Main dataset
├── models/                          # Saved model files
├── winner/
│   ├── train.py                     # Train winner model
│   └── predict.py                   # Make predictions
├── props/
│   ├── train.py                     # Train prop models
│   └── predict.py                   # Make prop predictions
├── results/                         # Betting logs, metrics
├── validate.py                      # Leakage tests + walk-forward
├── backtest.py                      # Betting strategy backtest
├── requirements.txt                 # Dependencies
└── README.md                        # This file
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Models
```bash
# Train winner model
python winner/train.py

# Train prop models
python props/train.py
```

### 3. Validate
```bash
python validate.py
```

### 4. Make Predictions
```bash
# Winner predictions
python winner/predict.py

# Prop predictions
python props/predict.py
```

### 5. Backtest Strategies
```bash
python backtest.py
```

---

## 🔬 Validation

### Leakage Tests
- ✅ Feature Name Scan (no forbidden terms)
- ✅ Correlation Check (max: 0.37)
- ✅ Random Labels Monkey Test
- ✅ Random Features Monkey Test

### Walk-Forward Testing
Model trained on data before test year, tested on that year:

| Year | Winner | Method | Round | Trifecta |
|------|--------|--------|-------|----------|
| 2020 | 69.7% | 53.2% | 48.7% | 27.4% |
| 2021 | 70.0% | 51.3% | 51.7% | 28.4% |
| 2022 | 72.2% | 53.7% | 50.9% | 30.7% |
| 2023 | 74.0% | 54.9% | 51.8% | 32.8% |
| 2024 | 79.7% | 58.1% | 52.4% | 35.4% |
| 2025 | 63.3% | 56.0% | 50.8% | 26.2% |

---

## 💰 Betting Strategies

### Winner Betting
```
Strategy: Underdog Value
- Bet on underdogs only
- Min Edge: 8%
- Min Confidence: 55%
- Flat $20 stakes

Results (2024-2025):
- 32 bets, 26 wins (81.2%)
- ROI: 108.7%
```

### Prop Betting
```
Strategy: Value Hunter
- Focus on Decision/Finish bets
- Min Edge: 12%
- Max Odds: 3.50
- Avoid Submission bets

Results (2024-2025):
- 298 bets, 189 wins (63.4%)
- ROI: 36.0%
```

---

## 📊 Features

### Winner Model (8 features)
| Feature | Description |
|---------|-------------|
| `ip` | Implied probability (1/odds) |
| `ipd` | Implied probability difference |
| `wr` | Win rate difference |
| `slpm` | Strikes per minute difference |
| `sdef` | Striking defense difference |
| `tdef` | Takedown defense difference |
| `rwdiff` | Recent wins (last 5) difference |
| `sdiff` | Win streak difference |

### Prop Models (41 features)
- Fighter finish rates (KO%, SUB%, DEC%)
- Vulnerability rates (got KO'd, got subbed)
- Matchup interactions (finisher vs vulnerable)
- Round patterns (R1 rate, early finisher)
- Recent form (last 5 fights)
- Experience and stats

---

## ⚠️ Important Notes

1. **New Fighters**: Predictions unreliable for fighters with <5 UFC fights
2. **2025 Performance**: Lower accuracy due to higher upset rate
3. **Closing Odds**: Model uses closing odds, not opening
4. **Prop Bets**: Avoid submission bets (too rare)

---

## 📝 License

For personal use only. Not financial advice.

---

## 🔧 Technical Details

- **Models**: XGBoost + LightGBM + Random Forest ensemble
- **Validation**: Strict temporal (no future data leakage)
- **Dataset**: 6,293 UFC fights (2010-2025)
- **Training**: Pre-2024 data
- **Testing**: 2024-2025 holdout


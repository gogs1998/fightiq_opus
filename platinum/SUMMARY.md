# PLATINUM PIPELINE - Final Summary

## 🏆 Winner Model (Leak-Free)

### Accuracy: 69.51% (+2.94% edge)

| Year | Accuracy | Favorites | Edge |
|------|----------|-----------|------|
| 2020 | 69.6% | 66.0% | +3.6% |
| 2021 | 66.7% | 64.2% | +2.5% |
| 2022 | 70.6% | 67.1% | +3.5% |
| 2023 | 72.1% | 69.2% | +2.9% |
| 2024 | 70.0% | 70.0% | +0.0% |
| 2025 | 67.5% | 61.4% | +6.0% |

### Betting ROI (2024-2025)
- **Value (edge>5%)**: +55% ROI
- **Kelly 0.25**: +173% ROI

---

## 🎲 Prop Models (Leak-Free)

| Metric | Opus | Gemini | Gap |
|--------|------|--------|-----|
| Winner | 66.1% | 71.1% | -5.0% |
| Method | 50.3% | 53.1% | -2.8% |
| Round | 49.2% | 50.6% | -1.4% |
| Trifecta | 32.9% | 33.7% | -0.8% |

---

## ✅ Leak-Free Verification

All features computed from rolling history:
- Elo ratings (updated chronologically)
- Win rates (rolling windows)
- Finish rates (rolling)
- Momentum/streaks (rolling)
- Odds (pre-fight)

**NO static career stats used.**

---

## Files

```
platinum/
├── train.py              # Winner model training
├── train_props_fast.py   # Props model training
├── betting_strategies.py # ROI analysis
├── boruta_selection.py   # Feature importance
├── README.md             # Documentation
└── SUMMARY.md            # This file
```

---

## vs Gemini

| Model | Opus | Gemini | Status |
|-------|------|--------|--------|
| Winner | 69.5% | 69-72% | ≈ TIED |
| Props Trifecta | 32.9% | 33.7% | -0.8% |
| Leak-Free | ✅ Yes | ✅ Yes | TIED |
| Features | 37 | ~5000 | Simpler |


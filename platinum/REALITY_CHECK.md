# Reality Check: MMA Prediction with Public Data

## The Leakage Problem

Both pipelines (Opus and Gemini) were suffering from **data leakage**:

| Pipeline | Claimed Accuracy | Leak Source | Real Accuracy |
|----------|-----------------|-------------|---------------|
| Opus Gold | 79.7% | Static career stats (`f_X_fighter_SlpM`) | ~64% |
| Gemini Master 3 | 72.38% | Unknown (likely similar) | ~64% |
| Platinum (leak-free) | 64% | None | 64% |

## What We Learned

### 1. Favorite Baseline is ~65%
The sportsbooks' odds predict winners correctly about 65% of the time. This is the floor.

### 2. Public Stats Add Almost Nothing
When using only legitimate pre-fight rolling stats:
- Walk-forward accuracy: **64%**
- Edge vs favorites: **-1%**

### 3. Why?
- Public statistics are already priced into the odds
- The market is efficient - sharps and models have the same data
- In-fight stats (strikes landed, etc.) are highly predictive but unavailable pre-fight

## Legitimate Pre-Fight Features

These are the features available BEFORE a fight:
1. **Odds** (implied probability)
2. **Rolling stats** (last 3, 5, 10 fights):
   - Win rate
   - Strike accuracy
   - Strike defense
   - Takedown accuracy
   - Takedown defense
   - Strikes per minute
3. **Physical attributes**: Height, reach
4. **Experience**: Fight number
5. **Age**

## The Hard Truth

To beat the market, you need:
1. **Private information** (injury reports, training camp intel)
2. **Faster odds** (line movement exploitation)
3. **Market inefficiency** (prop bets, regional events)
4. **Much more data** (video analysis, biomechanics)

Simple public statistics + ML = the same accuracy as betting favorites.

## Conclusion

The 70%+ accuracy claims from both pipelines were artifacts of data leakage.
The real achievable accuracy with public data is approximately **64-66%**, 
which provides **no edge** over simply betting favorites.


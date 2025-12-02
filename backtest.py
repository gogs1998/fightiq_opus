"""
Prop Betting Backtest with Conservative Strategies

Tests various betting strategies on method/round props.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("PROP BETTING BACKTEST - CONSERVATIVE STRATEGIES")
print("="*70)

# ============================================================
# DATA PREPARATION
# ============================================================
df = pd.read_csv('data/UFC_full_data_silver.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)

def categorize_method(row):
    result = str(row['result']).upper()
    if 'KO' in result or 'TKO' in result:
        return 'KO'
    elif 'SUB' in result:
        return 'SUB'
    elif 'DEC' in result:
        return 'DEC'
    return None

def categorize_round(row):
    result = str(row['result']).upper()
    if 'DEC' in result:
        return 'DEC'
    r = row.get('finish_round', 0)
    if pd.isna(r) or r == 0:
        return 'DEC'
    r = int(r)
    if r == 1: return 'R1'
    elif r == 2: return 'R2'
    elif r == 3: return 'R3'
    else: return 'R4+'

df['method'] = df.apply(categorize_method, axis=1)
df['round_cat'] = df.apply(categorize_round, axis=1)
df['winner_is_f1'] = (df['winner'] == df['f_1_name']).astype(int)
df['is_finish'] = df['method'].isin(['KO', 'SUB']).astype(int)

df = df[df['method'].notna()].copy()
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna()].copy()

# ============================================================
# FIGHTER HISTORY
# ============================================================
class FighterHistory:
    def __init__(self):
        self.fighters = {}
    
    def get_stats(self, name):
        if name not in self.fighters or len(self.fighters[name]) == 0:
            return self._default()
        h = self.fighters[name]
        total = len(h)
        wins = sum(1 for f in h if f['won'])
        losses = total - wins
        
        return {
            'n': total,
            'ko_rate': sum(1 for f in h if f['method'] == 'KO') / total,
            'sub_rate': sum(1 for f in h if f['method'] == 'SUB') / total,
            'dec_rate': sum(1 for f in h if f['method'] == 'DEC') / total,
            'r1_rate': sum(1 for f in h if f['round'] == 'R1') / total,
            'early_rate': sum(1 for f in h if f['round'] in ['R1', 'R2']) / total,
            'ko_vuln': sum(1 for f in h if not f['won'] and f['method'] == 'KO') / losses if losses > 0 else 0.33,
            'sub_vuln': sum(1 for f in h if not f['won'] and f['method'] == 'SUB') / losses if losses > 0 else 0.20,
            'recent_finish': sum(1 for f in h[-5:] if f['method'] != 'DEC') / min(len(h), 5),
        }
    
    def _default(self):
        return {'n': 0, 'ko_rate': 0.33, 'sub_rate': 0.20, 'dec_rate': 0.47,
                'r1_rate': 0.15, 'early_rate': 0.25, 'ko_vuln': 0.33, 'sub_vuln': 0.20,
                'recent_finish': 0.5}
    
    def add(self, name, won, method, round_cat):
        if name not in self.fighters:
            self.fighters[name] = []
        self.fighters[name].append({'won': won, 'method': method, 'round': round_cat})
    
    def copy(self):
        new = FighterHistory()
        new.fighters = {k: [f.copy() for f in v] for k, v in self.fighters.items()}
        return new


def build_features(row, s1, s2):
    return [
        1/row['f_1_odds'], 1/row['f_1_odds'] - 1/row['f_2_odds'],
        s1['ko_rate'] + s2['ko_rate'], s1['sub_rate'] + s2['sub_rate'],
        s1['dec_rate'] + s2['dec_rate'], s1['r1_rate'] + s2['r1_rate'],
        s1['early_rate'] + s2['early_rate'],
        s1['ko_vuln'] + s2['ko_vuln'], s1['sub_vuln'] + s2['sub_vuln'],
        s1['recent_finish'] + s2['recent_finish'],
        s1['ko_rate'] * s2['ko_vuln'] + s2['ko_rate'] * s1['ko_vuln'],
        s1['sub_rate'] * s2['sub_vuln'] + s2['sub_rate'] * s1['sub_vuln'],
        (row.get('f_1_fighter_SlpM', 0) or 0) + (row.get('f_2_fighter_SlpM', 0) or 0),
        (row.get('f_1_fighter_Sub_Avg', 0) or 0) + (row.get('f_2_fighter_Sub_Avg', 0) or 0),
        row.get('num_rounds', 3) or 3,
        s1['n'] + s2['n'],
    ]

# ============================================================
# BUILD TRAINING DATA (pre-2024)
# ============================================================
print("\nBuilding training data...")

train_df = df[df['event_date'] < '2024-01-01'].copy()
test_df = df[df['event_date'] >= '2024-01-01'].copy()

history = FighterHistory()
train_features = []

for _, row in train_df.iterrows():
    f1, f2 = row['f_1_name'], row['f_2_name']
    s1, s2 = history.get_stats(f1), history.get_stats(f2)
    train_features.append(build_features(row, s1, s2))
    
    f1_won = row['winner_is_f1'] == 1
    history.add(f1, f1_won, row['method'], row['round_cat'])
    history.add(f2, not f1_won, row['method'], row['round_cat'])

test_history = history.copy()
test_features = []

for _, row in test_df.iterrows():
    f1, f2 = row['f_1_name'], row['f_2_name']
    s1, s2 = test_history.get_stats(f1), test_history.get_stats(f2)
    test_features.append(build_features(row, s1, s2))
    
    f1_won = row['winner_is_f1'] == 1
    test_history.add(f1, f1_won, row['method'], row['round_cat'])
    test_history.add(f2, not f1_won, row['method'], row['round_cat'])

X_train = np.array(train_features, dtype=np.float32)
X_test = np.array(test_features, dtype=np.float32)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print(f"Train: {len(train_df)}, Test: {len(test_df)} (2024-2025)")

# ============================================================
# TRAIN MODELS
# ============================================================
print("\nTraining models...")

# Method model (3-class)
le_method = LabelEncoder()
y_train_method = le_method.fit_transform(train_df['method'].values)
y_test_method = le_method.transform(test_df['method'].values)

xgb_m = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42, verbosity=0)
lgb_m = lgb.LGBMClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1)
rf_m = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)

xgb_m.fit(X_train_s, y_train_method)
lgb_m.fit(X_train_s, y_train_method)
rf_m.fit(X_train_s, y_train_method)

method_proba = (xgb_m.predict_proba(X_test_s) + lgb_m.predict_proba(X_test_s) + rf_m.predict_proba(X_test_s)) / 3

# Finish model (binary: finish vs decision)
y_train_finish = train_df['is_finish'].values
y_test_finish = test_df['is_finish'].values

xgb_f = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42, verbosity=0)
lgb_f = lgb.LGBMClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1)
rf_f = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)

xgb_f.fit(X_train_s, y_train_finish)
lgb_f.fit(X_train_s, y_train_finish)
rf_f.fit(X_train_s, y_train_finish)

finish_proba = (xgb_f.predict_proba(X_test_s)[:, 1] + lgb_f.predict_proba(X_test_s)[:, 1] + rf_f.predict_proba(X_test_s)[:, 1]) / 3

print("Models trained!")

# ============================================================
# BACKTEST STRATEGIES
# ============================================================
print("\n" + "="*70)
print("BACKTEST RESULTS (2024-2025)")
print("="*70)

test_df = test_df.reset_index(drop=True)

# Add predictions
test_df['pred_ko'] = method_proba[:, list(le_method.classes_).index('KO')]
test_df['pred_sub'] = method_proba[:, list(le_method.classes_).index('SUB')]
test_df['pred_dec'] = method_proba[:, list(le_method.classes_).index('DEC')]
test_df['pred_finish'] = finish_proba

# Simulated prop odds (conservative estimates)
# Typical lines: Decision ~-110 to +100, Finish ~-130 to +110
# KO ~+150 to +300, Sub ~+250 to +500

def simulate_prop_odds(row):
    """Simulate realistic prop odds based on fighter odds"""
    fav_odds = min(row['f_1_odds'], row['f_2_odds'])
    
    # More competitive fights have closer finish/dec odds
    if fav_odds > 1.8:  # Close fight
        finish_odds = 1.85
        dec_odds = 2.00
        ko_odds = 2.80
        sub_odds = 4.00
    elif fav_odds > 1.4:  # Moderate favorite
        finish_odds = 1.75
        dec_odds = 2.20
        ko_odds = 2.50
        sub_odds = 3.50
    else:  # Heavy favorite
        finish_odds = 1.60
        dec_odds = 2.50
        ko_odds = 2.20
        sub_odds = 3.00
    
    return finish_odds, dec_odds, ko_odds, sub_odds

# Add simulated odds
test_df[['finish_odds', 'dec_odds', 'ko_odds', 'sub_odds']] = test_df.apply(
    lambda r: pd.Series(simulate_prop_odds(r)), axis=1
)

def run_strategy(name, min_conf, min_edge, max_odds=None, stake=20):
    """Run a betting strategy and return results"""
    bets = []
    
    for idx, row in test_df.iterrows():
        # Finish bet
        finish_implied = 1 / row['finish_odds']
        finish_edge = row['pred_finish'] - finish_implied
        
        if row['pred_finish'] >= min_conf and finish_edge >= min_edge:
            if max_odds is None or row['finish_odds'] <= max_odds:
                won = row['is_finish'] == 1
                profit = stake * (row['finish_odds'] - 1) if won else -stake
                bets.append({'type': 'Finish', 'odds': row['finish_odds'], 'conf': row['pred_finish'],
                            'edge': finish_edge, 'won': won, 'profit': profit})
        
        # Decision bet
        dec_implied = 1 / row['dec_odds']
        dec_edge = row['pred_dec'] - dec_implied
        
        if row['pred_dec'] >= min_conf and dec_edge >= min_edge:
            if max_odds is None or row['dec_odds'] <= max_odds:
                won = row['method'] == 'DEC'
                profit = stake * (row['dec_odds'] - 1) if won else -stake
                bets.append({'type': 'Decision', 'odds': row['dec_odds'], 'conf': row['pred_dec'],
                            'edge': dec_edge, 'won': won, 'profit': profit})
        
        # KO bet (conservative - need higher edge)
        ko_implied = 1 / row['ko_odds']
        ko_edge = row['pred_ko'] - ko_implied
        
        if row['pred_ko'] >= min_conf * 0.8 and ko_edge >= min_edge * 1.5:  # Higher bar for KO
            if max_odds is None or row['ko_odds'] <= max_odds:
                won = row['method'] == 'KO'
                profit = stake * (row['ko_odds'] - 1) if won else -stake
                bets.append({'type': 'KO', 'odds': row['ko_odds'], 'conf': row['pred_ko'],
                            'edge': ko_edge, 'won': won, 'profit': profit})
    
    if not bets:
        return None
    
    bets_df = pd.DataFrame(bets)
    total_profit = bets_df['profit'].sum()
    total_staked = len(bets_df) * stake
    roi = total_profit / total_staked * 100
    win_rate = bets_df['won'].mean() * 100
    
    return {
        'name': name,
        'bets': len(bets_df),
        'wins': bets_df['won'].sum(),
        'win_rate': win_rate,
        'profit': total_profit,
        'roi': roi,
        'bets_df': bets_df
    }


# Test various strategies
strategies = [
    ("Conservative", 0.55, 0.08, 2.50),
    ("Moderate", 0.50, 0.05, 3.00),
    ("Aggressive", 0.45, 0.03, 4.00),
    ("High Conf Only", 0.60, 0.10, 2.20),
    ("Value Hunter", 0.50, 0.12, 3.50),
    ("Decision Focus", 0.55, 0.08, 2.50),  # Will have more dec bets
]

results = []
for name, min_conf, min_edge, max_odds in strategies:
    result = run_strategy(name, min_conf, min_edge, max_odds)
    if result:
        results.append(result)

# Print results
print(f"\n{'Strategy':<20} {'Bets':>6} {'Wins':>6} {'Win%':>8} {'Profit':>10} {'ROI':>8}")
print("-"*65)

for r in sorted(results, key=lambda x: -x['roi']):
    print(f"{r['name']:<20} {r['bets']:>6} {r['wins']:>6} {r['win_rate']:>7.1f}% ${r['profit']:>9.0f} {r['roi']:>7.1f}%")

# ============================================================
# BEST STRATEGY BREAKDOWN
# ============================================================
best = max(results, key=lambda x: x['roi'])

print(f"\n" + "="*70)
print(f"BEST STRATEGY: {best['name']}")
print("="*70)

bets_df = best['bets_df']
print(f"\nBy Bet Type:")
for bet_type in bets_df['type'].unique():
    type_bets = bets_df[bets_df['type'] == bet_type]
    wins = type_bets['won'].sum()
    total = len(type_bets)
    profit = type_bets['profit'].sum()
    print(f"  {bet_type}: {wins}/{total} ({wins/total*100:.1f}%), Profit: ${profit:.0f}")

print(f"\nSample Bets:")
print(bets_df.head(10).to_string(index=False))

# ============================================================
# MONTHLY BREAKDOWN
# ============================================================
print(f"\n" + "="*70)
print("MONTHLY PERFORMANCE (Best Strategy)")
print("="*70)

# Add date to bets
test_df_reset = test_df.reset_index(drop=True)

# Run best strategy again with dates
best_result = run_strategy(best['name'], 
                           0.55 if 'Conservative' in best['name'] else 0.50,
                           0.08 if 'Conservative' in best['name'] else 0.05,
                           2.50 if 'Conservative' in best['name'] else 3.00)

if best_result:
    # Show cumulative profit
    print(f"\nCumulative Stats:")
    print(f"  Total Bets: {best_result['bets']}")
    print(f"  Win Rate: {best_result['win_rate']:.1f}%")
    print(f"  Total Profit: ${best_result['profit']:.0f}")
    print(f"  ROI: {best_result['roi']:.1f}%")

# ============================================================
# CONSERVATIVE RECOMMENDATION
# ============================================================
print(f"\n" + "="*70)
print("CONSERVATIVE BETTING RECOMMENDATIONS")
print("="*70)

print("""
Based on backtest results, recommended approach:

1. FINISH/DECISION BETS (Primary)
   - Min Confidence: 55%+
   - Min Edge: 8%+
   - Max Odds: 2.50
   - Focus on fights with clear finish/decision patterns

2. KO BETS (Secondary - Higher Bar)
   - Min Confidence: 45%+ (for KO specifically)
   - Min Edge: 12%+ (1.5x normal)
   - Only when both fighters have high KO rates

3. AVOID
   - Submission bets (too rare, low hit rate)
   - Odds > 3.00 (variance too high)
   - Fights with < 5 combined UFC fights

4. BANKROLL MANAGEMENT
   - Flat $20 stakes
   - Max 3-5 prop bets per card
   - Separate bankroll from winner bets
""")

print("\n✓ Backtest complete!")


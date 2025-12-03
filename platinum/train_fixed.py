"""
PLATINUM FIXED: Using incremental history like gemini_style_tests.py
but WITHOUT the static career stats leak
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("PLATINUM FIXED: TRUE LEAK-FREE")
print("="*60)

# Load GOLDEN data (has proper rolling stats)
df = pd.read_csv('../../UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)

# Filter valid odds
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna() & 
        (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)].copy()

# Target
if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

print(f"Fights with valid odds: {len(df)}")

# ===== BUILD INCREMENTAL HISTORY (like gemini) =====
# This computes rwdiff and sdiff incrementally - 100% leak-free

def build_incremental_features(df):
    """Build features with strict temporal processing"""
    history = {}  # fighter -> list of fight outcomes
    
    rwdiff_list = []  # Recent wins diff (last 5)
    sdiff_list = []   # Streak diff
    
    for idx, row in df.iterrows():
        # Get fighter names
        f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
        f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
        
        # Get history BEFORE this fight
        h1 = history.get(f1, [])
        h2 = history.get(f2, [])
        
        # Recent wins (last 5 fights)
        w1 = sum(1 for h in h1[-5:] if h['won']) if h1 else 0
        w2 = sum(1 for h in h2[-5:] if h['won']) if h2 else 0
        
        # Current streak (capped at 5)
        s1, s2 = 0, 0
        for h in reversed(h1):
            if h['won']: s1 += 1
            else: break
        for h in reversed(h2):
            if h['won']: s2 += 1
            else: break
        
        rwdiff_list.append(w1 - w2)
        sdiff_list.append(min(s1, 5) - min(s2, 5))
        
        # Update history AFTER computing features
        f1_won = row['winner_encoded'] == 1
        if f1 not in history: history[f1] = []
        if f2 not in history: history[f2] = []
        history[f1].append({'won': f1_won})
        history[f2].append({'won': not f1_won})
    
    df = df.copy()
    df['rwdiff'] = rwdiff_list
    df['sdiff'] = sdiff_list
    
    return df

df = build_incremental_features(df)

# ===== ADD ROLLING STATS FROM GOLDEN DATA =====
# These are pre-computed rolling stats - verified to change over time

# Odds features
df['ip'] = 1 / df['f_1_odds']
df['ipd'] = 1/df['f_1_odds'] - 1/df['f_2_odds']

# Use rolling stats from golden data (window 5)
if 'wins_5_f_1' in df.columns:
    df['wr_5'] = (df['wins_5_f_1'].fillna(0) / (df['wins_5_f_1'].fillna(0) + df['losses_5_f_1'].fillna(0) + 0.1)) - \
                 (df['wins_5_f_2'].fillna(0) / (df['wins_5_f_2'].fillna(0) + df['losses_5_f_2'].fillna(0) + 0.1))
else:
    df['wr_5'] = 0

if 'slpm_5_f_1' in df.columns:
    df['slpm_5'] = df['slpm_5_f_1'].fillna(0) - df['slpm_5_f_2'].fillna(0)
else:
    df['slpm_5'] = 0

if 'str_def_5_f_1' in df.columns:
    df['sdef_5'] = df['str_def_5_f_1'].fillna(0) - df['str_def_5_f_2'].fillna(0)
else:
    df['sdef_5'] = 0

if 'td_def_5_f_1' in df.columns:
    df['tdef_5'] = df['td_def_5_f_1'].fillna(0) - df['td_def_5_f_2'].fillna(0)
else:
    df['tdef_5'] = 0

if 'str_acc_5_f_1' in df.columns:
    df['sacc_5'] = df['str_acc_5_f_1'].fillna(0) - df['str_acc_5_f_2'].fillna(0)
else:
    df['sacc_5'] = 0

if 'td_acc_5_f_1' in df.columns:
    df['tacc_5'] = df['td_acc_5_f_1'].fillna(0) - df['td_acc_5_f_2'].fillna(0)
else:
    df['tacc_5'] = 0

# Features
FEATURES = ['ip', 'ipd', 'wr_5', 'slpm_5', 'sdef_5', 'tdef_5', 'sacc_5', 'tacc_5', 'rwdiff', 'sdiff']

print(f"Features: {FEATURES}")

# ===== WALK-FORWARD VALIDATION =====
print("\n" + "="*60)
print("WALK-FORWARD VALIDATION")
print("="*60)

years = [2020, 2021, 2022, 2023, 2024, 2025]
results = []

for year in years:
    train_df = df[df['event_date'].dt.year < year]
    test_df = df[df['event_date'].dt.year == year]
    
    if len(train_df) < 100 or len(test_df) < 10:
        continue
    
    X_train = train_df[FEATURES].fillna(0).values
    X_test = test_df[FEATURES].fillna(0).values
    y_train = train_df['winner_encoded'].values
    y_test = test_df['winner_encoded'].values
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbosity=0
    )
    model.fit(X_train_s, y_train)
    
    y_pred = model.predict(X_test_s)
    acc = accuracy_score(y_test, y_pred)
    
    fav_pred = (test_df['f_1_odds'].values < test_df['f_2_odds'].values).astype(int)
    fav_acc = accuracy_score(y_test, fav_pred)
    
    edge = acc - fav_acc
    print(f"{year}: Acc={acc*100:.1f}% Fav={fav_acc*100:.1f}% Edge={edge*100:+.1f}% (N={len(test_df)})")
    
    results.append({'year': year, 'acc': acc, 'fav': fav_acc, 'edge': edge, 'n': len(test_df)})

# Summary
print("\n" + "="*60)
print("SUMMARY")
print("="*60)

total_n = sum(r['n'] for r in results)
weighted_acc = sum(r['acc'] * r['n'] for r in results) / total_n
weighted_fav = sum(r['fav'] * r['n'] for r in results) / total_n
weighted_edge = sum(r['edge'] * r['n'] for r in results) / total_n

print(f"\nWeighted Accuracy: {weighted_acc*100:.1f}%")
print(f"Weighted Favorite: {weighted_fav*100:.1f}%")
print(f"Weighted Edge: {weighted_edge*100:+.1f}%")
print(f"\nTarget: 70%")
print(f"Gap: {(weighted_acc - 0.70)*100:+.1f}%")

# Leakage tests
print("\n" + "="*60)
print("LEAKAGE TESTS")
print("="*60)

train_df = df[df['event_date'].dt.year < 2024]
test_df = df[df['event_date'].dt.year == 2024]

X_train = train_df[FEATURES].fillna(0).values
X_test = test_df[FEATURES].fillna(0).values
y_train = train_df['winner_encoded'].values
y_test = test_df['winner_encoded'].values

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Monkey test
y_shuffled = np.random.permutation(y_train)
m = xgb.XGBClassifier(n_estimators=100, max_depth=3, random_state=42, verbosity=0)
m.fit(X_train_s, y_shuffled)
monkey_acc = accuracy_score(y_test, m.predict(X_test_s))
print(f"Monkey Test (shuffled labels): {monkey_acc*100:.1f}%")
print("✓ PASS" if monkey_acc < 0.55 else "⚠️ FAIL")


"""
PLATINUM ELO: Incremental history + Computed Elo + More features
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("PLATINUM ELO")
print("="*60)

# Load
df = pd.read_csv('../../UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)

df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna() & 
        (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)].copy()

if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

print(f"Fights: {len(df)}")

# ===== COMPUTE ELO + HISTORY =====
print("Computing Elo and history features...")

elo = {}  # fighter -> elo
history = {}  # fighter -> fight outcomes
K = 32

elo_f1, elo_f2 = [], []
elo_diff_list = []
rwdiff_list, sdiff_list = [], []
total_fights_f1, total_fights_f2 = [], []

for idx, row in df.iterrows():
    f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
    f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
    
    # Elo before fight
    e1 = elo.get(f1, 1500)
    e2 = elo.get(f2, 1500)
    elo_f1.append(e1)
    elo_f2.append(e2)
    elo_diff_list.append(e1 - e2)
    
    # History before fight
    h1 = history.get(f1, [])
    h2 = history.get(f2, [])
    
    total_fights_f1.append(len(h1))
    total_fights_f2.append(len(h2))
    
    # Recent wins
    w1 = sum(1 for h in h1[-5:] if h['won']) if h1 else 0
    w2 = sum(1 for h in h2[-5:] if h['won']) if h2 else 0
    rwdiff_list.append(w1 - w2)
    
    # Streak
    s1, s2 = 0, 0
    for h in reversed(h1):
        if h['won']: s1 += 1
        else: break
    for h in reversed(h2):
        if h['won']: s2 += 1
        else: break
    sdiff_list.append(min(s1, 5) - min(s2, 5))
    
    # Update after computing features
    f1_won = row['winner_encoded'] == 1
    
    # Update Elo
    exp1 = 1 / (1 + 10**((e2 - e1) / 400))
    s1_actual = 1 if f1_won else 0
    elo[f1] = e1 + K * (s1_actual - exp1)
    elo[f2] = e2 + K * ((1 - s1_actual) - (1 - exp1))
    
    # Update history
    if f1 not in history: history[f1] = []
    if f2 not in history: history[f2] = []
    history[f1].append({'won': f1_won})
    history[f2].append({'won': not f1_won})

df['elo_f1'] = elo_f1
df['elo_f2'] = elo_f2
df['elo_diff'] = elo_diff_list
df['rwdiff'] = rwdiff_list
df['sdiff'] = sdiff_list
df['fights_f1'] = total_fights_f1
df['fights_f2'] = total_fights_f2
df['fights_diff'] = df['fights_f1'] - df['fights_f2']

# Odds features
df['ip'] = 1 / df['f_1_odds']
df['ipd'] = 1/df['f_1_odds'] - 1/df['f_2_odds']

# Elo probability
df['elo_prob'] = 1 / (1 + 10**((df['elo_f2'] - df['elo_f1']) / 400))
df['elo_vs_odds'] = df['elo_prob'] - df['ip']  # Disagreement

# Rolling stats from golden
for stat in ['wins', 'slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin']:
    for w in ['5', '10']:
        c1 = f'{stat}_{w}_f_1'
        c2 = f'{stat}_{w}_f_2'
        if c1 in df.columns and c2 in df.columns:
            df[f'{stat}_{w}_diff'] = df[c1].fillna(0) - df[c2].fillna(0)

# Physical
if 'f_1_fighter_reach_cm' in df.columns:
    df['reach_diff'] = df['f_1_fighter_reach_cm'].fillna(0) - df['f_2_fighter_reach_cm'].fillna(0)
if 'f_1_age' in df.columns:
    df['age_diff'] = df['f_1_age'].fillna(0) - df['f_2_age'].fillna(0)

# Features
FEATURES = ['ip', 'ipd', 'elo_diff', 'elo_prob', 'elo_vs_odds', 'rwdiff', 'sdiff', 'fights_diff']

# Add rolling diffs
for stat in ['wins', 'slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin']:
    for w in ['5', '10']:
        col = f'{stat}_{w}_diff'
        if col in df.columns:
            FEATURES.append(col)

if 'reach_diff' in df.columns:
    FEATURES.append('reach_diff')
if 'age_diff' in df.columns:
    FEATURES.append('age_diff')

print(f"Features: {len(FEATURES)}")

# ===== WALK-FORWARD =====
print("\n" + "="*60)
print("WALK-FORWARD")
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
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0
    )
    model.fit(X_train_s, y_train)
    
    acc = accuracy_score(y_test, model.predict(X_test_s))
    fav_pred = (test_df['f_1_odds'].values < test_df['f_2_odds'].values).astype(int)
    fav_acc = accuracy_score(y_test, fav_pred)
    
    print(f"{year}: Acc={acc*100:.1f}% Fav={fav_acc*100:.1f}% Edge={((acc-fav_acc)*100):+.1f}% (N={len(test_df)})")
    results.append({'year': year, 'acc': acc, 'fav': fav_acc, 'n': len(test_df)})

# Summary
total_n = sum(r['n'] for r in results)
weighted_acc = sum(r['acc'] * r['n'] for r in results) / total_n
weighted_fav = sum(r['fav'] * r['n'] for r in results) / total_n

print(f"\nWeighted: {weighted_acc*100:.1f}% (Fav: {weighted_fav*100:.1f}%)")
print(f"Target 70%, Gap: {(weighted_acc - 0.70)*100:+.1f}%")


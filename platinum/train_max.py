"""
PLATINUM MAX: Everything we have
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("PLATINUM MAX: ALL FEATURES")
print("="*60)

df = pd.read_csv('../../UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna() & 
        (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)].copy()

if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

print(f"Fights: {len(df)}")

# ===== COMPUTE ELO + HISTORY =====
elo, history = {}, {}
K = 32
elo_f1, elo_f2, rwdiff, sdiff = [], [], [], []
wr_5_list, wr_10_list = [], []

for idx, row in df.iterrows():
    f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
    f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
    
    e1, e2 = elo.get(f1, 1500), elo.get(f2, 1500)
    elo_f1.append(e1)
    elo_f2.append(e2)
    
    h1, h2 = history.get(f1, []), history.get(f2, [])
    
    # Win rates over different windows
    wr5_1 = sum(1 for h in h1[-5:] if h) / max(len(h1[-5:]), 1) if h1 else 0.5
    wr5_2 = sum(1 for h in h2[-5:] if h) / max(len(h2[-5:]), 1) if h2 else 0.5
    wr10_1 = sum(1 for h in h1[-10:] if h) / max(len(h1[-10:]), 1) if h1 else 0.5
    wr10_2 = sum(1 for h in h2[-10:] if h) / max(len(h2[-10:]), 1) if h2 else 0.5
    
    wr_5_list.append(wr5_1 - wr5_2)
    wr_10_list.append(wr10_1 - wr10_2)
    
    # Recent wins & streak
    w1 = sum(1 for h in h1[-5:] if h) if h1 else 0
    w2 = sum(1 for h in h2[-5:] if h) if h2 else 0
    rwdiff.append(w1 - w2)
    
    s1, s2 = 0, 0
    for h in reversed(h1):
        if h: s1 += 1
        else: break
    for h in reversed(h2):
        if h: s2 += 1
        else: break
    sdiff.append(min(s1,5) - min(s2,5))
    
    # Update
    f1_won = row['winner_encoded'] == 1
    exp1 = 1 / (1 + 10**((e2-e1)/400))
    elo[f1] = e1 + K * ((1 if f1_won else 0) - exp1)
    elo[f2] = e2 + K * ((0 if f1_won else 1) - (1 - exp1))
    if f1 not in history: history[f1] = []
    if f2 not in history: history[f2] = []
    history[f1].append(f1_won)
    history[f2].append(not f1_won)

df['elo_f1'] = elo_f1
df['elo_f2'] = elo_f2
df['elo_diff'] = df['elo_f1'] - df['elo_f2']
df['elo_prob'] = 1 / (1 + 10**(-df['elo_diff']/400))
df['rwdiff'] = rwdiff
df['sdiff'] = sdiff
df['wr_5_computed'] = wr_5_list
df['wr_10_computed'] = wr_10_list

# Odds
df['ip'] = 1 / df['f_1_odds']
df['ipd'] = 1/df['f_1_odds'] - 1/df['f_2_odds']
df['elo_vs_odds'] = df['elo_prob'] - df['ip']

# Collect ALL rolling features
WINDOWS = ['3', '5', '10', '15']
rolling_features = []

for w in WINDOWS:
    for stat in ['wins', 'losses', 'slpm', 'sapm', 'str_acc', 'str_def', 'td_acc', 'td_def', 
                 'dynamika', 'chin', 'cardio', 'speed', 'timing', 'footwork', 'punching_power']:
        c1, c2 = f'{stat}_{w}_f_1', f'{stat}_{w}_f_2'
        if c1 in df.columns and c2 in df.columns:
            diff = f'{stat}_{w}_diff'
            df[diff] = df[c1].fillna(0) - df[c2].fillna(0)
            rolling_features.append(diff)

# Physical
if 'f_1_fighter_reach_cm' in df.columns:
    df['reach_diff'] = df['f_1_fighter_reach_cm'].fillna(0) - df['f_2_fighter_reach_cm'].fillna(0)
if 'f_1_age' in df.columns:
    df['age_diff'] = df['f_1_age'].fillna(0) - df['f_2_age'].fillna(0)

# Base features
FEATURES = ['ip', 'ipd', 'elo_diff', 'elo_prob', 'elo_vs_odds', 'rwdiff', 'sdiff', 
            'wr_5_computed', 'wr_10_computed', 'reach_diff', 'age_diff'] + rolling_features
FEATURES = [f for f in FEATURES if f in df.columns]
FEATURES = list(set(FEATURES))

print(f"Features: {len(FEATURES)}")

# ===== WALK-FORWARD =====
print("\n" + "="*60)
print("WALK-FORWARD")
print("="*60)

years = [2020, 2021, 2022, 2023, 2024, 2025]
results = []
all_preds, all_true = [], []

for year in years:
    train = df[df['event_date'].dt.year < year]
    test = df[df['event_date'].dt.year == year]
    
    if len(train) < 100 or len(test) < 10:
        continue
    
    X_tr = train[FEATURES].fillna(0).values
    X_te = test[FEATURES].fillna(0).values
    y_tr = train['winner_encoded'].values
    y_te = test['winner_encoded'].values
    
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)
    
    # XGB
    xgb_m = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, 
                               subsample=0.8, colsample_bytree=0.6, random_state=42, verbosity=0)
    xgb_m.fit(X_tr, y_tr)
    xgb_p = xgb_m.predict_proba(X_te)[:, 1]
    
    # LGB
    lgb_m = lgb.LGBMClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.6, random_state=42, verbose=-1)
    lgb_m.fit(X_tr, y_tr)
    lgb_p = lgb_m.predict_proba(X_te)[:, 1]
    
    # Ensemble
    ens_p = 0.5 * xgb_p + 0.5 * lgb_p
    ens_pred = (ens_p > 0.5).astype(int)
    
    acc = accuracy_score(y_te, ens_pred)
    fav = (test['f_1_odds'].values < test['f_2_odds'].values).astype(int)
    fav_acc = accuracy_score(y_te, fav)
    
    all_preds.extend(ens_pred.tolist())
    all_true.extend(y_te.tolist())
    
    print(f"{year}: Acc={acc*100:.1f}% Fav={fav_acc*100:.1f}% Edge={((acc-fav_acc)*100):+.1f}% (N={len(test)})")
    results.append({'year': year, 'acc': acc, 'fav': fav_acc, 'n': len(test)})

# Summary
total_n = sum(r['n'] for r in results)
weighted_acc = sum(r['acc'] * r['n'] for r in results) / total_n
weighted_fav = sum(r['fav'] * r['n'] for r in results) / total_n
overall = accuracy_score(all_true, all_preds)

print(f"\nWeighted: {weighted_acc*100:.1f}% | Overall: {overall*100:.1f}%")
print(f"Favorites: {weighted_fav*100:.1f}%")
print(f"Target 70%, Gap: {(weighted_acc - 0.70)*100:+.1f}%")

if weighted_acc >= 0.70:
    print("\n🎯 TARGET ACHIEVED!")
elif weighted_acc >= 0.68:
    print("\n📈 Getting close!")


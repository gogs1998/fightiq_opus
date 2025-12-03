"""
PLATINUM PUSH 2: More features + LightGBM ensemble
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
print("PLATINUM PUSH 2")
print("="*60)

df = pd.read_csv('../../UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna() & 
        (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)].copy()

if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

print(f"Fights: {len(df)}")

# Ratings + History
rating = {}
K = 40
history = {}

lists = {
    'elo_diff': [], 'elo_prob': [], 'rwdiff': [], 'sdiff': [], 'momentum': [],
    'total_fights_diff': [], 'win_rate_all_diff': [],
    'finish_rate_diff': [], 'been_finished_diff': [],
    'avg_opp_elo_diff': []
}

opp_elo_history = {}  # fighter -> list of opponent elos

for idx, row in df.iterrows():
    f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
    f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
    
    r1 = rating.get(f1, 1500)
    r2 = rating.get(f2, 1500)
    
    lists['elo_diff'].append(r1 - r2)
    exp1 = 1 / (1 + 10**((r2 - r1) / 400))
    lists['elo_prob'].append(exp1)
    
    h1, h2 = history.get(f1, []), history.get(f2, [])
    
    # Total fights
    lists['total_fights_diff'].append(len(h1) - len(h2))
    
    # All-time win rate
    wr1 = sum(1 for h in h1 if h['won']) / max(len(h1), 1) if h1 else 0.5
    wr2 = sum(1 for h in h2 if h['won']) / max(len(h2), 1) if h2 else 0.5
    lists['win_rate_all_diff'].append(wr1 - wr2)
    
    # Recent
    w1 = sum(1 for h in h1[-5:] if h['won']) if h1 else 0
    w2 = sum(1 for h in h2[-5:] if h['won']) if h2 else 0
    lists['rwdiff'].append(w1 - w2)
    
    s1, s2 = 0, 0
    for h in reversed(h1):
        if h['won']: s1 += 1
        else: break
    for h in reversed(h2):
        if h['won']: s2 += 1
        else: break
    lists['sdiff'].append(min(s1,5) - min(s2,5))
    
    m1 = sum((i+1) * h['won'] for i, h in enumerate(h1[-5:])) / 15 if h1 else 0
    m2 = sum((i+1) * h['won'] for i, h in enumerate(h2[-5:])) / 15 if h2 else 0
    lists['momentum'].append(m1 - m2)
    
    fin1 = sum(1 for h in h1 if h.get('finish')) / max(len(h1), 1) if h1 else 0
    fin2 = sum(1 for h in h2 if h.get('finish')) / max(len(h2), 1) if h2 else 0
    lists['finish_rate_diff'].append(fin1 - fin2)
    
    been1 = sum(1 for h in h1 if h.get('been_finished')) / max(len(h1), 1) if h1 else 0
    been2 = sum(1 for h in h2 if h.get('been_finished')) / max(len(h2), 1) if h2 else 0
    lists['been_finished_diff'].append(been1 - been2)
    
    # Average opponent quality
    opp1 = opp_elo_history.get(f1, [])
    opp2 = opp_elo_history.get(f2, [])
    avg_opp1 = np.mean(opp1[-10:]) if opp1 else 1500
    avg_opp2 = np.mean(opp2[-10:]) if opp2 else 1500
    lists['avg_opp_elo_diff'].append(avg_opp1 - avg_opp2)
    
    # Update
    f1_won = row['winner_encoded'] == 1
    method = str(row.get('method', '')).lower()
    is_finish = 'ko' in method or 'tko' in method or 'sub' in method
    
    K_adj = K * (1.15 if is_finish else 1.0)
    rating[f1] = r1 + K_adj * ((1 if f1_won else 0) - exp1)
    rating[f2] = r2 + K_adj * ((0 if f1_won else 1) - (1 - exp1))
    
    if f1 not in history: history[f1] = []
    if f2 not in history: history[f2] = []
    history[f1].append({'won': f1_won, 'finish': is_finish and f1_won, 'been_finished': is_finish and not f1_won})
    history[f2].append({'won': not f1_won, 'finish': is_finish and not f1_won, 'been_finished': is_finish and f1_won})
    
    if f1 not in opp_elo_history: opp_elo_history[f1] = []
    if f2 not in opp_elo_history: opp_elo_history[f2] = []
    opp_elo_history[f1].append(r2)
    opp_elo_history[f2].append(r1)

for k, v in lists.items():
    df[k] = v

# Odds
df['ip'] = 1 / df['f_1_odds']
df['ipd'] = 1/df['f_1_odds'] - 1/df['f_2_odds']
df['elo_vs_odds'] = df['elo_prob'] - df['ip']

# Rolling from golden
for stat in ['slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin', 'cardio', 'speed', 'timing']:
    for w in ['5', '10']:
        c1, c2 = f'{stat}_{w}_f_1', f'{stat}_{w}_f_2'
        if c1 in df.columns:
            df[f'{stat}_{w}_diff'] = df[c1].fillna(0) - df[c2].fillna(0)

FEATURES = list(lists.keys()) + ['ip', 'ipd', 'elo_vs_odds']
for stat in ['slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin', 'cardio', 'speed', 'timing']:
    for w in ['5', '10']:
        col = f'{stat}_{w}_diff'
        if col in df.columns:
            FEATURES.append(col)

print(f"Features: {len(FEATURES)}")

# Walk-forward
print("\n" + "="*60)
print("WALK-FORWARD")
print("="*60)

years = [2020, 2021, 2022, 2023, 2024, 2025]
results = []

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
    xgb_m = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.03,
                               subsample=0.8, colsample_bytree=0.7, random_state=42, verbosity=0)
    xgb_m.fit(X_tr, y_tr)
    xgb_p = xgb_m.predict_proba(X_te)[:, 1]
    
    # LGB
    lgb_m = lgb.LGBMClassifier(n_estimators=200, max_depth=4, learning_rate=0.03,
                                subsample=0.8, colsample_bytree=0.7, random_state=42, verbose=-1)
    lgb_m.fit(X_tr, y_tr)
    lgb_p = lgb_m.predict_proba(X_te)[:, 1]
    
    # Ensemble
    ens_p = 0.5 * xgb_p + 0.5 * lgb_p
    pred = (ens_p > 0.5).astype(int)
    
    acc = accuracy_score(y_te, pred)
    fav = (test['f_1_odds'].values < test['f_2_odds'].values).astype(int)
    fav_acc = accuracy_score(y_te, fav)
    
    print(f"{year}: Acc={acc*100:.1f}% Fav={fav_acc*100:.1f}% Edge={((acc-fav_acc)*100):+.1f}% (N={len(test)})")
    results.append({'year': year, 'acc': acc, 'fav': fav_acc, 'n': len(test)})

total_n = sum(r['n'] for r in results)
weighted_acc = sum(r['acc'] * r['n'] for r in results) / total_n
weighted_fav = sum(r['fav'] * r['n'] for r in results) / total_n

print(f"\nWeighted: {weighted_acc*100:.1f}% | Edge: {((weighted_acc-weighted_fav)*100):+.1f}%")
print(f"Target 70%, Gap: {(weighted_acc - 0.70)*100:+.1f}%")

if weighted_acc >= 0.70:
    print("\n🎯 TARGET ACHIEVED!")


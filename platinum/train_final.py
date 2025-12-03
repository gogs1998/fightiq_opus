"""
PLATINUM FINAL: Best configuration
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("PLATINUM FINAL")
print("="*60)

df = pd.read_csv('../../UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna() & 
        (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)].copy()

if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

print(f"Fights: {len(df)}")

# Compute features
elo, history = {}, {}
K = 40

elo_diff_list, rwdiff_list, sdiff_list, momentum_list = [], [], [], []

for idx, row in df.iterrows():
    f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
    f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
    
    e1, e2 = elo.get(f1, 1500), elo.get(f2, 1500)
    elo_diff_list.append(e1 - e2)
    
    h1, h2 = history.get(f1, []), history.get(f2, [])
    
    w1 = sum(h1[-5:]) if h1 else 0
    w2 = sum(h2[-5:]) if h2 else 0
    rwdiff_list.append(w1 - w2)
    
    s1, s2 = 0, 0
    for w in reversed(h1):
        if w: s1 += 1
        else: break
    for w in reversed(h2):
        if w: s2 += 1
        else: break
    sdiff_list.append(min(s1,5) - min(s2,5))
    
    m1 = sum((i+1) * w for i, w in enumerate(h1[-5:])) / 15 if h1 else 0
    m2 = sum((i+1) * w for i, w in enumerate(h2[-5:])) / 15 if h2 else 0
    momentum_list.append(m1 - m2)
    
    f1_won = row['winner_encoded'] == 1
    exp1 = 1 / (1 + 10**((e2-e1)/400))
    elo[f1] = e1 + K * ((1 if f1_won else 0) - exp1)
    elo[f2] = e2 + K * ((0 if f1_won else 1) - (1 - exp1))
    if f1 not in history: history[f1] = []
    if f2 not in history: history[f2] = []
    history[f1].append(f1_won)
    history[f2].append(not f1_won)

df['elo_diff'] = elo_diff_list
df['rwdiff'] = rwdiff_list
df['sdiff'] = sdiff_list
df['momentum'] = momentum_list

df['ip'] = 1 / df['f_1_odds']
df['ipd'] = 1/df['f_1_odds'] - 1/df['f_2_odds']
df['elo_prob'] = 1 / (1 + 10**(-df['elo_diff']/400))
df['elo_vs_odds'] = df['elo_prob'] - df['ip']

# Rolling stats
if 'slpm_5_f_1' in df.columns:
    df['slpm_diff'] = df['slpm_5_f_1'].fillna(0) - df['slpm_5_f_2'].fillna(0)
if 'str_acc_5_f_1' in df.columns:
    df['str_acc_diff'] = df['str_acc_5_f_1'].fillna(0) - df['str_acc_5_f_2'].fillna(0)
if 'td_acc_5_f_1' in df.columns:
    df['td_acc_diff'] = df['td_acc_5_f_1'].fillna(0) - df['td_acc_5_f_2'].fillna(0)
if 'dynamika_5_f_1' in df.columns:
    df['dynamika_diff'] = df['dynamika_5_f_1'].fillna(0) - df['dynamika_5_f_2'].fillna(0)

FEATURES = ['ip', 'ipd', 'elo_diff', 'elo_prob', 'elo_vs_odds', 'rwdiff', 'sdiff', 'momentum']
for f in ['slpm_diff', 'str_acc_diff', 'td_acc_diff', 'dynamika_diff']:
    if f in df.columns:
        FEATURES.append(f)

print(f"Features: {len(FEATURES)}")

# Walk-forward
print("\n" + "="*60)
print("WALK-FORWARD")
print("="*60)

years = [2020, 2021, 2022, 2023, 2024, 2025]
results = []
all_pred, all_true = [], []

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
    
    # XGB with best params
    xgb_m = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.03,
                               subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
    xgb_m.fit(X_tr, y_tr)
    xgb_p = xgb_m.predict_proba(X_te)[:, 1]
    
    # Logistic Regression for stability
    lr_m = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    lr_m.fit(X_tr, y_tr)
    lr_p = lr_m.predict_proba(X_te)[:, 1]
    
    # Ensemble
    ens_p = 0.6 * xgb_p + 0.4 * lr_p
    ens_pred = (ens_p > 0.5).astype(int)
    
    acc = accuracy_score(y_te, ens_pred)
    fav = (test['f_1_odds'].values < test['f_2_odds'].values).astype(int)
    fav_acc = accuracy_score(y_te, fav)
    
    all_pred.extend(ens_pred.tolist())
    all_true.extend(y_te.tolist())
    
    xgb_acc = accuracy_score(y_te, (xgb_p > 0.5).astype(int))
    lr_acc = accuracy_score(y_te, (lr_p > 0.5).astype(int))
    
    print(f"{year}: Ens={acc*100:.1f}% XGB={xgb_acc*100:.1f}% LR={lr_acc*100:.1f}% Fav={fav_acc*100:.1f}% Edge={((acc-fav_acc)*100):+.1f}% (N={len(test)})")
    results.append({'year': year, 'acc': acc, 'fav': fav_acc, 'n': len(test)})

# Summary
total_n = sum(r['n'] for r in results)
weighted_acc = sum(r['acc'] * r['n'] for r in results) / total_n
weighted_fav = sum(r['fav'] * r['n'] for r in results) / total_n
overall = accuracy_score(all_true, all_pred)

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"Weighted Accuracy: {weighted_acc*100:.1f}%")
print(f"Overall Accuracy: {overall*100:.1f}%")
print(f"Favorite Baseline: {weighted_fav*100:.1f}%")
print(f"Edge: {((weighted_acc - weighted_fav)*100):+.1f}%")
print(f"\nTarget: 70%")
print(f"Gap: {(weighted_acc - 0.70)*100:+.1f}%")

if weighted_acc >= 0.70:
    print("\n🎯 TARGET ACHIEVED!")
elif weighted_acc >= 0.68:
    print("\n📈 Almost there!")
elif weighted_acc > weighted_fav:
    print(f"\n✓ Beating favorites by {((weighted_acc - weighted_fav)*100):.1f}%")


"""
PLATINUM CV: Proper cross-validation (no test leakage)
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("PLATINUM CV: PROPER VALIDATION")
print("="*60)

df = pd.read_csv('../../UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna() & 
        (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)].copy()

if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

print(f"Fights: {len(df)}")

# Features
elo, history = {}, {}
K = 40
elo_diff_list, rwdiff_list, sdiff_list, momentum_list = [], [], [], []

for idx, row in df.iterrows():
    f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
    f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
    
    e1, e2 = elo.get(f1, 1500), elo.get(f2, 1500)
    elo_diff_list.append(e1 - e2)
    
    h1, h2 = history.get(f1, []), history.get(f2, [])
    w1, w2 = sum(h1[-5:]) if h1 else 0, sum(h2[-5:]) if h2 else 0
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

# Walk-forward with CV on training data
print("\n" + "="*60)
print("WALK-FORWARD WITH PROPER CV")
print("="*60)

years = [2020, 2021, 2022, 2023, 2024, 2025]
results = []

for year in years:
    train_df = df[df['event_date'].dt.year < year]
    test_df = df[df['event_date'].dt.year == year]
    
    if len(train_df) < 500 or len(test_df) < 10:
        continue
    
    X_train = train_df[FEATURES].fillna(0).values
    y_train = train_df['winner_encoded'].values
    X_test = test_df[FEATURES].fillna(0).values
    y_test = test_df['winner_encoded'].values
    
    # Time-series CV on training data to find best params
    tscv = TimeSeriesSplit(n_splits=3)
    
    best_cv_score = 0
    best_params = (200, 4, 0.05)
    
    for n_est in [100, 200]:
        for depth in [3, 4]:
            for lr in [0.03, 0.05]:
                cv_scores = []
                for tr_idx, val_idx in tscv.split(X_train):
                    X_tr, X_val = X_train[tr_idx], X_train[val_idx]
                    y_tr, y_val = y_train[tr_idx], y_train[val_idx]
                    
                    scaler = StandardScaler()
                    X_tr = scaler.fit_transform(X_tr)
                    X_val = scaler.transform(X_val)
                    
                    m = xgb.XGBClassifier(n_estimators=n_est, max_depth=depth,
                                          learning_rate=lr, random_state=42, verbosity=0)
                    m.fit(X_tr, y_tr)
                    cv_scores.append(accuracy_score(y_val, m.predict(X_val)))
                
                avg = np.mean(cv_scores)
                if avg > best_cv_score:
                    best_cv_score = avg
                    best_params = (n_est, depth, lr)
    
    # Train final model with best params
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    model = xgb.XGBClassifier(n_estimators=best_params[0], max_depth=best_params[1],
                               learning_rate=best_params[2], subsample=0.8,
                               random_state=42, verbosity=0)
    model.fit(X_train_s, y_train)
    
    acc = accuracy_score(y_test, model.predict(X_test_s))
    fav = (test_df['f_1_odds'].values < test_df['f_2_odds'].values).astype(int)
    fav_acc = accuracy_score(y_test, fav)
    
    print(f"{year}: Acc={acc*100:.1f}% Fav={fav_acc*100:.1f}% CV={best_cv_score*100:.1f}% params={best_params} (N={len(test_df)})")
    results.append({'year': year, 'acc': acc, 'fav': fav_acc, 'n': len(test_df)})

# Summary
total_n = sum(r['n'] for r in results)
weighted_acc = sum(r['acc'] * r['n'] for r in results) / total_n
weighted_fav = sum(r['fav'] * r['n'] for r in results) / total_n

print(f"\nWeighted: {weighted_acc*100:.1f}% (Fav: {weighted_fav*100:.1f}%)")
print(f"Edge: {((weighted_acc - weighted_fav)*100):+.1f}%")
print(f"Target 70%, Gap: {(weighted_acc - 0.70)*100:+.1f}%")


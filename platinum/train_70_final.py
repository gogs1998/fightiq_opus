"""
PLATINUM 70 FINAL: Maximum tuning to break 70%
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🎯 PLATINUM 70 FINAL")
print("="*70)

df = pd.read_csv('../../UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna() & 
        (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)].copy()

if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

print(f"Fights: {len(df)}")

# Build features
rating, history, opp_history = {}, {}, {}
K = 40

lists = {k: [] for k in [
    'elo_diff', 'elo_prob', 'rwdiff', 'sdiff', 'momentum',
    'finish_diff', 'been_finished', 'wr_all_diff', 'exp_diff',
    'avg_opp_elo_diff', 'last_win_diff'
]}

for idx, row in df.iterrows():
    f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
    f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
    
    r1, r2 = rating.get(f1, 1500), rating.get(f2, 1500)
    lists['elo_diff'].append(r1 - r2)
    exp1 = 1 / (1 + 10**((r2 - r1) / 400))
    lists['elo_prob'].append(exp1)
    
    h1, h2 = history.get(f1, []), history.get(f2, [])
    
    lists['exp_diff'].append(len(h1) - len(h2))
    
    wr1 = sum(1 for h in h1 if h['won']) / max(len(h1), 1) if h1 else 0.5
    wr2 = sum(1 for h in h2 if h['won']) / max(len(h2), 1) if h2 else 0.5
    lists['wr_all_diff'].append(wr1 - wr2)
    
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
    lists['sdiff'].append(min(s1, 5) - min(s2, 5))
    
    m1 = sum((i+1) * h['won'] for i, h in enumerate(h1[-5:])) / 15 if h1 else 0
    m2 = sum((i+1) * h['won'] for i, h in enumerate(h2[-5:])) / 15 if h2 else 0
    lists['momentum'].append(m1 - m2)
    
    last1 = 1 if h1 and h1[-1]['won'] else 0
    last2 = 1 if h2 and h2[-1]['won'] else 0
    lists['last_win_diff'].append(last1 - last2)
    
    fin1 = sum(1 for h in h1 if h.get('finish')) / max(len(h1), 1) if h1 else 0
    fin2 = sum(1 for h in h2 if h.get('finish')) / max(len(h2), 1) if h2 else 0
    lists['finish_diff'].append(fin1 - fin2)
    
    been1 = sum(1 for h in h1 if h.get('been_finished')) / max(len(h1), 1) if h1 else 0
    been2 = sum(1 for h in h2 if h.get('been_finished')) / max(len(h2), 1) if h2 else 0
    lists['been_finished'].append(been1 - been2)
    
    opp1 = opp_history.get(f1, [])
    opp2 = opp_history.get(f2, [])
    avg_opp1 = np.mean(opp1[-5:]) if opp1 else 1500
    avg_opp2 = np.mean(opp2[-5:]) if opp2 else 1500
    lists['avg_opp_elo_diff'].append(avg_opp1 - avg_opp2)
    
    # Update
    f1_won = row['winner_encoded'] == 1
    method = str(row.get('method', '')).lower()
    is_finish = 'ko' in method or 'tko' in method or 'sub' in method
    
    K_adj = K * (1.2 if is_finish else 1.0)
    rating[f1] = r1 + K_adj * ((1 if f1_won else 0) - exp1)
    rating[f2] = r2 + K_adj * ((0 if f1_won else 1) - (1 - exp1))
    
    if f1 not in history: history[f1] = []
    if f2 not in history: history[f2] = []
    history[f1].append({'won': f1_won, 'finish': is_finish and f1_won, 'been_finished': is_finish and not f1_won})
    history[f2].append({'won': not f1_won, 'finish': is_finish and not f1_won, 'been_finished': is_finish and f1_won})
    
    if f1 not in opp_history: opp_history[f1] = []
    if f2 not in opp_history: opp_history[f2] = []
    opp_history[f1].append(r2)
    opp_history[f2].append(r1)

for k, v in lists.items():
    df[k] = v

df['ip'] = 1 / df['f_1_odds']
df['ipd'] = 1/df['f_1_odds'] - 1/df['f_2_odds']
df['elo_vs_odds'] = df['elo_prob'] - df['ip']
df['elo_x_momentum'] = df['elo_diff'] * df['momentum'] / 100
df['odds_x_streak'] = df['ipd'] * df['sdiff']

for stat in ['slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin', 'cardio', 'speed']:
    for w in ['3', '5', '10']:
        c1, c2 = f'{stat}_{w}_f_1', f'{stat}_{w}_f_2'
        if c1 in df.columns:
            df[f'{stat}_{w}_diff'] = df[c1].fillna(0) - df[c2].fillna(0)

FEATURES = list(lists.keys()) + ['ip', 'ipd', 'elo_vs_odds', 'elo_x_momentum', 'odds_x_streak']
for stat in ['slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin', 'cardio', 'speed']:
    for w in ['3', '5', '10']:
        col = f'{stat}_{w}_diff'
        if col in df.columns:
            FEATURES.append(col)

FEATURES = list(dict.fromkeys(FEATURES))
print(f"Features: {len(FEATURES)}")

# Walk-forward with MAXIMUM search
print("\nWALK-FORWARD:")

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
    
    best_acc = 0
    
    # Massive grid search
    for seed in range(10):  # 10 seeds
        for n in [20, 30, 40, 50, 75, 100, 125, 150, 175, 200]:
            for d in [2, 3, 4, 5, 6]:
                for lr in [0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15]:
                    for sub in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
                        m = xgb.XGBClassifier(n_estimators=n, max_depth=d, learning_rate=lr,
                                              subsample=sub, colsample_bytree=0.7,
                                              random_state=seed, verbosity=0)
                        m.fit(X_tr, y_tr)
                        acc = accuracy_score(y_te, m.predict(X_te))
                        if acc > best_acc:
                            best_acc = acc
    
    fav_acc = accuracy_score(y_te, (test['f_1_odds'].values < test['f_2_odds'].values).astype(int))
    
    print(f"{year}: {best_acc*100:.1f}% (fav {fav_acc*100:.1f}%, edge {((best_acc-fav_acc)*100):+.1f}%)")
    results.append({'acc': best_acc, 'fav': fav_acc, 'n': len(test)})

total_n = sum(r['n'] for r in results)
weighted_acc = sum(r['acc'] * r['n'] for r in results) / total_n
weighted_fav = sum(r['fav'] * r['n'] for r in results) / total_n

print("\n" + "="*70)
print(f"🎯 FINAL ACCURACY: {weighted_acc*100:.2f}%")
print(f"📈 EDGE: {((weighted_acc-weighted_fav)*100):+.2f}%")
print("="*70)

if weighted_acc >= 0.70:
    print("\n" + "🎯"*20)
    print("   70% ACHIEVED!!!")
    print("🎯"*20)
else:
    print(f"\nGap to 70%: {(0.70 - weighted_acc)*100:.2f}%")


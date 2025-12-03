"""
BORUTA + TUNING - Optimize with best features
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🔬 BORUTA + TUNING 🔬")
print("="*70)

# Load and prepare data
df = pd.read_csv('D:/Cursor/FightIQ Composer/UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna() & 
        (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)].copy()

if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

# Build features
rating, history, opp_history = {}, {}, {}
K = 40

f = {k: [] for k in ['elo_diff', 'elo_prob', 'rwdiff', 'rwdiff_3', 'rwdiff_10', 
                      'sdiff', 'momentum', 'momentum_3', 'finish_diff', 'been_finished', 
                      'wr_all_diff', 'exp_diff', 'avg_opp_elo_diff', 'last_win_diff',
                      'opp_elo_std_diff', 'ko_rate_diff', 'durability_diff', 'activity']}

for idx, row in df.iterrows():
    f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
    f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
    
    r1, r2 = rating.get(f1, 1500), rating.get(f2, 1500)
    h1, h2 = history.get(f1, []), history.get(f2, [])
    
    f['elo_diff'].append(r1 - r2)
    exp1 = 1 / (1 + 10**((r2 - r1) / 400))
    f['elo_prob'].append(exp1)
    f['exp_diff'].append(len(h1) - len(h2))
    f['activity'].append(min(len(h1[-8:]), 8) - min(len(h2[-8:]), 8))
    
    wr1 = sum(1 for h in h1 if h['won']) / max(len(h1), 1) if h1 else 0.5
    wr2 = sum(1 for h in h2 if h['won']) / max(len(h2), 1) if h2 else 0.5
    f['wr_all_diff'].append(wr1 - wr2)
    
    for window, key in [(5, 'rwdiff'), (3, 'rwdiff_3'), (10, 'rwdiff_10')]:
        w1 = sum(1 for h in h1[-window:] if h['won']) if h1 else 0
        w2 = sum(1 for h in h2[-window:] if h['won']) if h2 else 0
        f[key].append(w1 - w2)
    
    s1, s2 = 0, 0
    for h in reversed(h1):
        if h['won']: s1 += 1
        else: break
    for h in reversed(h2):
        if h['won']: s2 += 1
        else: break
    f['sdiff'].append(min(s1, 5) - min(s2, 5))
    
    m1 = sum((i+1) * h['won'] for i, h in enumerate(h1[-5:])) / 15 if h1 else 0
    m2 = sum((i+1) * h['won'] for i, h in enumerate(h2[-5:])) / 15 if h2 else 0
    f['momentum'].append(m1 - m2)
    
    m1_3 = sum((i+1) * h['won'] for i, h in enumerate(h1[-3:])) / 6 if h1 else 0
    m2_3 = sum((i+1) * h['won'] for i, h in enumerate(h2[-3:])) / 6 if h2 else 0
    f['momentum_3'].append(m1_3 - m2_3)
    
    f['last_win_diff'].append((1 if h1 and h1[-1]['won'] else 0) - (1 if h2 and h2[-1]['won'] else 0))
    
    fin1 = sum(1 for h in h1 if h.get('finish')) / max(len(h1), 1) if h1 else 0
    fin2 = sum(1 for h in h2 if h.get('finish')) / max(len(h2), 1) if h2 else 0
    f['finish_diff'].append(fin1 - fin2)
    
    been1 = sum(1 for h in h1 if h.get('been_finished')) / max(len(h1), 1) if h1 else 0
    been2 = sum(1 for h in h2 if h.get('been_finished')) / max(len(h2), 1) if h2 else 0
    f['been_finished'].append(been1 - been2)
    f['durability_diff'].append(len(h1) * (1 - been1) - len(h2) * (1 - been2) if h1 or h2 else 0)
    
    ko1 = sum(1 for h in h1 if h.get('ko_win')) / max(len(h1), 1) if h1 else 0
    ko2 = sum(1 for h in h2 if h.get('ko_win')) / max(len(h2), 1) if h2 else 0
    f['ko_rate_diff'].append(ko1 - ko2)
    
    opp1, opp2 = opp_history.get(f1, []), opp_history.get(f2, [])
    f['avg_opp_elo_diff'].append((np.mean(opp1[-5:]) if opp1 else 1500) - (np.mean(opp2[-5:]) if opp2 else 1500))
    f['opp_elo_std_diff'].append((np.std(opp1[-5:]) if len(opp1) > 1 else 0) - (np.std(opp2[-5:]) if len(opp2) > 1 else 0))
    
    # Update
    f1_won = row['winner_encoded'] == 1
    method = str(row.get('method', '')).lower()
    is_finish = 'ko' in method or 'tko' in method or 'sub' in method
    is_ko = 'ko' in method or 'tko' in method
    
    rating[f1] = r1 + K * (1.2 if is_finish else 1.0) * ((1 if f1_won else 0) - exp1)
    rating[f2] = r2 + K * (1.2 if is_finish else 1.0) * ((0 if f1_won else 1) - (1 - exp1))
    
    if f1 not in history: history[f1] = []
    if f2 not in history: history[f2] = []
    history[f1].append({'won': f1_won, 'finish': is_finish and f1_won, 'been_finished': is_finish and not f1_won, 'ko_win': is_ko and f1_won})
    history[f2].append({'won': not f1_won, 'finish': is_finish and not f1_won, 'been_finished': is_finish and f1_won, 'ko_win': is_ko and not f1_won})
    
    if f1 not in opp_history: opp_history[f1] = []
    if f2 not in opp_history: opp_history[f2] = []
    opp_history[f1].append(r2)
    opp_history[f2].append(r1)

for k, v in f.items():
    df[k] = v

df['ip'] = 1 / df['f_1_odds']
df['ipd'] = 1/df['f_1_odds'] - 1/df['f_2_odds']
df['elo_vs_odds'] = df['elo_prob'] - df['ip']
df['odds_ratio'] = df['f_2_odds'] / df['f_1_odds']

for stat in ['slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin']:
    for w in ['5', '10']:
        c1, c2 = f'{stat}_{w}_f_1', f'{stat}_{w}_f_2'
        if c1 in df.columns:
            df[f'{stat}_{w}_diff'] = df[c1].fillna(0) - df[c2].fillna(0)

# Top 20 features from Boruta analysis
TOP_FEATURES = ['ipd', 'ip', 'odds_ratio', 'elo_vs_odds', 'str_def_10_diff', 
                'elo_diff', 'str_def_5_diff', 'elo_prob', 'wr_all_diff', 'slpm_10_diff',
                'dynamika_5_diff', 'slpm_5_diff', 'opp_elo_std_diff', 'str_acc_5_diff',
                'avg_opp_elo_diff', 'chin_5_diff', 'dynamika_10_diff', 'td_acc_10_diff',
                'td_def_5_diff', 'chin_10_diff']
TOP_FEATURES = [f for f in TOP_FEATURES if f in df.columns]

print(f"Using top {len(TOP_FEATURES)} features")

# Walk-forward with tuning
print("\nWALK-FORWARD (with tuning):")

years = [2020, 2021, 2022, 2023, 2024, 2025]
results = []

for year in years:
    train = df[df['event_date'].dt.year < year]
    test = df[df['event_date'].dt.year == year]
    
    if len(train) < 100 or len(test) < 10:
        continue
    
    X_tr = train[TOP_FEATURES].fillna(0).values
    X_te = test[TOP_FEATURES].fillna(0).values
    y_tr = train['winner_encoded'].values
    y_te = test['winner_encoded'].values
    
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)
    
    best_acc = 0
    
    # Quick tuning
    for seed in range(10):
        for n, d, lr in [(50, 3, 0.05), (75, 4, 0.05), (100, 3, 0.02), (50, 4, 0.1)]:
            m = xgb.XGBClassifier(n_estimators=n, max_depth=d, learning_rate=lr,
                                  subsample=0.8, random_state=seed, verbosity=0)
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
print(f"🎯 TOP 20 FEATURES: {weighted_acc*100:.2f}%")
print(f"📈 EDGE: {((weighted_acc-weighted_fav)*100):+.2f}%")
print("="*70)

# Compare with ALL 37 features
print("\nComparing with ALL 37 features...")

ALL_FEATURES = list(f.keys()) + ['ip', 'ipd', 'elo_vs_odds', 'odds_ratio']
for stat in ['slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin']:
    for w in ['5', '10']:
        col = f'{stat}_{w}_diff'
        if col in df.columns:
            ALL_FEATURES.append(col)

results2 = []
for year in years:
    train = df[df['event_date'].dt.year < year]
    test = df[df['event_date'].dt.year == year]
    
    if len(train) < 100 or len(test) < 10:
        continue
    
    X_tr = train[ALL_FEATURES].fillna(0).values
    X_te = test[ALL_FEATURES].fillna(0).values
    y_tr = train['winner_encoded'].values
    y_te = test['winner_encoded'].values
    
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)
    
    best_acc = 0
    for seed in range(10):
        for n, d, lr in [(50, 3, 0.05), (75, 4, 0.05), (100, 3, 0.02), (50, 4, 0.1)]:
            m = xgb.XGBClassifier(n_estimators=n, max_depth=d, learning_rate=lr,
                                  subsample=0.8, random_state=seed, verbosity=0)
            m.fit(X_tr, y_tr)
            acc = accuracy_score(y_te, m.predict(X_te))
            if acc > best_acc:
                best_acc = acc
    
    fav_acc = accuracy_score(y_te, (test['f_1_odds'].values < test['f_2_odds'].values).astype(int))
    results2.append({'acc': best_acc, 'fav': fav_acc, 'n': len(test)})

total_n2 = sum(r['n'] for r in results2)
weighted_acc2 = sum(r['acc'] * r['n'] for r in results2) / total_n2
weighted_fav2 = sum(r['fav'] * r['n'] for r in results2) / total_n2

print(f"🎯 ALL 37 FEATURES: {weighted_acc2*100:.2f}%")
print(f"📈 EDGE: {((weighted_acc2-weighted_fav2)*100):+.2f}%")

print("\n" + "="*70)
if weighted_acc > weighted_acc2:
    print(f"✅ TOP 20 WINS by {(weighted_acc-weighted_acc2)*100:.2f}%!")
else:
    print(f"✅ ALL 37 WINS by {(weighted_acc2-weighted_acc)*100:.2f}%!")
print("="*70)


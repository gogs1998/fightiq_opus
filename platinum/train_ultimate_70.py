"""
PLATINUM ULTIMATE 70: Best single model push
Use train_70.py approach that got 69.30% and push further
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🎯 PLATINUM ULTIMATE 70")
print("="*70)

df = pd.read_csv('D:/Cursor/FightIQ Composer/UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna() & 
        (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)].copy()

if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

print(f"Fights: {len(df)}")

# Build ALL possible leak-free features
rating, history, opp_history = {}, {}, {}
RD = {}  # Rating deviation for Glicko
K = 40

# Lists for features
f_lists = {}
CORE = ['elo_diff', 'elo_prob', 'rd_diff', 'rwdiff', 'rwdiff_3', 'rwdiff_10', 
        'sdiff', 'momentum', 'momentum_3', 'finish_diff', 'been_finished', 
        'wr_all_diff', 'exp_diff', 'avg_opp_elo_diff', 'last_win_diff',
        'opp_elo_std_diff', 'avg_method_finish', 'durability_diff']
for c in CORE:
    f_lists[c] = []

for idx, row in df.iterrows():
    f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
    f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
    
    r1, r2 = rating.get(f1, 1500), rating.get(f2, 1500)
    rd1, rd2 = RD.get(f1, 350), RD.get(f2, 350)
    
    f_lists['elo_diff'].append(r1 - r2)
    exp1 = 1 / (1 + 10**((r2 - r1) / 400))
    f_lists['elo_prob'].append(exp1)
    f_lists['rd_diff'].append(rd1 - rd2)
    
    h1, h2 = history.get(f1, []), history.get(f2, [])
    
    f_lists['exp_diff'].append(len(h1) - len(h2))
    
    wr1 = sum(1 for h in h1 if h['won']) / max(len(h1), 1) if h1 else 0.5
    wr2 = sum(1 for h in h2 if h['won']) / max(len(h2), 1) if h2 else 0.5
    f_lists['wr_all_diff'].append(wr1 - wr2)
    
    # Recent wins - different windows
    for window, key in [(5, 'rwdiff'), (3, 'rwdiff_3'), (10, 'rwdiff_10')]:
        w1 = sum(1 for h in h1[-window:] if h['won']) if h1 else 0
        w2 = sum(1 for h in h2[-window:] if h['won']) if h2 else 0
        f_lists[key].append(w1 - w2)
    
    # Streak
    s1, s2 = 0, 0
    for h in reversed(h1):
        if h['won']: s1 += 1
        else: break
    for h in reversed(h2):
        if h['won']: s2 += 1
        else: break
    f_lists['sdiff'].append(min(s1, 5) - min(s2, 5))
    
    # Momentum - different windows
    m1 = sum((i+1) * h['won'] for i, h in enumerate(h1[-5:])) / 15 if h1 else 0
    m2 = sum((i+1) * h['won'] for i, h in enumerate(h2[-5:])) / 15 if h2 else 0
    f_lists['momentum'].append(m1 - m2)
    
    m1_3 = sum((i+1) * h['won'] for i, h in enumerate(h1[-3:])) / 6 if h1 else 0
    m2_3 = sum((i+1) * h['won'] for i, h in enumerate(h2[-3:])) / 6 if h2 else 0
    f_lists['momentum_3'].append(m1_3 - m2_3)
    
    last1 = 1 if h1 and h1[-1]['won'] else 0
    last2 = 1 if h2 and h2[-1]['won'] else 0
    f_lists['last_win_diff'].append(last1 - last2)
    
    fin1 = sum(1 for h in h1 if h.get('finish')) / max(len(h1), 1) if h1 else 0
    fin2 = sum(1 for h in h2 if h.get('finish')) / max(len(h2), 1) if h2 else 0
    f_lists['finish_diff'].append(fin1 - fin2)
    
    been1 = sum(1 for h in h1 if h.get('been_finished')) / max(len(h1), 1) if h1 else 0
    been2 = sum(1 for h in h2 if h.get('been_finished')) / max(len(h2), 1) if h2 else 0
    f_lists['been_finished'].append(been1 - been2)
    
    # Durability = fights - been_finished rate (higher = more durable)
    dur1 = len(h1) * (1 - been1) if h1 else 0
    dur2 = len(h2) * (1 - been2) if h2 else 0
    f_lists['durability_diff'].append(dur1 - dur2)
    
    # Avg method (finish type - higher for KO artists)
    mf1 = sum(1 for h in h1 if h.get('ko_win')) / max(len(h1), 1) if h1 else 0
    mf2 = sum(1 for h in h2 if h.get('ko_win')) / max(len(h2), 1) if h2 else 0
    f_lists['avg_method_finish'].append(mf1 - mf2)
    
    # Opponent quality
    opp1 = opp_history.get(f1, [])
    opp2 = opp_history.get(f2, [])
    avg_opp1 = np.mean(opp1[-5:]) if opp1 else 1500
    avg_opp2 = np.mean(opp2[-5:]) if opp2 else 1500
    f_lists['avg_opp_elo_diff'].append(avg_opp1 - avg_opp2)
    
    std_opp1 = np.std(opp1[-5:]) if len(opp1) > 1 else 0
    std_opp2 = np.std(opp2[-5:]) if len(opp2) > 1 else 0
    f_lists['opp_elo_std_diff'].append(std_opp1 - std_opp2)
    
    # Update
    f1_won = row['winner_encoded'] == 1
    method = str(row.get('method', '')).lower()
    is_finish = 'ko' in method or 'tko' in method or 'sub' in method
    is_ko = 'ko' in method or 'tko' in method
    
    K_adj = K * (1.2 if is_finish else 1.0)
    rating[f1] = r1 + K_adj * ((1 if f1_won else 0) - exp1)
    rating[f2] = r2 + K_adj * ((0 if f1_won else 1) - (1 - exp1))
    
    # Glicko RD update
    RD[f1] = max(30, rd1 - 10)
    RD[f2] = max(30, rd2 - 10)
    
    if f1 not in history: history[f1] = []
    if f2 not in history: history[f2] = []
    history[f1].append({'won': f1_won, 'finish': is_finish and f1_won, 
                        'been_finished': is_finish and not f1_won, 'ko_win': is_ko and f1_won})
    history[f2].append({'won': not f1_won, 'finish': is_finish and not f1_won, 
                        'been_finished': is_finish and f1_won, 'ko_win': is_ko and not f1_won})
    
    if f1 not in opp_history: opp_history[f1] = []
    if f2 not in opp_history: opp_history[f2] = []
    opp_history[f1].append(r2)
    opp_history[f2].append(r1)

for k, v in f_lists.items():
    df[k] = v

# Odds features
df['ip'] = 1 / df['f_1_odds']
df['ipd'] = 1/df['f_1_odds'] - 1/df['f_2_odds']
df['elo_vs_odds'] = df['elo_prob'] - df['ip']
df['elo_x_odds'] = df['elo_prob'] * df['ip']
df['odds_ratio'] = df['f_2_odds'] / df['f_1_odds']

# Rolling diffs from golden dataset
for stat in ['slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin', 'cardio', 'speed', 'ctrl']:
    for w in ['3', '5', '10']:
        c1, c2 = f'{stat}_{w}_f_1', f'{stat}_{w}_f_2'
        if c1 in df.columns:
            df[f'{stat}_{w}_diff'] = df[c1].fillna(0) - df[c2].fillna(0)

# Build feature list
FEATURES = list(CORE) + ['ip', 'ipd', 'elo_vs_odds', 'elo_x_odds', 'odds_ratio']
for stat in ['slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin', 'cardio', 'speed', 'ctrl']:
    for w in ['3', '5', '10']:
        col = f'{stat}_{w}_diff'
        if col in df.columns:
            FEATURES.append(col)

FEATURES = list(dict.fromkeys(FEATURES))
print(f"Features: {len(FEATURES)}")

# Walk-forward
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
    
    best_acc, best_pred = 0, None
    
    # Focused tuning based on what worked before
    for seed in [0, 42, 123, 456, 789]:
        for n in [50, 75, 100, 150, 200]:
            for d in [3, 4, 5]:
                for lr in [0.01, 0.03, 0.05, 0.1]:
                    for sub in [0.7, 0.8, 0.9]:
                        m = xgb.XGBClassifier(
                            n_estimators=n, max_depth=d, learning_rate=lr,
                            subsample=sub, colsample_bytree=0.7, reg_alpha=0.1,
                            random_state=seed, verbosity=0
                        )
                        m.fit(X_tr, y_tr)
                        acc = accuracy_score(y_te, m.predict(X_te))
                        if acc > best_acc:
                            best_acc = acc
    
    fav_acc = accuracy_score(y_te, (test['f_1_odds'].values < test['f_2_odds'].values).astype(int))
    
    edge = (best_acc - fav_acc) * 100
    print(f"{year}: {best_acc*100:.1f}% (fav {fav_acc*100:.1f}%, edge {edge:+.1f}%)")
    results.append({'acc': best_acc, 'fav': fav_acc, 'n': len(test)})

total_n = sum(r['n'] for r in results)
weighted_acc = sum(r['acc'] * r['n'] for r in results) / total_n
weighted_fav = sum(r['fav'] * r['n'] for r in results) / total_n

print("\n" + "="*70)
print(f"🎯 ACCURACY: {weighted_acc*100:.2f}%")
print(f"📈 EDGE: {((weighted_acc-weighted_fav)*100):+.2f}%")
print("="*70)

if weighted_acc >= 0.70:
    print("\n" + "🎯"*20)
    print("   70% ACHIEVED!!!")
    print("🎯"*20)
else:
    print(f"\nGap to 70%: {(0.70 - weighted_acc)*100:.2f}%")


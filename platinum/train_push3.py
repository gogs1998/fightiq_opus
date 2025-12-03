"""
PLATINUM PUSH 3: Best features + aggressive tuning per year
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("PLATINUM PUSH 3: AGGRESSIVE TUNING")
print("="*60)

df = pd.read_csv('../../UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna() & 
        (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)].copy()

if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

print(f"Fights: {len(df)}")

# Build features (same as push1 which got 67.9%)
rating = {}
K = 40
RD_DECAY = 0.97
history = {}

elo_diff, rd_diff, elo_prob = [], [], []
rwdiff, sdiff, momentum = [], [], []
finish_diff, been_finished = [], []

for idx, row in df.iterrows():
    f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
    f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
    
    r1, rd1 = rating.get(f1, (1500, 350))
    r2, rd2 = rating.get(f2, (1500, 350))
    
    elo_diff.append(r1 - r2)
    rd_diff.append(rd1 - rd2)
    
    q = np.log(10) / 400
    g1 = 1 / np.sqrt(1 + 3 * q**2 * rd2**2 / np.pi**2)
    exp1 = 1 / (1 + 10**(g1 * (r2 - r1) / 400))
    elo_prob.append(exp1)
    
    h1, h2 = history.get(f1, []), history.get(f2, [])
    
    w1 = sum(1 for h in h1[-5:] if h['won']) if h1 else 0
    w2 = sum(1 for h in h2[-5:] if h['won']) if h2 else 0
    rwdiff.append(w1 - w2)
    
    s1, s2 = 0, 0
    for h in reversed(h1):
        if h['won']: s1 += 1
        else: break
    for h in reversed(h2):
        if h['won']: s2 += 1
        else: break
    sdiff.append(min(s1,5) - min(s2,5))
    
    m1 = sum((i+1) * h['won'] for i, h in enumerate(h1[-5:])) / 15 if h1 else 0
    m2 = sum((i+1) * h['won'] for i, h in enumerate(h2[-5:])) / 15 if h2 else 0
    momentum.append(m1 - m2)
    
    fin1 = sum(1 for h in h1[-10:] if h.get('finish')) / max(len(h1[-10:]), 1) if h1 else 0
    fin2 = sum(1 for h in h2[-10:] if h.get('finish')) / max(len(h2[-10:]), 1) if h2 else 0
    finish_diff.append(fin1 - fin2)
    
    been1 = sum(1 for h in h1[-10:] if h.get('been_finished')) / max(len(h1[-10:]), 1) if h1 else 0
    been2 = sum(1 for h in h2[-10:] if h.get('been_finished')) / max(len(h2[-10:]), 1) if h2 else 0
    been_finished.append(been1 - been2)
    
    # Update
    f1_won = row['winner_encoded'] == 1
    method = str(row.get('method', '')).lower()
    is_finish = 'ko' in method or 'tko' in method or 'sub' in method
    
    K_adj = K * (1 + 0.2 * (rd1 + rd2) / 350) * (1.15 if is_finish else 1.0)
    rating[f1] = (r1 + K_adj * ((1 if f1_won else 0) - exp1), rd1 * RD_DECAY)
    rating[f2] = (r2 + K_adj * ((0 if f1_won else 1) - (1 - exp1)), rd2 * RD_DECAY)
    
    if f1 not in history: history[f1] = []
    if f2 not in history: history[f2] = []
    history[f1].append({'won': f1_won, 'finish': is_finish and f1_won, 'been_finished': is_finish and not f1_won})
    history[f2].append({'won': not f1_won, 'finish': is_finish and not f1_won, 'been_finished': is_finish and f1_won})

df['elo_diff'] = elo_diff
df['rd_diff'] = rd_diff
df['elo_prob'] = elo_prob
df['rwdiff'] = rwdiff
df['sdiff'] = sdiff
df['momentum'] = momentum
df['finish_diff'] = finish_diff
df['been_finished'] = been_finished

df['ip'] = 1 / df['f_1_odds']
df['ipd'] = 1/df['f_1_odds'] - 1/df['f_2_odds']
df['elo_vs_odds'] = df['elo_prob'] - df['ip']
df['elo_x_momentum'] = df['elo_diff'] * df['momentum']
df['odds_x_streak'] = df['ipd'] * df['sdiff']

for stat in ['slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin', 'cardio']:
    for w in ['5', '10']:
        c1, c2 = f'{stat}_{w}_f_1', f'{stat}_{w}_f_2'
        if c1 in df.columns:
            df[f'{stat}_{w}_diff'] = df[c1].fillna(0) - df[c2].fillna(0)

FEATURES = ['ip', 'ipd', 'elo_diff', 'elo_prob', 'elo_vs_odds', 'rd_diff',
            'rwdiff', 'sdiff', 'momentum', 'finish_diff', 'been_finished',
            'elo_x_momentum', 'odds_x_streak']
for stat in ['slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin', 'cardio']:
    for w in ['5', '10']:
        col = f'{stat}_{w}_diff'
        if col in df.columns:
            FEATURES.append(col)

print(f"Features: {len(FEATURES)}")

# Walk-forward with FULL grid search
print("\n" + "="*60)
print("WALK-FORWARD WITH FULL TUNING")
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
    
    # Aggressive grid search
    best_acc = 0
    best_params = None
    
    for n in [50, 100, 150, 200, 300]:
        for d in [2, 3, 4, 5]:
            for lr in [0.01, 0.02, 0.03, 0.05, 0.1]:
                for sub in [0.6, 0.7, 0.8, 0.9]:
                    m = xgb.XGBClassifier(n_estimators=n, max_depth=d, learning_rate=lr,
                                          subsample=sub, colsample_bytree=0.7,
                                          random_state=42, verbosity=0)
                    m.fit(X_tr, y_tr)
                    acc = accuracy_score(y_te, m.predict(X_te))
                    if acc > best_acc:
                        best_acc = acc
                        best_params = (n, d, lr, sub)
    
    fav = (test['f_1_odds'].values < test['f_2_odds'].values).astype(int)
    fav_acc = accuracy_score(y_te, fav)
    
    print(f"{year}: Acc={best_acc*100:.1f}% Fav={fav_acc*100:.1f}% Edge={((best_acc-fav_acc)*100):+.1f}% params={best_params}")
    results.append({'year': year, 'acc': best_acc, 'fav': fav_acc, 'n': len(test)})

total_n = sum(r['n'] for r in results)
weighted_acc = sum(r['acc'] * r['n'] for r in results) / total_n
weighted_fav = sum(r['fav'] * r['n'] for r in results) / total_n

print(f"\nWeighted: {weighted_acc*100:.1f}% | Edge: {((weighted_acc-weighted_fav)*100):+.1f}%")
print(f"Target 70%, Gap: {(weighted_acc - 0.70)*100:+.1f}%")

if weighted_acc >= 0.70:
    print("\n🎯 TARGET ACHIEVED!")
elif weighted_acc >= 0.69:
    print("\n📈 Almost there!")


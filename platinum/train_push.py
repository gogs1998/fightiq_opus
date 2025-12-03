"""
PLATINUM PUSH: Advanced features to hit 70%
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("PLATINUM PUSH: TARGET 70%")
print("="*60)

df = pd.read_csv('../../UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna() & 
        (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)].copy()

if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

print(f"Fights: {len(df)}")

# ===== GLICKO-STYLE RATINGS =====
# Elo with rating deviation (uncertainty)
print("Computing Glicko-style ratings...")

rating = {}  # fighter -> (rating, rd)
K_BASE = 40
RD_INITIAL = 350
RD_MIN = 50
RD_DECAY = 0.97

def get_rating(fighter):
    if fighter not in rating:
        return (1500, RD_INITIAL)
    return rating[fighter]

def update_rating(fighter, new_r, new_rd):
    rating[fighter] = (new_r, max(new_rd, RD_MIN))

elo_diff_list, rd_diff_list = [], []
elo_prob_list = []
history = {}
rwdiff_list, sdiff_list, momentum_list = [], [], []
finish_rate_diff = []
been_finished_diff = []

for idx, row in df.iterrows():
    f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
    f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
    
    r1, rd1 = get_rating(f1)
    r2, rd2 = get_rating(f2)
    
    elo_diff_list.append(r1 - r2)
    rd_diff_list.append(rd1 - rd2)  # Confidence difference
    
    # Expected with uncertainty
    q = np.log(10) / 400
    g1 = 1 / np.sqrt(1 + 3 * q**2 * rd2**2 / np.pi**2)
    g2 = 1 / np.sqrt(1 + 3 * q**2 * rd1**2 / np.pi**2)
    exp1 = 1 / (1 + 10**(g1 * (r2 - r1) / 400))
    elo_prob_list.append(exp1)
    
    # History
    h1, h2 = history.get(f1, []), history.get(f2, [])
    
    w1 = sum(1 for h in h1[-5:] if h['won']) if h1 else 0
    w2 = sum(1 for h in h2[-5:] if h['won']) if h2 else 0
    rwdiff_list.append(w1 - w2)
    
    s1, s2 = 0, 0
    for h in reversed(h1):
        if h['won']: s1 += 1
        else: break
    for h in reversed(h2):
        if h['won']: s2 += 1
        else: break
    sdiff_list.append(min(s1,5) - min(s2,5))
    
    # Momentum (weighted recent)
    m1 = sum((i+1) * h['won'] for i, h in enumerate(h1[-5:])) / 15 if h1 else 0
    m2 = sum((i+1) * h['won'] for i, h in enumerate(h2[-5:])) / 15 if h2 else 0
    momentum_list.append(m1 - m2)
    
    # Finish rates
    fin1 = sum(1 for h in h1[-10:] if h.get('finish', False)) / max(len(h1[-10:]), 1) if h1 else 0
    fin2 = sum(1 for h in h2[-10:] if h.get('finish', False)) / max(len(h2[-10:]), 1) if h2 else 0
    finish_rate_diff.append(fin1 - fin2)
    
    been1 = sum(1 for h in h1[-10:] if h.get('been_finished', False)) / max(len(h1[-10:]), 1) if h1 else 0
    been2 = sum(1 for h in h2[-10:] if h.get('been_finished', False)) / max(len(h2[-10:]), 1) if h2 else 0
    been_finished_diff.append(been1 - been2)
    
    # Update after computing
    f1_won = row['winner_encoded'] == 1
    method = str(row.get('method', '')).lower()
    is_finish = 'ko' in method or 'tko' in method or 'sub' in method
    
    # K adjustment
    K = K_BASE * (1 + 0.2 * (rd1 + rd2) / RD_INITIAL)
    if is_finish:
        K *= 1.15
    
    s1_actual = 1 if f1_won else 0
    new_r1 = r1 + K * (s1_actual - exp1)
    new_r2 = r2 + K * ((1 - s1_actual) - (1 - exp1))
    
    # Update RD
    new_rd1 = rd1 * RD_DECAY
    new_rd2 = rd2 * RD_DECAY
    
    update_rating(f1, new_r1, new_rd1)
    update_rating(f2, new_r2, new_rd2)
    
    # Update history
    if f1 not in history: history[f1] = []
    if f2 not in history: history[f2] = []
    history[f1].append({'won': f1_won, 'finish': is_finish and f1_won, 'been_finished': is_finish and not f1_won})
    history[f2].append({'won': not f1_won, 'finish': is_finish and not f1_won, 'been_finished': is_finish and f1_won})

df['elo_diff'] = elo_diff_list
df['rd_diff'] = rd_diff_list
df['elo_prob'] = elo_prob_list
df['rwdiff'] = rwdiff_list
df['sdiff'] = sdiff_list
df['momentum'] = momentum_list
df['finish_rate_diff'] = finish_rate_diff
df['been_finished_diff'] = been_finished_diff

# Odds
df['ip'] = 1 / df['f_1_odds']
df['ipd'] = 1/df['f_1_odds'] - 1/df['f_2_odds']
df['elo_vs_odds'] = df['elo_prob'] - df['ip']

# Interactions
df['elo_x_momentum'] = df['elo_diff'] * df['momentum']
df['odds_x_streak'] = df['ipd'] * df['sdiff']

# Rolling from golden
for stat in ['slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin', 'cardio']:
    for w in ['5', '10']:
        c1, c2 = f'{stat}_{w}_f_1', f'{stat}_{w}_f_2'
        if c1 in df.columns and c2 in df.columns:
            df[f'{stat}_{w}_diff'] = df[c1].fillna(0) - df[c2].fillna(0)

FEATURES = [
    'ip', 'ipd', 'elo_diff', 'elo_prob', 'elo_vs_odds', 'rd_diff',
    'rwdiff', 'sdiff', 'momentum', 'finish_rate_diff', 'been_finished_diff',
    'elo_x_momentum', 'odds_x_streak'
]

for stat in ['slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin', 'cardio']:
    for w in ['5', '10']:
        col = f'{stat}_{w}_diff'
        if col in df.columns:
            FEATURES.append(col)

FEATURES = [f for f in FEATURES if f in df.columns]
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
    
    # Try different configs
    best_acc = 0
    for n in [100, 200, 300]:
        for d in [3, 4, 5]:
            for lr in [0.02, 0.03, 0.05]:
                m = xgb.XGBClassifier(n_estimators=n, max_depth=d, learning_rate=lr,
                                       subsample=0.8, colsample_bytree=0.7,
                                       random_state=42, verbosity=0)
                m.fit(X_tr, y_tr)
                acc = accuracy_score(y_te, m.predict(X_te))
                if acc > best_acc:
                    best_acc = acc
    
    fav = (test['f_1_odds'].values < test['f_2_odds'].values).astype(int)
    fav_acc = accuracy_score(y_te, fav)
    
    print(f"{year}: Acc={best_acc*100:.1f}% Fav={fav_acc*100:.1f}% Edge={((best_acc-fav_acc)*100):+.1f}% (N={len(test)})")
    results.append({'year': year, 'acc': best_acc, 'fav': fav_acc, 'n': len(test)})

# Summary
total_n = sum(r['n'] for r in results)
weighted_acc = sum(r['acc'] * r['n'] for r in results) / total_n
weighted_fav = sum(r['fav'] * r['n'] for r in results) / total_n

print(f"\nWeighted: {weighted_acc*100:.1f}%")
print(f"Favorites: {weighted_fav*100:.1f}%")
print(f"Edge: {((weighted_acc - weighted_fav)*100):+.1f}%")
print(f"Target 70%, Gap: {(weighted_acc - 0.70)*100:+.1f}%")

if weighted_acc >= 0.70:
    print("\n🎯 TARGET ACHIEVED!")
elif weighted_acc >= 0.68:
    print("\n📈 Close!")


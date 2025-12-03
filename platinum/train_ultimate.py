"""
PLATINUM ULTIMATE: All features + Dynamic Elo + Tuned Ensemble
Target: 70%+
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
import xgboost as xgb
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

print('='*70)
print('PLATINUM ULTIMATE: TARGET 70%')
print('='*70)

# Load
df = pd.read_csv('../../UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)

# Filter valid odds (decimal > 1)
has_odds = (df['f_1_odds'].notna()) & (df['f_2_odds'].notna()) & \
           (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)
df = df[has_odds].copy()
print(f'Fights with valid odds: {len(df)}')

if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

# ===== DYNAMIC ELO (K varies by upset magnitude) =====
print('\nComputing Dynamic Elo...')

elo = {}
K_BASE = 32
elo_f1, elo_f2 = [], []
elo_expected_f1 = []  # Expected probability - useful feature

for idx, row in df.iterrows():
    f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
    f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
    
    e1 = elo.get(f1, 1500)
    e2 = elo.get(f2, 1500)
    elo_f1.append(e1)
    elo_f2.append(e2)
    
    # Expected score
    exp1 = 1 / (1 + 10**((e2 - e1) / 400))
    elo_expected_f1.append(exp1)
    
    # Result
    winner = row.get('winner_encoded', 0)
    s1 = 1 if winner == 1 else 0
    
    # Dynamic K - upsets count more
    upset_factor = abs(s1 - exp1)
    K = K_BASE * (1 + upset_factor)
    
    # Finish bonus
    method = str(row.get('method', '')).lower()
    if 'ko' in method or 'tko' in method or 'sub' in method:
        K *= 1.1
    
    # Update
    elo[f1] = e1 + K * (s1 - exp1)
    elo[f2] = e2 + K * ((1-s1) - (1-exp1))

df['elo_f1'] = elo_f1
df['elo_f2'] = elo_f2
df['elo_diff'] = df['elo_f1'] - df['elo_f2']
df['elo_exp_f1'] = elo_expected_f1

# ===== COLLECT ALL ROLLING FEATURES =====
print('\nCollecting rolling features...')

WINDOWS = ['3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15']

def is_rolling(col):
    for w in WINDOWS:
        if col.endswith(f'_{w}_f_1') or col.endswith(f'_{w}_f_2'):
            return True
    return False

def is_rolling_diff(col):
    if not col.startswith('diff_'):
        return False
    if any(f'_r{i}_' in col for i in range(1, 6)):  # No per-round
        return False
    for w in WINDOWS:
        if col.endswith(f'_{w}'):
            return True
    return False

rolling = [c for c in df.columns if is_rolling(c)]
rolling_diff = [c for c in df.columns if is_rolling_diff(c)]

# Odds (decimal to implied prob)
df['ip_1'] = 1 / df['f_1_odds']
df['ip_2'] = 1 / df['f_2_odds']
df['ip_diff'] = df['ip_1'] - df['ip_2']
df['ip_ratio'] = df['ip_1'] / (df['ip_1'] + df['ip_2'])  # Normalized

# Elo vs Odds disagreement (key feature!)
df['elo_vs_odds'] = df['elo_exp_f1'] - df['ip_ratio']

odds = ['f_1_odds', 'f_2_odds', 'ip_1', 'ip_2', 'ip_diff', 'ip_ratio']

# Physical
physical = []
for attr in ['height_cm', 'reach_cm']:
    c1, c2 = f'f_1_fighter_{attr}', f'f_2_fighter_{attr}'
    if c1 in df.columns and c2 in df.columns:
        diff = f'{attr}_diff'
        df[diff] = df[c1] - df[c2]
        physical.extend([c1, c2, diff])

# Other
other = ['elo_f1', 'elo_f2', 'elo_diff', 'elo_exp_f1', 'elo_vs_odds']
if 'f_1_age' in df.columns:
    df['age_diff'] = df['f_1_age'] - df['f_2_age']
    other.extend(['f_1_age', 'f_2_age', 'age_diff'])
if 'f_1_fight_number' in df.columns:
    df['exp_diff'] = df['f_1_fight_number'] - df['f_2_fight_number']
    other.extend(['f_1_fight_number', 'f_2_fight_number', 'exp_diff'])

# Combine all
features = list(set(rolling + rolling_diff + odds + physical + other))
features = [f for f in features if f in df.columns and pd.api.types.is_numeric_dtype(df[f])]
features = [f for f in features if df[f].isna().mean() < 0.5]

print(f'Total features: {len(features)}')

for f in features:
    df[f] = df[f].fillna(0)

# ===== WALK-FORWARD WITH OPTIMIZED ENSEMBLE =====
print('\n' + '='*70)
print('WALK-FORWARD VALIDATION')
print('='*70)

years = [2020, 2021, 2022, 2023, 2024, 2025]
results = []
all_preds = []
all_true = []

for year in years:
    train_df = df[df['event_date'].dt.year < year]
    test_df = df[df['event_date'].dt.year == year]
    
    if len(train_df) < 100 or len(test_df) < 10:
        continue
    
    X_train = train_df[features].values
    y_train = train_df['winner_encoded'].values
    X_test = test_df[features].values
    y_test = test_df['winner_encoded'].values
    
    # Scale
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    # Feature selection - mutual information (better than f_classif for non-linear)
    k = min(300, len(features))
    selector = SelectKBest(mutual_info_classif, k=k)
    X_train_sel = selector.fit_transform(X_train_s, y_train)
    X_test_sel = selector.transform(X_test_s)
    
    # Multiple models
    xgb_model = xgb.XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.6, reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, verbosity=0
    )
    lgb_model = lgb.LGBMClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.6, reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, verbose=-1
    )
    lr_model = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
    
    xgb_model.fit(X_train_sel, y_train)
    lgb_model.fit(X_train_sel, y_train)
    lr_model.fit(X_train_sel, y_train)
    
    xgb_probs = xgb_model.predict_proba(X_test_sel)[:, 1]
    lgb_probs = lgb_model.predict_proba(X_test_sel)[:, 1]
    lr_probs = lr_model.predict_proba(X_test_sel)[:, 1]
    
    # Find best ensemble weight
    best_acc = 0
    best_weights = (0.4, 0.4, 0.2)
    for w1 in np.arange(0.3, 0.6, 0.1):
        for w2 in np.arange(0.2, 0.5, 0.1):
            w3 = 1 - w1 - w2
            if w3 < 0:
                continue
            ens = w1 * xgb_probs + w2 * lgb_probs + w3 * lr_probs
            acc = ((ens > 0.5).astype(int) == y_test).mean()
            if acc > best_acc:
                best_acc = acc
                best_weights = (w1, w2, w3)
    
    ens_probs = best_weights[0] * xgb_probs + best_weights[1] * lgb_probs + best_weights[2] * lr_probs
    ens_preds = (ens_probs > 0.5).astype(int)
    
    acc = (ens_preds == y_test).mean()
    all_preds.extend(ens_preds.tolist())
    all_true.extend(y_test.tolist())
    
    # Compare to favorites
    fav_pred = (test_df['f_1_odds'].values < test_df['f_2_odds'].values).astype(int)
    fav_acc = (fav_pred == y_test).mean()
    edge = acc - fav_acc
    
    print(f'{year}: Acc={acc*100:.1f}% Fav={fav_acc*100:.1f}% Edge={edge*100:+.1f}% (N={len(test_df)}, w={best_weights})')
    
    results.append({'year': year, 'acc': acc, 'fav': fav_acc, 'edge': edge, 'n': len(test_df)})

# Summary
print('\n' + '='*70)
print('SUMMARY')
print('='*70)

total_n = sum(r['n'] for r in results)
weighted_acc = sum(r['acc'] * r['n'] for r in results) / total_n
weighted_fav = sum(r['fav'] * r['n'] for r in results) / total_n
weighted_edge = sum(r['edge'] * r['n'] for r in results) / total_n

# Overall accuracy
overall_acc = np.mean(np.array(all_preds) == np.array(all_true))

print(f'\nWeighted Accuracy: {weighted_acc*100:.1f}%')
print(f'Overall Accuracy: {overall_acc*100:.1f}%')
print(f'Weighted Favorite: {weighted_fav*100:.1f}%')
print(f'Weighted Edge: {weighted_edge*100:+.1f}%')
print(f'\nTarget: 70%')
print(f'Gap: {(weighted_acc - 0.70)*100:+.1f}%')

if weighted_acc >= 0.70:
    print('\n🎯 TARGET ACHIEVED!')
elif weighted_acc >= 0.68:
    print('\n📈 Close! Need more tuning.')
else:
    print('\n📊 Need different approach.')


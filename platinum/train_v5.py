"""
PLATINUM v5: Proper odds filtering + All rolling features
Target: Close gap to Gemini's 69%
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print('='*70)
print('PLATINUM v5: PROPER ODDS FILTERING')
print('='*70)

# Load
df = pd.read_csv('../../UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)

print(f'Total fights: {len(df)}')

# Filter to fights with valid odds
has_odds = (df['f_1_odds'].notna()) & (df['f_2_odds'].notna()) & \
           (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)
df = df[has_odds].copy()
print(f'Fights with valid odds: {len(df)}')

if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

# ===== ELO =====
print('\nComputing Elo...')

elo = {}
K = 32
elo_f1, elo_f2 = [], []

for idx, row in df.iterrows():
    f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
    f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
    
    e1 = elo.get(f1, 1500)
    e2 = elo.get(f2, 1500)
    elo_f1.append(e1)
    elo_f2.append(e2)
    
    exp1 = 1 / (1 + 10**((e2 - e1) / 400))
    s1 = 1 if row.get('winner_encoded', 0) == 1 else 0
    elo[f1] = e1 + K * (s1 - exp1)
    elo[f2] = e2 + K * ((1-s1) - (1-exp1))

df['elo_f1'] = elo_f1
df['elo_f2'] = elo_f2
df['elo_diff'] = df['elo_f1'] - df['elo_f2']

# ===== FEATURES =====
print('\nBuilding features...')

WINDOWS = ['3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15']

def is_rolling(col):
    for w in WINDOWS:
        if col.endswith(f'_{w}_f_1') or col.endswith(f'_{w}_f_2'):
            return True
    return False

def is_rolling_diff(col):
    if not col.startswith('diff_'):
        return False
    if any(f'_r{i}_' in col for i in range(1, 6)):
        return False
    for w in WINDOWS:
        if col.endswith(f'_{w}'):
            return True
    return False

rolling = [c for c in df.columns if is_rolling(c)]
rolling_diff = [c for c in df.columns if is_rolling_diff(c)]

# Odds features (decimal)
df['ip_1'] = 1 / df['f_1_odds']  # Decimal odds to probability
df['ip_2'] = 1 / df['f_2_odds']
df['ip_diff'] = df['ip_1'] - df['ip_2']
odds = ['f_1_odds', 'f_2_odds', 'ip_1', 'ip_2', 'ip_diff']

# Physical
physical = []
for attr in ['height_cm', 'reach_cm']:
    c1, c2 = f'f_1_fighter_{attr}', f'f_2_fighter_{attr}'
    if c1 in df.columns and c2 in df.columns:
        diff = f'{attr}_diff'
        df[diff] = df[c1] - df[c2]
        physical.extend([c1, c2, diff])

# Other
other = ['elo_f1', 'elo_f2', 'elo_diff']
if 'f_1_age' in df.columns:
    df['age_diff'] = df['f_1_age'] - df['f_2_age']
    other.extend(['f_1_age', 'f_2_age', 'age_diff'])
if 'f_1_fight_number' in df.columns:
    df['exp_diff'] = df['f_1_fight_number'] - df['f_2_fight_number']
    other.extend(['f_1_fight_number', 'f_2_fight_number', 'exp_diff'])

features = list(set(rolling + rolling_diff + odds + physical + other))
features = [f for f in features if f in df.columns and pd.api.types.is_numeric_dtype(df[f])]
features = [f for f in features if df[f].isna().mean() < 0.5]

print(f'Features: {len(features)}')

for f in features:
    df[f] = df[f].fillna(0)

# ===== WALK-FORWARD =====
print('\n' + '='*70)
print('WALK-FORWARD VALIDATION (2020-2025)')
print('='*70)

years = [2020, 2021, 2022, 2023, 2024, 2025]
results = []

for year in years:
    train_df = df[df['event_date'].dt.year < year]
    test_df = df[df['event_date'].dt.year == year]
    
    if len(train_df) < 100 or len(test_df) < 10:
        continue
    
    X_train = train_df[features].values
    y_train = train_df['winner_encoded'].values
    X_test = test_df[features].values
    y_test = test_df['winner_encoded'].values
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    k = min(200, len(features))
    selector = SelectKBest(f_classif, k=k)
    X_train_sel = selector.fit_transform(X_train_s, y_train)
    X_test_sel = selector.transform(X_test_s)
    
    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.6, reg_alpha=0.1,
        random_state=42, verbosity=0
    )
    model.fit(X_train_sel, y_train)
    
    y_pred = model.predict(X_test_sel)
    y_prob = model.predict_proba(X_test_sel)[:, 1]
    
    acc = (y_pred == y_test).mean()
    
    # Favorites: lower decimal odds = favorite
    fav_pred = (test_df['f_1_odds'].values < test_df['f_2_odds'].values).astype(int)
    fav_acc = (fav_pred == y_test).mean()
    edge = acc - fav_acc
    
    print(f'{year}: Acc={acc*100:.1f}% Fav={fav_acc*100:.1f}% Edge={edge*100:+.1f}% (N={len(test_df)})')
    
    results.append({'year': year, 'acc': acc, 'fav': fav_acc, 'edge': edge, 'n': len(test_df)})

# Summary
print('\n' + '='*70)
print('SUMMARY')
print('='*70)

total_n = sum(r['n'] for r in results)
weighted_acc = sum(r['acc'] * r['n'] for r in results) / total_n
weighted_fav = sum(r['fav'] * r['n'] for r in results) / total_n
weighted_edge = sum(r['edge'] * r['n'] for r in results) / total_n

print(f'\nWeighted Accuracy: {weighted_acc*100:.1f}%')
print(f'Weighted Favorite: {weighted_fav*100:.1f}%')
print(f'Weighted Edge: {weighted_edge*100:+.1f}%')
print(f'\nGemini Leak-Free: 69%')
print(f'Gap: {(weighted_acc - 0.69)*100:+.1f}%')

# Leakage
print('\n' + '='*70)
print('LEAKAGE TEST')
print('='*70)

train_df = df[df['event_date'].dt.year < 2024]
test_df = df[df['event_date'].dt.year == 2024]

X_tr = train_df[features].values
y_shuf = np.random.permutation(train_df['winner_encoded'].values)
X_te = test_df[features].values
y_te = test_df['winner_encoded'].values

scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_te = scaler.transform(X_te)

m = xgb.XGBClassifier(n_estimators=100, max_depth=4, random_state=42, verbosity=0)
m.fit(X_tr, y_shuf)
monkey = (m.predict(X_te) == y_te).mean()
print(f'Monkey: {monkey*100:.1f}%')
print('✓ PASS' if monkey < 0.55 else '⚠️ FAIL')


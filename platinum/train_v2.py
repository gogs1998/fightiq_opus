"""
PLATINUM v2: Focus on odds deviation
Key insight: odds are 66% accurate. We need to find where odds are WRONG.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
import xgboost as xgb
import lightgbm as lgb
from sklearn.neural_network import MLPClassifier
import warnings
warnings.filterwarnings('ignore')

print('='*70)
print('PLATINUM v2: ODDS DEVIATION MODEL')
print('='*70)

# Load
df = pd.read_csv('../../UFC_full_data_golden.csv')
print(f'\nLoaded {len(df)} fights')

df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)

target = 'winner_encoded'
if target not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

# ===== FEATURE ENGINEERING =====
print('\n' + '='*70)
print('FEATURE ENGINEERING')
print('='*70)

# Key features that should predict upset
# 1. Odds-implied probability
df['ip_1'] = 1 / (1 + 10**(df['f_1_odds'] / 400))
df['ip_2'] = 1 / (1 + 10**(df['f_2_odds'] / 400))
df['ip_diff'] = df['ip_1'] - df['ip_2']

# 2. Rolling performance diffs (most predictive)
WINDOWS = ['5', '10']
features = ['ip_1', 'ip_2', 'ip_diff']

for w in WINDOWS:
    # Win rate difference
    if f'wins_{w}_f_1' in df.columns and f'losses_{w}_f_1' in df.columns:
        df[f'wr_{w}_1'] = df[f'wins_{w}_f_1'] / (df[f'wins_{w}_f_1'] + df[f'losses_{w}_f_1'] + 1e-6)
        df[f'wr_{w}_2'] = df[f'wins_{w}_f_2'] / (df[f'wins_{w}_f_2'] + df[f'losses_{w}_f_2'] + 1e-6)
        df[f'wr_{w}_diff'] = df[f'wr_{w}_1'] - df[f'wr_{w}_2']
        features.extend([f'wr_{w}_diff'])
    
    # Strike accuracy difference
    if f'str_acc_{w}_f_1' in df.columns:
        df[f'str_acc_{w}_diff'] = df[f'str_acc_{w}_f_1'] - df[f'str_acc_{w}_f_2']
        features.append(f'str_acc_{w}_diff')
    
    # Strike defense
    if f'str_def_{w}_f_1' in df.columns:
        df[f'str_def_{w}_diff'] = df[f'str_def_{w}_f_1'] - df[f'str_def_{w}_f_2']
        features.append(f'str_def_{w}_diff')
    
    # Takedown accuracy
    if f'td_acc_{w}_f_1' in df.columns:
        df[f'td_acc_{w}_diff'] = df[f'td_acc_{w}_f_1'] - df[f'td_acc_{w}_f_2']
        features.append(f'td_acc_{w}_diff')
    
    # Takedown defense
    if f'td_def_{w}_f_1' in df.columns:
        df[f'td_def_{w}_diff'] = df[f'td_def_{w}_f_1'] - df[f'td_def_{w}_f_2']
        features.append(f'td_def_{w}_diff')
    
    # Strikes landed per minute
    if f'slpm_{w}_f_1' in df.columns:
        df[f'slpm_{w}_diff'] = df[f'slpm_{w}_f_1'] - df[f'slpm_{w}_f_2']
        features.append(f'slpm_{w}_diff')
    
    # Dynamika (momentum)
    if f'dynamika_{w}_f_1' in df.columns:
        df[f'dyn_{w}_diff'] = df[f'dynamika_{w}_f_1'] - df[f'dynamika_{w}_f_2']
        features.append(f'dyn_{w}_diff')
    
    # Chin health
    if f'chin_{w}_f_1' in df.columns:
        df[f'chin_{w}_diff'] = df[f'chin_{w}_f_1'] - df[f'chin_{w}_f_2']
        features.append(f'chin_{w}_diff')

# 3. Physical attributes
if 'f_1_fighter_reach_cm' in df.columns:
    df['reach_diff'] = df['f_1_fighter_reach_cm'] - df['f_2_fighter_reach_cm']
    features.append('reach_diff')

if 'f_1_fighter_height_cm' in df.columns:
    df['height_diff'] = df['f_1_fighter_height_cm'] - df['f_2_fighter_height_cm']
    features.append('height_diff')

if 'f_1_age' in df.columns:
    df['age_diff'] = df['f_1_age'] - df['f_2_age']
    features.append('age_diff')

# 4. Experience
if 'f_1_fight_number' in df.columns:
    df['exp_diff'] = df['f_1_fight_number'] - df['f_2_fight_number']
    features.append('exp_diff')

print(f'Features: {len(features)}')
print(features)

# Clean
for f in features:
    if f in df.columns and df[f].isna().any():
        df[f] = df[f].fillna(0)

feature_cols = [f for f in features if f in df.columns]
print(f'\nValid features: {len(feature_cols)}')

# ===== WALK-FORWARD =====
print('\n' + '='*70)
print('WALK-FORWARD VALIDATION')
print('='*70)

years = [2020, 2021, 2022, 2023, 2024, 2025]
results = []

for year in years:
    train_df = df[df['event_date'].dt.year < year]
    test_df = df[df['event_date'].dt.year == year]
    
    if len(train_df) < 100 or len(test_df) < 10:
        continue
    
    X_train = train_df[feature_cols].values
    y_train = train_df[target].values
    X_test = test_df[feature_cols].values
    y_test = test_df[target].values
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    # Ensemble of models
    models = {
        'LR': LogisticRegression(C=0.1, max_iter=1000),
        'XGB': xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, 
                                  subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0),
        'LGB': lgb.LGBMClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                   subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1),
        'MLP': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
    }
    
    preds = {}
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        preds[name] = model.predict_proba(X_test_s)[:, 1]
    
    # Weighted ensemble
    ensemble_prob = 0.2 * preds['LR'] + 0.4 * preds['XGB'] + 0.2 * preds['LGB'] + 0.2 * preds['MLP']
    y_pred = (ensemble_prob > 0.5).astype(int)
    
    acc = (y_pred == y_test).mean()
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
print(f'\nGemini: 72.38%')
print(f'Gap: {(weighted_acc - 0.7238)*100:+.1f}%')

# Leakage test
print('\n' + '='*70)
print('MONKEY TEST')
print('='*70)

train_df = df[df['event_date'].dt.year < 2024]
test_df = df[df['event_date'].dt.year == 2024]
X_train = train_df[feature_cols].values
y_shuf = np.random.permutation(train_df[target].values)
X_test = test_df[feature_cols].values
y_test = test_df[target].values

scaler = StandardScaler()
X_tr = scaler.fit_transform(X_train)
X_te = scaler.transform(X_test)

m = xgb.XGBClassifier(n_estimators=100, max_depth=4, random_state=42, verbosity=0)
m.fit(X_tr, y_shuf)
monkey = (m.predict(X_te) == y_test).mean()
print(f'Monkey: {monkey*100:.1f}%')
print('✓ PASS' if monkey < 0.55 else '⚠️ FAIL')


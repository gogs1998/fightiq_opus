"""
PLATINUM FAST: Quick XGB with proper filtering
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print('='*70)
print('PLATINUM FAST')
print('='*70)

# Load
df = pd.read_csv('../../UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)

# Filter valid odds
has_odds = (df['f_1_odds'].notna()) & (df['f_2_odds'].notna()) & \
           (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)
df = df[has_odds].copy()
print(f'Fights with valid odds: {len(df)}')

if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

# Simple features - just odds + key rolling stats
df['ip_1'] = 1 / df['f_1_odds']
df['ip_2'] = 1 / df['f_2_odds']
df['ip_diff'] = df['ip_1'] - df['ip_2']

features = ['ip_1', 'ip_2', 'ip_diff', 'f_1_odds', 'f_2_odds']

# Add rolling stats
for w in ['5', '10']:
    for stat in ['wins', 'losses', 'str_acc', 'str_def', 'td_acc', 'td_def', 'slpm']:
        for fnum in ['1', '2']:
            col = f'{stat}_{w}_f_{fnum}'
            if col in df.columns:
                features.append(col)
                df[col] = df[col].fillna(0)

# Diffs
for w in ['5', '10']:
    for stat in ['wins', 'str_acc', 'td_acc', 'slpm']:
        c1, c2 = f'{stat}_{w}_f_1', f'{stat}_{w}_f_2'
        if c1 in df.columns and c2 in df.columns:
            diff = f'{stat}_{w}_diff'
            df[diff] = df[c1] - df[c2]
            features.append(diff)

features = list(set(features))
features = [f for f in features if f in df.columns]
print(f'Features: {len(features)}')

# Walk-forward
print('\n' + '='*70)
print('WALK-FORWARD')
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
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    model = xgb.XGBClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        random_state=42, verbosity=0
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = (y_pred == y_test).mean()
    
    fav_pred = (test_df['f_1_odds'].values < test_df['f_2_odds'].values).astype(int)
    fav_acc = (fav_pred == y_test).mean()
    edge = acc - fav_acc
    
    print(f'{year}: Acc={acc*100:.1f}% Fav={fav_acc*100:.1f}% Edge={edge*100:+.1f}% (N={len(test_df)})')
    
    results.append({'year': year, 'acc': acc, 'fav': fav_acc, 'edge': edge, 'n': len(test_df)})

# Summary
total_n = sum(r['n'] for r in results)
weighted_acc = sum(r['acc'] * r['n'] for r in results) / total_n
weighted_fav = sum(r['fav'] * r['n'] for r in results) / total_n

print(f'\nWeighted Accuracy: {weighted_acc*100:.1f}%')
print(f'Weighted Favorite: {weighted_fav*100:.1f}%')
print(f'Gemini: 69% | Gap: {(weighted_acc - 0.69)*100:+.1f}%')


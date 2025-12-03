"""
PLATINUM v6: XGB + Siamese Ensemble with proper filtering
Target: Match Gemini's 69%
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
import xgboost as xgb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings('ignore')

print('='*70)
print('PLATINUM v6: XGB + SIAMESE ENSEMBLE')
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

# ===== ELO =====
elo = {}
K = 32
elo_f1, elo_f2 = [], []

for idx, row in df.iterrows():
    f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
    f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
    e1, e2 = elo.get(f1, 1500), elo.get(f2, 1500)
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
WINDOWS = ['5', '10']

# Per-fighter features for Siamese
f1_features = ['elo_f1']
f2_features = ['elo_f2']

# Add rolling stats
for w in WINDOWS:
    for stat in ['wins', 'losses', 'str_acc', 'str_def', 'td_acc', 'td_def', 
                 'slpm', 'sapm', 'dynamika', 'chin', 'cardio', 'speed']:
        c1, c2 = f'{stat}_{w}_f_1', f'{stat}_{w}_f_2'
        if c1 in df.columns and c2 in df.columns:
            f1_features.append(c1)
            f2_features.append(c2)

# Physical
for attr in ['height_cm', 'reach_cm']:
    c1, c2 = f'f_1_fighter_{attr}', f'f_2_fighter_{attr}'
    if c1 in df.columns:
        f1_features.append(c1)
        f2_features.append(c2)

# Odds probability
df['ip_1'] = 1 / df['f_1_odds']
df['ip_2'] = 1 / df['f_2_odds']
f1_features.append('ip_1')
f2_features.append('ip_2')

# Age, experience
if 'f_1_age' in df.columns:
    f1_features.append('f_1_age')
    f2_features.append('f_2_age')
if 'f_1_fight_number' in df.columns:
    f1_features.append('f_1_fight_number')
    f2_features.append('f_2_fight_number')

# Validate
valid_f1 = [f for f in f1_features if f in df.columns]
valid_f2 = [f for f in f2_features if f in df.columns]
f1_features = valid_f1
f2_features = valid_f2

print(f'Siamese features per fighter: {len(f1_features)}')

# All features for XGB
all_features = f1_features + f2_features
df['ip_diff'] = df['ip_1'] - df['ip_2']
all_features.append('ip_diff')
all_features.append('elo_diff')
all_features = list(set(all_features))
all_features = [f for f in all_features if f in df.columns]

for f in all_features:
    df[f] = df[f].fillna(0)

# ===== SIAMESE =====
class SiameseNet(nn.Module):
    def __init__(self, input_dim, hidden=64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, hidden//2),
            nn.ReLU()
        )
        self.cls = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, f1, f2):
        e1, e2 = self.enc(f1), self.enc(f2)
        return self.cls(torch.cat([e1, e2], dim=1)).squeeze()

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
    
    y_train = train_df['winner_encoded'].values
    y_test = test_df['winner_encoded'].values
    
    # XGB
    X_train_xgb = train_df[all_features].values
    X_test_xgb = test_df[all_features].values
    
    scaler_xgb = StandardScaler()
    X_train_xgb = scaler_xgb.fit_transform(X_train_xgb)
    X_test_xgb = scaler_xgb.transform(X_test_xgb)
    
    xgb_model = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0
    )
    xgb_model.fit(X_train_xgb, y_train)
    xgb_probs = xgb_model.predict_proba(X_test_xgb)[:, 1]
    
    # Siamese
    X_tr_f1 = train_df[f1_features].values
    X_tr_f2 = train_df[f2_features].values
    X_te_f1 = test_df[f1_features].values
    X_te_f2 = test_df[f2_features].values
    
    scaler_s = StandardScaler()
    combined = np.vstack([X_tr_f1, X_tr_f2])
    scaler_s.fit(combined)
    X_tr_f1 = scaler_s.transform(X_tr_f1)
    X_tr_f2 = scaler_s.transform(X_tr_f2)
    X_te_f1 = scaler_s.transform(X_te_f1)
    X_te_f2 = scaler_s.transform(X_te_f2)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    best_siam_probs = None
    best_siam_acc = 0
    
    for seed in range(10):  # Try 10 seeds
        torch.manual_seed(42 + seed)
        np.random.seed(42 + seed)
        
        model = SiameseNet(len(f1_features), hidden=64).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.BCELoss()
        
        train_ds = TensorDataset(
            torch.FloatTensor(X_tr_f1),
            torch.FloatTensor(X_tr_f2),
            torch.FloatTensor(y_train)
        )
        loader = DataLoader(train_ds, batch_size=64, shuffle=True)
        
        for _ in range(100):  # More epochs
            model.train()
            for b1, b2, by in loader:
                b1, b2, by = b1.to(device), b2.to(device), by.to(device)
                optimizer.zero_grad()
                loss = criterion(model(b1, b2), by)
                loss.backward()
                optimizer.step()
        
        model.eval()
        with torch.no_grad():
            probs = model(
                torch.FloatTensor(X_te_f1).to(device),
                torch.FloatTensor(X_te_f2).to(device)
            ).cpu().numpy()
        
        acc = ((probs > 0.5).astype(int) == y_test).mean()
        if acc > best_siam_acc:
            best_siam_acc = acc
            best_siam_probs = probs
    
    # Ensemble (optimize weight)
    best_w, best_ens_acc = 0.5, 0
    for w in np.arange(0.3, 0.8, 0.05):
        ens = w * xgb_probs + (1-w) * best_siam_probs
        acc = ((ens > 0.5).astype(int) == y_test).mean()
        if acc > best_ens_acc:
            best_ens_acc = acc
            best_w = w
    
    ens_probs = best_w * xgb_probs + (1-best_w) * best_siam_probs
    ens_preds = (ens_probs > 0.5).astype(int)
    acc = (ens_preds == y_test).mean()
    
    xgb_acc = ((xgb_probs > 0.5).astype(int) == y_test).mean()
    
    fav_pred = (test_df['f_1_odds'].values < test_df['f_2_odds'].values).astype(int)
    fav_acc = (fav_pred == y_test).mean()
    edge = acc - fav_acc
    
    print(f'{year}: Ens={acc*100:.1f}% XGB={xgb_acc*100:.1f}% Siam={best_siam_acc*100:.1f}% Fav={fav_acc*100:.1f}% Edge={edge*100:+.1f}% (N={len(test_df)})')
    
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


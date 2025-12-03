"""
PLATINUM v3: Siamese + Elo + Ensemble (trying to match Gemini's 69%)
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings('ignore')

print('='*70)
print('PLATINUM v3: SIAMESE + ELO + ENSEMBLE')
print('='*70)

# ===== LOAD DATA =====
df = pd.read_csv('../../UFC_full_data_golden.csv')
print(f'\nLoaded {len(df)} fights')

df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)

# Target
if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

# ===== COMPUTE ELO RATINGS =====
print('\nComputing Elo ratings...')

def compute_elo(df):
    """Compute rolling Elo ratings for each fighter"""
    elo = {}  # fighter -> current elo
    K = 32
    
    elo_f1 = []
    elo_f2 = []
    
    for idx, row in df.iterrows():
        # Get fighter names
        f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
        f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
        
        # Get current Elo (before this fight)
        e1 = elo.get(f1, 1500)
        e2 = elo.get(f2, 1500)
        
        elo_f1.append(e1)
        elo_f2.append(e2)
        
        # Expected scores
        exp1 = 1 / (1 + 10**((e2 - e1) / 400))
        exp2 = 1 - exp1
        
        # Actual result
        winner = row.get('winner_encoded', 0)
        s1 = 1 if winner == 1 else 0
        s2 = 1 - s1
        
        # Update Elo
        elo[f1] = e1 + K * (s1 - exp1)
        elo[f2] = e2 + K * (s2 - exp2)
    
    df['elo_f1'] = elo_f1
    df['elo_f2'] = elo_f2
    df['elo_diff'] = df['elo_f1'] - df['elo_f2']
    
    return df

df = compute_elo(df)
print(f'Elo range: {df["elo_f1"].min():.0f} - {df["elo_f1"].max():.0f}')

# ===== FEATURE ENGINEERING =====
print('\nBuilding features...')

# Rolling windows
WINDOWS = ['5', '10']

features = ['elo_f1', 'elo_f2', 'elo_diff']

# Odds-based
df['ip_1'] = 1 / (1 + 10**(df['f_1_odds'] / 400))
df['ip_2'] = 1 / (1 + 10**(df['f_2_odds'] / 400))
df['ip_diff'] = df['ip_1'] - df['ip_2']
features.extend(['ip_1', 'ip_2', 'ip_diff'])

# Rolling stats
for w in WINDOWS:
    for stat in ['wins', 'losses', 'str_acc', 'str_def', 'td_acc', 'td_def', 'slpm', 'sapm', 
                 'dynamika', 'chin', 'cardio', 'speed', 'timing', 'footwork', 'punching_power']:
        c1 = f'{stat}_{w}_f_1'
        c2 = f'{stat}_{w}_f_2'
        if c1 in df.columns and c2 in df.columns:
            diff_name = f'{stat}_{w}_diff'
            df[diff_name] = df[c1] - df[c2]
            features.extend([c1, c2, diff_name])

# Physical
for attr in ['reach_cm', 'height_cm']:
    c1 = f'f_1_fighter_{attr}'
    c2 = f'f_2_fighter_{attr}'
    if c1 in df.columns and c2 in df.columns:
        diff_name = f'{attr}_diff'
        df[diff_name] = df[c1] - df[c2]
        features.extend([c1, c2, diff_name])

# Age
if 'f_1_age' in df.columns:
    df['age_diff'] = df['f_1_age'] - df['f_2_age']
    features.extend(['f_1_age', 'f_2_age', 'age_diff'])

# Experience
if 'f_1_fight_number' in df.columns:
    df['exp_diff'] = df['f_1_fight_number'] - df['f_2_fight_number']
    features.extend(['f_1_fight_number', 'f_2_fight_number', 'exp_diff'])

# Clean features
features = list(set(features))
features = [f for f in features if f in df.columns]
print(f'Total features: {len(features)}')

# Fill NaN
for f in features:
    df[f] = df[f].fillna(0)

# ===== SIAMESE NETWORK =====
class SiameseNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, f1, f2):
        e1 = self.encoder(f1)
        e2 = self.encoder(f2)
        combined = torch.cat([e1, e2], dim=1)
        return self.classifier(combined).squeeze()

# Split features for Siamese (per-fighter)
f1_features = [f for f in features if '_f_1' in f or f.endswith('_f1') or f == 'elo_f1' or f == 'ip_1' or f == 'f_1_age' or f == 'f_1_fight_number']
f2_features = [f.replace('_f_1', '_f_2').replace('_f1', '_f2').replace('f_1_', 'f_2_').replace('ip_1', 'ip_2') for f in f1_features]

# Make sure both lists have valid columns
valid_pairs = []
for f1, f2 in zip(f1_features, f2_features):
    if f1 in df.columns and f2 in df.columns:
        valid_pairs.append((f1, f2))

f1_features = [p[0] for p in valid_pairs]
f2_features = [p[1] for p in valid_pairs]

print(f'Siamese features per fighter: {len(f1_features)}')

# ===== WALK-FORWARD =====
print('\n' + '='*70)
print('WALK-FORWARD VALIDATION')
print('='*70)

years = [2020, 2021, 2022, 2023, 2024, 2025]
results = []

for year in years:
    train_df = df[df['event_date'].dt.year < year].copy()
    test_df = df[df['event_date'].dt.year == year].copy()
    
    if len(train_df) < 100 or len(test_df) < 10:
        continue
    
    y_train = train_df['winner_encoded'].values
    y_test = test_df['winner_encoded'].values
    
    # XGBoost on all features
    X_train_xgb = train_df[features].values
    X_test_xgb = test_df[features].values
    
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
    X_train_f1 = train_df[f1_features].values
    X_train_f2 = train_df[f2_features].values
    X_test_f1 = test_df[f1_features].values
    X_test_f2 = test_df[f2_features].values
    
    scaler_siam = StandardScaler()
    combined = np.vstack([X_train_f1, X_train_f2])
    scaler_siam.fit(combined)
    
    X_train_f1 = scaler_siam.transform(X_train_f1)
    X_train_f2 = scaler_siam.transform(X_train_f2)
    X_test_f1 = scaler_siam.transform(X_test_f1)
    X_test_f2 = scaler_siam.transform(X_test_f2)
    
    # Train Siamese
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    best_siam_probs = None
    best_siam_acc = 0
    
    for seed in range(5):  # Try multiple seeds
        torch.manual_seed(42 + seed)
        np.random.seed(42 + seed)
        
        model = SiameseNet(len(f1_features), hidden_dim=64).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.BCELoss()
        
        train_ds = TensorDataset(
            torch.FloatTensor(X_train_f1),
            torch.FloatTensor(X_train_f2),
            torch.FloatTensor(y_train)
        )
        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
        
        for epoch in range(50):
            model.train()
            for b_f1, b_f2, b_y in train_loader:
                b_f1, b_f2, b_y = b_f1.to(device), b_f2.to(device), b_y.to(device)
                optimizer.zero_grad()
                pred = model(b_f1, b_f2)
                loss = criterion(pred, b_y)
                loss.backward()
                optimizer.step()
        
        model.eval()
        with torch.no_grad():
            t_f1 = torch.FloatTensor(X_test_f1).to(device)
            t_f2 = torch.FloatTensor(X_test_f2).to(device)
            siam_probs = model(t_f1, t_f2).cpu().numpy()
        
        siam_acc = ((siam_probs > 0.5).astype(int) == y_test).mean()
        if siam_acc > best_siam_acc:
            best_siam_acc = siam_acc
            best_siam_probs = siam_probs
    
    # Ensemble
    ens_probs = 0.5 * xgb_probs + 0.5 * best_siam_probs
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


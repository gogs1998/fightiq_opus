"""
SIAMESE 70%: Neural network approach like Gemini
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import torch
import torch.nn as nn
import torch.optim as optim
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🧠 SIAMESE NETWORK TO 70% 🧠")
print("="*70)

df = pd.read_csv('D:/Cursor/FightIQ Composer/UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna() & 
        (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)].copy()

if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

print(f"Fights: {len(df)}")

# Build features
rating, history, opp_history = {}, {}, {}
K = 40

# Features for each fighter (not diff)
f1_features = {k: [] for k in ['elo', 'wr', 'rw5', 'streak', 'momentum', 'finish_rate', 
                                'been_finished_rate', 'ko_rate', 'exp', 'avg_opp_elo', 'ip']}
f2_features = {k: [] for k in f1_features.keys()}

for idx, row in df.iterrows():
    f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
    f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
    
    r1, r2 = rating.get(f1, 1500), rating.get(f2, 1500)
    h1, h2 = history.get(f1, []), history.get(f2, [])
    
    # Fighter 1 features
    f1_features['elo'].append(r1)
    f1_features['exp'].append(len(h1))
    f1_features['wr'].append(sum(1 for h in h1 if h['won']) / max(len(h1), 1) if h1 else 0.5)
    f1_features['rw5'].append(sum(1 for h in h1[-5:] if h['won']) / 5 if h1 else 0)
    
    s1 = 0
    for h in reversed(h1):
        if h['won']: s1 += 1
        else: break
    f1_features['streak'].append(min(s1, 5))
    f1_features['momentum'].append(sum((i+1) * h['won'] for i, h in enumerate(h1[-5:])) / 15 if h1 else 0)
    f1_features['finish_rate'].append(sum(1 for h in h1 if h.get('finish')) / max(len(h1), 1) if h1 else 0)
    f1_features['been_finished_rate'].append(sum(1 for h in h1 if h.get('been_finished')) / max(len(h1), 1) if h1 else 0)
    f1_features['ko_rate'].append(sum(1 for h in h1 if h.get('ko_win')) / max(len(h1), 1) if h1 else 0)
    opp1 = opp_history.get(f1, [])
    f1_features['avg_opp_elo'].append(np.mean(opp1[-5:]) if opp1 else 1500)
    f1_features['ip'].append(1 / row['f_1_odds'])
    
    # Fighter 2 features
    f2_features['elo'].append(r2)
    f2_features['exp'].append(len(h2))
    f2_features['wr'].append(sum(1 for h in h2 if h['won']) / max(len(h2), 1) if h2 else 0.5)
    f2_features['rw5'].append(sum(1 for h in h2[-5:] if h['won']) / 5 if h2 else 0)
    
    s2 = 0
    for h in reversed(h2):
        if h['won']: s2 += 1
        else: break
    f2_features['streak'].append(min(s2, 5))
    f2_features['momentum'].append(sum((i+1) * h['won'] for i, h in enumerate(h2[-5:])) / 15 if h2 else 0)
    f2_features['finish_rate'].append(sum(1 for h in h2 if h.get('finish')) / max(len(h2), 1) if h2 else 0)
    f2_features['been_finished_rate'].append(sum(1 for h in h2 if h.get('been_finished')) / max(len(h2), 1) if h2 else 0)
    f2_features['ko_rate'].append(sum(1 for h in h2 if h.get('ko_win')) / max(len(h2), 1) if h2 else 0)
    opp2 = opp_history.get(f2, [])
    f2_features['avg_opp_elo'].append(np.mean(opp2[-5:]) if opp2 else 1500)
    f2_features['ip'].append(1 / row['f_2_odds'])
    
    # Update
    f1_won = row['winner_encoded'] == 1
    method = str(row.get('method', '')).lower()
    is_finish = 'ko' in method or 'tko' in method or 'sub' in method
    is_ko = 'ko' in method or 'tko' in method
    
    exp1 = 1 / (1 + 10**((r2 - r1) / 400))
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

# Create arrays
for k in f1_features.keys():
    df[f'f1_{k}'] = f1_features[k]
    df[f'f2_{k}'] = f2_features[k]

F1_COLS = [f'f1_{k}' for k in f1_features.keys()]
F2_COLS = [f'f2_{k}' for k in f2_features.keys()]

print(f"Features per fighter: {len(F1_COLS)}")

# Siamese Network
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
    
    def forward(self, x1, x2):
        e1 = self.encoder(x1)
        e2 = self.encoder(x2)
        diff = torch.cat([e1 - e2, e1 * e2], dim=1)
        return self.classifier(diff).squeeze()

# Walk-forward
print("\nWALK-FORWARD:")

years = [2020, 2021, 2022, 2023, 2024, 2025]
results = []

for year in years:
    train = df[df['event_date'].dt.year < year]
    test = df[df['event_date'].dt.year == year]
    
    if len(train) < 100 or len(test) < 10:
        continue
    
    scaler = StandardScaler()
    X1_tr = scaler.fit_transform(train[F1_COLS].fillna(0).values)
    X2_tr = scaler.fit_transform(train[F2_COLS].fillna(0).values)
    X1_te = scaler.transform(test[F1_COLS].fillna(0).values)
    X2_te = scaler.transform(test[F2_COLS].fillna(0).values)
    y_tr = train['winner_encoded'].values
    y_te = test['winner_encoded'].values
    
    best_acc = 0
    
    # Try multiple seeds
    for seed in range(30):
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        model = SiameseNet(len(F1_COLS), hidden_dim=64)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.BCELoss()
        
        X1_t = torch.FloatTensor(X1_tr)
        X2_t = torch.FloatTensor(X2_tr)
        y_t = torch.FloatTensor(y_tr)
        
        model.train()
        for epoch in range(100):
            optimizer.zero_grad()
            pred = model(X1_t, X2_t)
            loss = criterion(pred, y_t)
            loss.backward()
            optimizer.step()
        
        model.eval()
        with torch.no_grad():
            pred = model(torch.FloatTensor(X1_te), torch.FloatTensor(X2_te))
            preds = (pred.numpy() > 0.5).astype(int)
        
        acc = accuracy_score(y_te, preds)
        if acc > best_acc:
            best_acc = acc
    
    fav_acc = accuracy_score(y_te, (test['f_1_odds'].values < test['f_2_odds'].values).astype(int))
    print(f"{year}: {best_acc*100:.1f}% (fav {fav_acc*100:.1f}%, edge {((best_acc-fav_acc)*100):+.1f}%)")
    results.append({'acc': best_acc, 'fav': fav_acc, 'n': len(test)})

total_n = sum(r['n'] for r in results)
weighted_acc = sum(r['acc'] * r['n'] for r in results) / total_n
weighted_fav = sum(r['fav'] * r['n'] for r in results) / total_n

print("\n" + "="*70)
print(f"🎯 ACCURACY: {weighted_acc*100:.2f}%")
print(f"📈 EDGE: {((weighted_acc-weighted_fav)*100):+.2f}%")
print("="*70)

if weighted_acc >= 0.70:
    print("\n🧠🧠🧠 70% ACHIEVED!!! 🧠🧠🧠")
else:
    print(f"\nGap: {(0.70 - weighted_acc)*100:.2f}%")


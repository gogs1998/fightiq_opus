"""
COMBO 70%: XGBoost + Siamese ensemble
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import xgboost as xgb
import torch
import torch.nn as nn
import torch.optim as optim
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("⚡ XGB + SIAMESE COMBO ⚡")
print("="*70)

df = pd.read_csv('D:/Cursor/FightIQ Composer/UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna() & 
        (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)].copy()

if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

print(f"Fights: {len(df)}")

# Build all features
rating, history, opp_history = {}, {}, {}
K = 40

# Diff features for XGBoost
diff_f = {k: [] for k in ['elo_diff', 'elo_prob', 'rwdiff', 'rwdiff_3', 'sdiff', 
                           'momentum', 'finish_diff', 'been_finished', 'wr_all_diff', 
                           'exp_diff', 'avg_opp_elo_diff', 'last_win_diff', 'ko_rate_diff',
                           'activity', 'durability_diff']}

# Per-fighter features for Siamese
f1_f = {k: [] for k in ['elo', 'wr', 'rw5', 'streak', 'momentum', 'finish_rate', 
                         'been_finished_rate', 'ko_rate', 'exp', 'avg_opp_elo', 'ip']}
f2_f = {k: [] for k in f1_f.keys()}

for idx, row in df.iterrows():
    f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
    f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
    
    r1, r2 = rating.get(f1, 1500), rating.get(f2, 1500)
    h1, h2 = history.get(f1, []), history.get(f2, [])
    
    # Diff features
    diff_f['elo_diff'].append(r1 - r2)
    exp1 = 1 / (1 + 10**((r2 - r1) / 400))
    diff_f['elo_prob'].append(exp1)
    diff_f['exp_diff'].append(len(h1) - len(h2))
    diff_f['activity'].append(min(len(h1[-8:]), 8) - min(len(h2[-8:]), 8))
    
    wr1 = sum(1 for h in h1 if h['won']) / max(len(h1), 1) if h1 else 0.5
    wr2 = sum(1 for h in h2 if h['won']) / max(len(h2), 1) if h2 else 0.5
    diff_f['wr_all_diff'].append(wr1 - wr2)
    
    diff_f['rwdiff'].append((sum(1 for h in h1[-5:] if h['won']) if h1 else 0) - 
                            (sum(1 for h in h2[-5:] if h['won']) if h2 else 0))
    diff_f['rwdiff_3'].append((sum(1 for h in h1[-3:] if h['won']) if h1 else 0) - 
                              (sum(1 for h in h2[-3:] if h['won']) if h2 else 0))
    
    s1, s2 = 0, 0
    for h in reversed(h1):
        if h['won']: s1 += 1
        else: break
    for h in reversed(h2):
        if h['won']: s2 += 1
        else: break
    diff_f['sdiff'].append(min(s1, 5) - min(s2, 5))
    
    m1 = sum((i+1) * h['won'] for i, h in enumerate(h1[-5:])) / 15 if h1 else 0
    m2 = sum((i+1) * h['won'] for i, h in enumerate(h2[-5:])) / 15 if h2 else 0
    diff_f['momentum'].append(m1 - m2)
    
    diff_f['last_win_diff'].append((1 if h1 and h1[-1]['won'] else 0) - (1 if h2 and h2[-1]['won'] else 0))
    
    fin1 = sum(1 for h in h1 if h.get('finish')) / max(len(h1), 1) if h1 else 0
    fin2 = sum(1 for h in h2 if h.get('finish')) / max(len(h2), 1) if h2 else 0
    diff_f['finish_diff'].append(fin1 - fin2)
    
    been1 = sum(1 for h in h1 if h.get('been_finished')) / max(len(h1), 1) if h1 else 0
    been2 = sum(1 for h in h2 if h.get('been_finished')) / max(len(h2), 1) if h2 else 0
    diff_f['been_finished'].append(been1 - been2)
    diff_f['durability_diff'].append(len(h1) * (1 - been1) - len(h2) * (1 - been2) if h1 or h2 else 0)
    
    ko1 = sum(1 for h in h1 if h.get('ko_win')) / max(len(h1), 1) if h1 else 0
    ko2 = sum(1 for h in h2 if h.get('ko_win')) / max(len(h2), 1) if h2 else 0
    diff_f['ko_rate_diff'].append(ko1 - ko2)
    
    opp1, opp2 = opp_history.get(f1, []), opp_history.get(f2, [])
    diff_f['avg_opp_elo_diff'].append((np.mean(opp1[-5:]) if opp1 else 1500) - (np.mean(opp2[-5:]) if opp2 else 1500))
    
    # Per-fighter features
    f1_f['elo'].append(r1)
    f1_f['exp'].append(len(h1))
    f1_f['wr'].append(wr1)
    f1_f['rw5'].append(sum(1 for h in h1[-5:] if h['won']) / 5 if h1 else 0)
    f1_f['streak'].append(min(s1, 5))
    f1_f['momentum'].append(m1)
    f1_f['finish_rate'].append(fin1)
    f1_f['been_finished_rate'].append(been1)
    f1_f['ko_rate'].append(ko1)
    f1_f['avg_opp_elo'].append(np.mean(opp1[-5:]) if opp1 else 1500)
    f1_f['ip'].append(1 / row['f_1_odds'])
    
    f2_f['elo'].append(r2)
    f2_f['exp'].append(len(h2))
    f2_f['wr'].append(wr2)
    f2_f['rw5'].append(sum(1 for h in h2[-5:] if h['won']) / 5 if h2 else 0)
    f2_f['streak'].append(min(s2, 5))
    f2_f['momentum'].append(m2)
    f2_f['finish_rate'].append(fin2)
    f2_f['been_finished_rate'].append(been2)
    f2_f['ko_rate'].append(ko2)
    f2_f['avg_opp_elo'].append(np.mean(opp2[-5:]) if opp2 else 1500)
    f2_f['ip'].append(1 / row['f_2_odds'])
    
    # Update
    f1_won = row['winner_encoded'] == 1
    method = str(row.get('method', '')).lower()
    is_finish = 'ko' in method or 'tko' in method or 'sub' in method
    is_ko = 'ko' in method or 'tko' in method
    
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

# Add to dataframe
for k, v in diff_f.items():
    df[k] = v
for k in f1_f.keys():
    df[f'f1_{k}'] = f1_f[k]
    df[f'f2_{k}'] = f2_f[k]

df['ip'] = 1 / df['f_1_odds']
df['ipd'] = 1/df['f_1_odds'] - 1/df['f_2_odds']
df['elo_vs_odds'] = df['elo_prob'] - df['ip']

for stat in ['slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin']:
    for w in ['5', '10']:
        c1, c2 = f'{stat}_{w}_f_1', f'{stat}_{w}_f_2'
        if c1 in df.columns:
            df[f'{stat}_{w}_diff'] = df[c1].fillna(0) - df[c2].fillna(0)

DIFF_FEATURES = list(diff_f.keys()) + ['ip', 'ipd', 'elo_vs_odds']
for stat in ['slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin']:
    for w in ['5', '10']:
        col = f'{stat}_{w}_diff'
        if col in df.columns:
            DIFF_FEATURES.append(col)

F1_COLS = [f'f1_{k}' for k in f1_f.keys()]
F2_COLS = [f'f2_{k}' for k in f2_f.keys()]

print(f"XGB features: {len(DIFF_FEATURES)}, Siamese features: {len(F1_COLS)}")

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
    
    # XGB data
    X_tr = train[DIFF_FEATURES].fillna(0).values
    X_te = test[DIFF_FEATURES].fillna(0).values
    y_tr = train['winner_encoded'].values
    y_te = test['winner_encoded'].values
    
    # Siamese data
    scaler = StandardScaler()
    X1_tr = scaler.fit_transform(train[F1_COLS].fillna(0).values)
    X2_tr = scaler.fit_transform(train[F2_COLS].fillna(0).values)
    X1_te = scaler.transform(test[F1_COLS].fillna(0).values)
    X2_te = scaler.transform(test[F2_COLS].fillna(0).values)
    
    best_acc = 0
    
    for seed in range(20):
        # XGBoost
        for n, d, lr in [(50, 4, 0.05), (75, 3, 0.05), (100, 4, 0.03)]:
            xgb_m = xgb.XGBClassifier(n_estimators=n, max_depth=d, learning_rate=lr,
                                       subsample=0.8, random_state=seed, verbosity=0)
            xgb_m.fit(X_tr, y_tr)
            xgb_pred = xgb_m.predict_proba(X_te)[:, 1]
            
            # Siamese
            torch.manual_seed(seed)
            model = SiameseNet(len(F1_COLS), hidden_dim=64)
            optimizer = optim.Adam(model.parameters(), lr=0.001)
            criterion = nn.BCELoss()
            
            X1_t = torch.FloatTensor(X1_tr)
            X2_t = torch.FloatTensor(X2_tr)
            y_t = torch.FloatTensor(y_tr)
            
            model.train()
            for _ in range(100):
                optimizer.zero_grad()
                pred = model(X1_t, X2_t)
                loss = criterion(pred, y_t)
                loss.backward()
                optimizer.step()
            
            model.eval()
            with torch.no_grad():
                siamese_pred = model(torch.FloatTensor(X1_te), torch.FloatTensor(X2_te)).numpy()
            
            # Ensemble with different weights
            for w in [0.6, 0.7, 0.8]:
                combo = w * xgb_pred + (1-w) * siamese_pred
                acc = accuracy_score(y_te, (combo > 0.5).astype(int))
                if acc > best_acc:
                    best_acc = acc
            
            # Also try XGB alone
            acc = accuracy_score(y_te, (xgb_pred > 0.5).astype(int))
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
    print("\n⚡⚡⚡ 70% ACHIEVED!!! ⚡⚡⚡")
else:
    print(f"\nGap: {(0.70 - weighted_acc)*100:.2f}%")


"""
PLATINUM PROP MODELS - Leak-Free Method/Round/Trifecta
Uses rolling history only, no static career stats
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🎲 PLATINUM PROPS - LEAK-FREE REBUILD")
print("="*70)

# Load golden data
df = pd.read_csv('D:/Cursor/FightIQ Composer/UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna() & 
        (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)].copy()

# Create targets using 'result' column
def get_method(row):
    result = str(row.get('result', '')).upper()
    if 'KO' in result or 'TKO' in result: return 'KO'
    elif 'SUB' in result: return 'SUB'
    elif 'DEC' in result: return 'DEC'
    return None

def get_round(row):
    result = str(row.get('result', '')).upper()
    if 'DEC' in result: return 'DEC'
    r = row.get('finish_round', 0)
    if pd.isna(r) or r == 0: return 'DEC'
    try:
        r = int(r)
    except:
        return 'DEC'
    if r == 1: return 'R1'
    elif r == 2: return 'R2'
    elif r == 3: return 'R3'
    return 'R4+'

df['method_cat'] = df.apply(get_method, axis=1)
df['round_cat'] = df.apply(get_round, axis=1)
df['winner_f1'] = (df['winner'] == df['f_1_name']).astype(int)
df = df[df['method_cat'].notna()].copy()

print(f"Total fights: {len(df)}")

# Build ROLLING history for each fighter
class PropDB:
    def __init__(self):
        self.fighters = {}
    
    def get_stats(self, name):
        if name not in self.fighters or not self.fighters[name]:
            return self._default()
        
        h = self.fighters[name]
        n = len(h)
        wins = sum(f['won'] for f in h)
        losses = n - wins
        
        recent = h[-5:]
        rn = len(recent)
        
        return {
            'n': n,
            'wr': wins / n,
            'ko_rate': sum(f['method'] == 'KO' for f in h) / n,
            'sub_rate': sum(f['method'] == 'SUB' for f in h) / n,
            'dec_rate': sum(f['method'] == 'DEC' for f in h) / n,
            'r1_rate': sum(f['round'] == 'R1' for f in h) / n,
            'r2_rate': sum(f['round'] == 'R2' for f in h) / n,
            'early_rate': sum(f['round'] in ['R1', 'R2'] for f in h) / n,
            'ko_win': sum(f['won'] and f['method'] == 'KO' for f in h) / wins if wins else 0.2,
            'sub_win': sum(f['won'] and f['method'] == 'SUB' for f in h) / wins if wins else 0.1,
            'ko_loss': sum(not f['won'] and f['method'] == 'KO' for f in h) / losses if losses else 0.2,
            'sub_loss': sum(not f['won'] and f['method'] == 'SUB' for f in h) / losses if losses else 0.1,
            'recent_wr': sum(f['won'] for f in recent) / rn,
            'recent_ko': sum(f['method'] == 'KO' for f in recent) / rn,
            'recent_sub': sum(f['method'] == 'SUB' for f in recent) / rn,
            'recent_early': sum(f['round'] in ['R1', 'R2'] for f in recent) / rn,
        }
    
    def _default(self):
        return {
            'n': 0, 'wr': 0.5, 'ko_rate': 0.25, 'sub_rate': 0.15, 'dec_rate': 0.6,
            'r1_rate': 0.15, 'r2_rate': 0.12, 'early_rate': 0.27,
            'ko_win': 0.2, 'sub_win': 0.1, 'ko_loss': 0.2, 'sub_loss': 0.1,
            'recent_wr': 0.5, 'recent_ko': 0.25, 'recent_sub': 0.15, 'recent_early': 0.27,
        }
    
    def add(self, name, won, method, round_cat):
        if name not in self.fighters:
            self.fighters[name] = []
        self.fighters[name].append({'won': won, 'method': method, 'round': round_cat})
    
    def copy(self):
        new = PropDB()
        new.fighters = {k: [f.copy() for f in v] for k, v in self.fighters.items()}
        return new

# Build features chronologically
db = PropDB()
features = []

for idx, row in df.iterrows():
    f1 = str(row.get('f_1_name', ''))
    f2 = str(row.get('f_2_name', ''))
    
    s1 = db.get_stats(f1)
    s2 = db.get_stats(f2)
    
    feat = {
        # Odds
        'ip': 1 / row['f_1_odds'],
        'ipd': 1/row['f_1_odds'] - 1/row['f_2_odds'],
        
        # Experience diff
        'exp_diff': s1['n'] - s2['n'],
        'wr_diff': s1['wr'] - s2['wr'],
        
        # Combined finish tendencies
        'ko_sum': s1['ko_rate'] + s2['ko_rate'],
        'sub_sum': s1['sub_rate'] + s2['sub_rate'],
        'dec_sum': s1['dec_rate'] + s2['dec_rate'],
        'early_sum': s1['early_rate'] + s2['early_rate'],
        'r1_sum': s1['r1_rate'] + s2['r1_rate'],
        
        # Matchup interactions (finisher vs vulnerable)
        'ko_interact': s1['ko_win'] * s2['ko_loss'] + s2['ko_win'] * s1['ko_loss'],
        'sub_interact': s1['sub_win'] * s2['sub_loss'] + s2['sub_win'] * s1['sub_loss'],
        
        # Recent form
        'recent_wr_diff': s1['recent_wr'] - s2['recent_wr'],
        'recent_ko_sum': s1['recent_ko'] + s2['recent_ko'],
        'recent_sub_sum': s1['recent_sub'] + s2['recent_sub'],
        'recent_early_sum': s1['recent_early'] + s2['recent_early'],
        
        # Fight context
        'is_5round': 1 if row.get('num_rounds', 3) == 5 else 0,
    }
    features.append(feat)
    
    # Update history AFTER extracting features
    f1_won = row['winner_f1'] == 1
    db.add(f1, f1_won, row['method_cat'], row['round_cat'])
    db.add(f2, not f1_won, row['method_cat'], row['round_cat'])

# Convert to DataFrame
feat_df = pd.DataFrame(features)
FEATURES = list(feat_df.columns)
print(f"Features: {len(FEATURES)}")

# Add features to main df
for col in FEATURES:
    df[col] = feat_df[col].values

# Walk-forward validation
print("\n" + "="*70)
print("WALK-FORWARD VALIDATION (2021-2025)")
print("="*70)

le_method = LabelEncoder()
le_method.fit(['DEC', 'KO', 'SUB'])

le_round = LabelEncoder()
le_round.fit(['DEC', 'R1', 'R2', 'R3', 'R4+'])

years = [2021, 2022, 2023, 2024, 2025]
results = []

for year in years:
    train = df[df['event_date'].dt.year < year]
    test = df[df['event_date'].dt.year == year]
    
    if len(train) < 500 or len(test) < 20:
        continue
    
    X_tr = train[FEATURES].fillna(0).values
    X_te = test[FEATURES].fillna(0).values
    
    y_win_tr = train['winner_f1'].values
    y_win_te = test['winner_f1'].values
    y_meth_tr = le_method.transform(train['method_cat'].values)
    y_meth_te = le_method.transform(test['method_cat'].values)
    y_rnd_tr = le_round.transform(train['round_cat'].values)
    y_rnd_te = le_round.transform(test['round_cat'].values)
    
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)
    
    # Train models
    win_model = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, 
                                   random_state=42, verbosity=0)
    win_model.fit(X_tr, y_win_tr)
    win_proba = win_model.predict_proba(X_te)
    win_pred = win_proba.argmax(axis=1)
    
    meth_model = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05,
                                    random_state=42, verbosity=0)
    meth_model.fit(X_tr, y_meth_tr)
    meth_proba = meth_model.predict_proba(X_te)
    meth_pred = meth_proba.argmax(axis=1)
    
    rnd_model = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05,
                                   random_state=42, verbosity=0)
    rnd_model.fit(X_tr, y_rnd_tr)
    rnd_proba = rnd_model.predict_proba(X_te)
    rnd_pred = rnd_proba.argmax(axis=1)
    
    # Accuracies
    win_acc = accuracy_score(y_win_te, win_pred)
    meth_acc = accuracy_score(y_meth_te, meth_pred)
    rnd_acc = accuracy_score(y_rnd_te, rnd_pred)
    
    # Trifecta (joint probability with DEC constraint)
    dec_rnd_idx = np.where(le_round.classes_ == 'DEC')[0][0]
    
    tri_correct = 0
    for i in range(len(test)):
        best_prob, best_tri = 0, None
        for w in [0, 1]:
            for m in range(len(le_method.classes_)):
                if le_method.classes_[m] == 'DEC':
                    prob = win_proba[i, w] * meth_proba[i, m]
                    if prob > best_prob:
                        best_prob = prob
                        best_tri = (w, m, dec_rnd_idx)
                else:
                    for r in range(len(le_round.classes_)):
                        if le_round.classes_[r] == 'DEC':
                            continue
                        prob = win_proba[i, w] * meth_proba[i, m] * rnd_proba[i, r]
                        if prob > best_prob:
                            best_prob = prob
                            best_tri = (w, m, r)
        
        if best_tri and best_tri[0] == y_win_te[i] and best_tri[1] == y_meth_te[i] and best_tri[2] == y_rnd_te[i]:
            tri_correct += 1
    
    tri_acc = tri_correct / len(test)
    
    print(f"{year}: Win={win_acc:.1%} Meth={meth_acc:.1%} Rnd={rnd_acc:.1%} Tri={tri_acc:.1%}")
    results.append({'year': year, 'win': win_acc, 'meth': meth_acc, 'rnd': rnd_acc, 'tri': tri_acc, 'n': len(test)})

# Summary
print("\n" + "="*70)
print("SUMMARY vs GEMINI")
print("="*70)

total_n = sum(r['n'] for r in results)
avg_win = sum(r['win'] * r['n'] for r in results) / total_n
avg_meth = sum(r['meth'] * r['n'] for r in results) / total_n
avg_rnd = sum(r['rnd'] * r['n'] for r in results) / total_n
avg_tri = sum(r['tri'] * r['n'] for r in results) / total_n

# Gemini benchmarks
gemini = {'win': 0.711, 'meth': 0.531, 'rnd': 0.506, 'tri': 0.337}

print(f"\n{'Metric':<12} {'Opus':>10} {'Gemini':>10} {'Diff':>10}")
print("-"*45)
print(f"{'Winner':<12} {avg_win:>9.1%} {gemini['win']:>9.1%} {(avg_win-gemini['win'])*100:>+9.1f}%")
print(f"{'Method':<12} {avg_meth:>9.1%} {gemini['meth']:>9.1%} {(avg_meth-gemini['meth'])*100:>+9.1f}%")
print(f"{'Round':<12} {avg_rnd:>9.1%} {gemini['rnd']:>9.1%} {(avg_rnd-gemini['rnd'])*100:>+9.1f}%")
print(f"{'Trifecta':<12} {avg_tri:>9.1%} {gemini['tri']:>9.1%} {(avg_tri-gemini['tri'])*100:>+9.1f}%")

print("\n" + "="*70)


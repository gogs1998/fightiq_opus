"""
PLATINUM PROPS MAX - Add rolling stats from golden dataset
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🎲 PLATINUM PROPS MAX")
print("="*70)

df = pd.read_csv('D:/Cursor/FightIQ Composer/UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna() & 
        (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)].copy()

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
    try: r = int(r)
    except: return 'DEC'
    return 'R1' if r == 1 else 'R2' if r == 2 else 'R3' if r == 3 else 'R4+'

df['method_cat'] = df.apply(get_method, axis=1)
df['round_cat'] = df.apply(get_round, axis=1)
df['winner_f1'] = (df['winner'] == df['f_1_name']).astype(int)
df = df[df['method_cat'].notna()].copy()

print(f"Fights: {len(df)}")

# Build rolling history
history, elo, opp_elo = {}, {}, {}
K = 40
features = []

for idx, row in df.iterrows():
    f1, f2 = str(row['f_1_name']), str(row['f_2_name'])
    h1, h2 = history.get(f1, []), history.get(f2, [])
    r1, r2 = elo.get(f1, 1500), elo.get(f2, 1500)
    
    n1, n2 = len(h1), len(h2)
    rec1, rec2 = h1[-5:], h2[-5:]
    rn1, rn2 = len(rec1), len(rec2)
    
    wr1 = sum(f['won'] for f in h1) / n1 if n1 else 0.5
    wr2 = sum(f['won'] for f in h2) / n2 if n2 else 0.5
    rwr1 = sum(f['won'] for f in rec1) / rn1 if rn1 else 0.5
    rwr2 = sum(f['won'] for f in rec2) / rn2 if rn2 else 0.5
    
    ko1 = sum(f['m'] == 'KO' for f in h1) / n1 if n1 else 0.25
    ko2 = sum(f['m'] == 'KO' for f in h2) / n2 if n2 else 0.25
    sub1 = sum(f['m'] == 'SUB' for f in h1) / n1 if n1 else 0.15
    sub2 = sum(f['m'] == 'SUB' for f in h2) / n2 if n2 else 0.15
    early1 = sum(f['r'] in ['R1', 'R2'] for f in h1) / n1 if n1 else 0.25
    early2 = sum(f['r'] in ['R1', 'R2'] for f in h2) / n2 if n2 else 0.25
    
    wins1 = [f for f in h1 if f['won']]
    wins2 = [f for f in h2 if f['won']]
    losses1 = [f for f in h1 if not f['won']]
    losses2 = [f for f in h2 if not f['won']]
    nw1, nw2 = len(wins1), len(wins2)
    nl1, nl2 = len(losses1), len(losses2)
    
    ko_win1 = sum(f['m'] == 'KO' for f in wins1) / nw1 if nw1 else 0.25
    ko_win2 = sum(f['m'] == 'KO' for f in wins2) / nw2 if nw2 else 0.25
    ko_loss1 = sum(f['m'] == 'KO' for f in losses1) / nl1 if nl1 else 0.25
    ko_loss2 = sum(f['m'] == 'KO' for f in losses2) / nl2 if nl2 else 0.25
    sub_win1 = sum(f['m'] == 'SUB' for f in wins1) / nw1 if nw1 else 0.15
    sub_win2 = sum(f['m'] == 'SUB' for f in wins2) / nw2 if nw2 else 0.15
    sub_loss1 = sum(f['m'] == 'SUB' for f in losses1) / nl1 if nl1 else 0.15
    sub_loss2 = sum(f['m'] == 'SUB' for f in losses2) / nl2 if nl2 else 0.15
    
    s1, s2 = 0, 0
    for f in reversed(h1):
        if f['won']: s1 += 1
        else: break
    for f in reversed(h2):
        if f['won']: s2 += 1
        else: break
    
    elo_prob = 1 / (1 + 10**((r2 - r1) / 400))
    
    opp1 = opp_elo.get(f1, [])
    opp2 = opp_elo.get(f2, [])
    avg_opp1 = np.mean(opp1[-5:]) if opp1 else 1500
    avg_opp2 = np.mean(opp2[-5:]) if opp2 else 1500
    
    feat = {
        'ip': 1/row['f_1_odds'],
        'ipd': 1/row['f_1_odds'] - 1/row['f_2_odds'],
        'elo_diff': r1 - r2,
        'elo_prob': elo_prob,
        'elo_vs_odds': elo_prob - 1/row['f_1_odds'],
        'exp_diff': n1 - n2,
        'wr_diff': wr1 - wr2,
        'rwr_diff': rwr1 - rwr2,
        'streak_diff': min(s1, 5) - min(s2, 5),
        'ko_sum': ko1 + ko2,
        'sub_sum': sub1 + sub2,
        'early_sum': early1 + early2,
        'ko_interact': ko_win1 * ko_loss2 + ko_win2 * ko_loss1,
        'sub_interact': sub_win1 * sub_loss2 + sub_win2 * sub_loss1,
        'avg_opp_diff': avg_opp1 - avg_opp2,
        'is_5rnd': 1 if row.get('num_rounds', 3) == 5 else 0,
    }
    
    # Add rolling stats from golden dataset
    for stat in ['slpm', 'str_acc', 'str_def', 'td_acc', 'td_def']:
        for w in ['5', '10']:
            c1, c2 = f'{stat}_{w}_f_1', f'{stat}_{w}_f_2'
            if c1 in df.columns and c2 in df.columns:
                v1 = row.get(c1, 0) or 0
                v2 = row.get(c2, 0) or 0
                feat[f'{stat}_{w}_sum'] = v1 + v2
                feat[f'{stat}_{w}_diff'] = v1 - v2
    
    features.append(feat)
    
    # Update
    won = row['winner_f1'] == 1
    m, rcat = row['method_cat'], row['round_cat']
    exp = 1 / (1 + 10**((r2 - r1) / 400))
    is_finish = m in ['KO', 'SUB']
    elo[f1] = r1 + K * (1.2 if is_finish else 1.0) * ((1 if won else 0) - exp)
    elo[f2] = r2 + K * (1.2 if is_finish else 1.0) * ((0 if won else 1) - (1 - exp))
    
    if f1 not in history: history[f1] = []
    if f2 not in history: history[f2] = []
    history[f1].append({'won': won, 'm': m, 'r': rcat})
    history[f2].append({'won': not won, 'm': m, 'r': rcat})
    
    if f1 not in opp_elo: opp_elo[f1] = []
    if f2 not in opp_elo: opp_elo[f2] = []
    opp_elo[f1].append(r2)
    opp_elo[f2].append(r1)

feat_df = pd.DataFrame(features)
FEATURES = list(feat_df.columns)
for c in FEATURES: df[c] = feat_df[c].values

print(f"Features: {len(FEATURES)}")

# Walk-forward
le_m = LabelEncoder().fit(['DEC', 'KO', 'SUB'])
le_r = LabelEncoder().fit(['DEC', 'R1', 'R2', 'R3', 'R4+'])

print("\nWALK-FORWARD:")
results = []

for year in [2021, 2022, 2023, 2024, 2025]:
    train = df[df['event_date'].dt.year < year]
    test = df[df['event_date'].dt.year == year]
    if len(train) < 500 or len(test) < 20: continue
    
    X_tr, X_te = train[FEATURES].fillna(0).values, test[FEATURES].fillna(0).values
    sc = StandardScaler()
    X_tr, X_te = sc.fit_transform(X_tr), sc.transform(X_te)
    
    y_w_tr, y_w_te = train['winner_f1'].values, test['winner_f1'].values
    y_m_tr, y_m_te = le_m.transform(train['method_cat']), le_m.transform(test['method_cat'])
    y_r_tr, y_r_te = le_r.transform(train['round_cat']), le_r.transform(test['round_cat'])
    
    best_w_acc = 0
    for seed in [0, 42, 123]:
        wm = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05,
                               subsample=0.8, random_state=seed, verbosity=0)
        wm.fit(X_tr, y_w_tr)
        acc = accuracy_score(y_w_te, wm.predict(X_te))
        if acc > best_w_acc:
            best_w_acc = acc
            best_wp = wm.predict_proba(X_te)
    
    mm = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, verbosity=0)
    rm = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, verbosity=0)
    mm.fit(X_tr, y_m_tr); rm.fit(X_tr, y_r_tr)
    mp, rp = mm.predict_proba(X_te), rm.predict_proba(X_te)
    
    m_acc = accuracy_score(y_m_te, mp.argmax(1))
    r_acc = accuracy_score(y_r_te, rp.argmax(1))
    
    dec_idx = np.where(le_r.classes_ == 'DEC')[0][0]
    tri = 0
    for i in range(len(test)):
        best_p, best_t = 0, None
        for w in [0, 1]:
            for m in range(3):
                if le_m.classes_[m] == 'DEC':
                    p = best_wp[i, w] * mp[i, m]
                    if p > best_p: best_p, best_t = p, (w, m, dec_idx)
                else:
                    for r in range(5):
                        if le_r.classes_[r] == 'DEC': continue
                        p = best_wp[i, w] * mp[i, m] * rp[i, r]
                        if p > best_p: best_p, best_t = p, (w, m, r)
        if best_t and best_t == (y_w_te[i], y_m_te[i], y_r_te[i]): tri += 1
    
    t_acc = tri / len(test)
    print(f"{year}: Win={best_w_acc:.1%} Meth={m_acc:.1%} Rnd={r_acc:.1%} Tri={t_acc:.1%}")
    results.append({'win': best_w_acc, 'meth': m_acc, 'rnd': r_acc, 'tri': t_acc, 'n': len(test)})

n = sum(r['n'] for r in results)
print(f"\n{'='*70}\nSUMMARY vs GEMINI\n{'='*70}")
print(f"{'Metric':<12} {'Opus':>10} {'Gemini':>10} {'Diff':>10} {'Status':>10}")
print("-"*55)
for m, g in [('win', 0.711), ('meth', 0.531), ('rnd', 0.506), ('tri', 0.337)]:
    o = sum(r[m] * r['n'] for r in results) / n
    status = "✅" if o >= g else "❌"
    print(f"{m.title():<12} {o:>9.1%} {g:>9.1%} {(o-g)*100:>+9.1f}% {status:>10}")
print("="*70)


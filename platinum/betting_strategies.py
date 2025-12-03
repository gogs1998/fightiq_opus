"""
PLATINUM BETTING STRATEGIES - ROI Analysis on 2024/2025 Holdout
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("💰 PLATINUM BETTING STRATEGIES 💰")
print("="*70)

# Load and prepare data
df = pd.read_csv('D:/Cursor/FightIQ Composer/UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna() & 
        (df['f_1_odds'] > 1.0) & (df['f_2_odds'] > 1.0)].copy()

if 'winner_encoded' not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

# Build features
rating, history, opp_history = {}, {}, {}
K = 40

f = {k: [] for k in ['elo_diff', 'elo_prob', 'rwdiff', 'rwdiff_3', 'rwdiff_10', 
                      'sdiff', 'momentum', 'momentum_3', 'finish_diff', 'been_finished', 
                      'wr_all_diff', 'exp_diff', 'avg_opp_elo_diff', 'last_win_diff',
                      'opp_elo_std_diff', 'ko_rate_diff', 'durability_diff', 'activity']}

for idx, row in df.iterrows():
    f1 = f"{row.get('f_1_fighter_f_name', '')} {row.get('f_1_fighter_l_name', '')}".strip()
    f2 = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}".strip()
    
    r1, r2 = rating.get(f1, 1500), rating.get(f2, 1500)
    h1, h2 = history.get(f1, []), history.get(f2, [])
    
    f['elo_diff'].append(r1 - r2)
    exp1 = 1 / (1 + 10**((r2 - r1) / 400))
    f['elo_prob'].append(exp1)
    f['exp_diff'].append(len(h1) - len(h2))
    f['activity'].append(min(len(h1[-8:]), 8) - min(len(h2[-8:]), 8))
    
    wr1 = sum(1 for h in h1 if h['won']) / max(len(h1), 1) if h1 else 0.5
    wr2 = sum(1 for h in h2 if h['won']) / max(len(h2), 1) if h2 else 0.5
    f['wr_all_diff'].append(wr1 - wr2)
    
    for window, key in [(5, 'rwdiff'), (3, 'rwdiff_3'), (10, 'rwdiff_10')]:
        w1 = sum(1 for h in h1[-window:] if h['won']) if h1 else 0
        w2 = sum(1 for h in h2[-window:] if h['won']) if h2 else 0
        f[key].append(w1 - w2)
    
    s1, s2 = 0, 0
    for h in reversed(h1):
        if h['won']: s1 += 1
        else: break
    for h in reversed(h2):
        if h['won']: s2 += 1
        else: break
    f['sdiff'].append(min(s1, 5) - min(s2, 5))
    
    m1 = sum((i+1) * h['won'] for i, h in enumerate(h1[-5:])) / 15 if h1 else 0
    m2 = sum((i+1) * h['won'] for i, h in enumerate(h2[-5:])) / 15 if h2 else 0
    f['momentum'].append(m1 - m2)
    
    m1_3 = sum((i+1) * h['won'] for i, h in enumerate(h1[-3:])) / 6 if h1 else 0
    m2_3 = sum((i+1) * h['won'] for i, h in enumerate(h2[-3:])) / 6 if h2 else 0
    f['momentum_3'].append(m1_3 - m2_3)
    
    f['last_win_diff'].append((1 if h1 and h1[-1]['won'] else 0) - (1 if h2 and h2[-1]['won'] else 0))
    
    fin1 = sum(1 for h in h1 if h.get('finish')) / max(len(h1), 1) if h1 else 0
    fin2 = sum(1 for h in h2 if h.get('finish')) / max(len(h2), 1) if h2 else 0
    f['finish_diff'].append(fin1 - fin2)
    
    been1 = sum(1 for h in h1 if h.get('been_finished')) / max(len(h1), 1) if h1 else 0
    been2 = sum(1 for h in h2 if h.get('been_finished')) / max(len(h2), 1) if h2 else 0
    f['been_finished'].append(been1 - been2)
    f['durability_diff'].append(len(h1) * (1 - been1) - len(h2) * (1 - been2) if h1 or h2 else 0)
    
    ko1 = sum(1 for h in h1 if h.get('ko_win')) / max(len(h1), 1) if h1 else 0
    ko2 = sum(1 for h in h2 if h.get('ko_win')) / max(len(h2), 1) if h2 else 0
    f['ko_rate_diff'].append(ko1 - ko2)
    
    opp1, opp2 = opp_history.get(f1, []), opp_history.get(f2, [])
    f['avg_opp_elo_diff'].append((np.mean(opp1[-5:]) if opp1 else 1500) - (np.mean(opp2[-5:]) if opp2 else 1500))
    f['opp_elo_std_diff'].append((np.std(opp1[-5:]) if len(opp1) > 1 else 0) - (np.std(opp2[-5:]) if len(opp2) > 1 else 0))
    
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

for k, v in f.items():
    df[k] = v

df['ip'] = 1 / df['f_1_odds']
df['ipd'] = 1/df['f_1_odds'] - 1/df['f_2_odds']
df['elo_vs_odds'] = df['elo_prob'] - df['ip']
df['odds_ratio'] = df['f_2_odds'] / df['f_1_odds']

for stat in ['slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin']:
    for w in ['5', '10']:
        c1, c2 = f'{stat}_{w}_f_1', f'{stat}_{w}_f_2'
        if c1 in df.columns:
            df[f'{stat}_{w}_diff'] = df[c1].fillna(0) - df[c2].fillna(0)

FEATURES = list(f.keys()) + ['ip', 'ipd', 'elo_vs_odds', 'odds_ratio']
for stat in ['slpm', 'str_acc', 'str_def', 'td_acc', 'td_def', 'dynamika', 'chin']:
    for w in ['5', '10']:
        col = f'{stat}_{w}_diff'
        if col in df.columns:
            FEATURES.append(col)

# Train on data before 2024, test on 2024-2025
train = df[df['event_date'].dt.year < 2024]
test = df[df['event_date'].dt.year >= 2024]

X_train = train[FEATURES].fillna(0).values
X_test = test[FEATURES].fillna(0).values
y_train = train['winner_encoded'].values
y_test = test['winner_encoded'].values

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = xgb.XGBClassifier(n_estimators=75, max_depth=4, learning_rate=0.05,
                          subsample=0.8, random_state=42, verbosity=0)
model.fit(X_train, y_train)

# Get predictions
probs = model.predict_proba(X_test)[:, 1]
preds = (probs > 0.5).astype(int)

print(f"\nHoldout: {len(test)} fights (2024-2025)")
print(f"Accuracy: {accuracy_score(y_test, preds)*100:.1f}%")

# Prepare betting data
test = test.copy()
test['prob_f1'] = probs
test['prob_f2'] = 1 - probs
test['pred'] = preds
test['actual'] = y_test

def simulate_betting(test_df, strategy_name, condition_fn, kelly_fraction=0.1):
    """Simulate betting with a given strategy"""
    bankroll = 1000
    initial = bankroll
    bets = 0
    wins = 0
    
    for _, row in test_df.iterrows():
        bet_on, odds, prob = condition_fn(row)
        if bet_on is None:
            continue
        
        bets += 1
        
        # Kelly bet sizing
        edge = prob - (1/odds)
        if edge <= 0:
            continue
        kelly = (prob * odds - 1) / (odds - 1)
        bet_size = bankroll * min(kelly * kelly_fraction, 0.25)
        
        # Determine if bet won
        actual_winner = 'f1' if row['actual'] == 1 else 'f2'
        if bet_on == actual_winner:
            bankroll += bet_size * (odds - 1)
            wins += 1
        else:
            bankroll -= bet_size
    
    roi = (bankroll - initial) / initial * 100
    return {'strategy': strategy_name, 'bets': bets, 'wins': wins, 
            'win_rate': wins/bets*100 if bets > 0 else 0,
            'final': bankroll, 'roi': roi}

# Define strategies
def flat_all(row):
    """Bet on predicted winner"""
    if row['pred'] == 1:
        return 'f1', row['f_1_odds'], row['prob_f1']
    else:
        return 'f2', row['f_2_odds'], row['prob_f2']

def high_conf(row):
    """Only bet when confidence > 60%"""
    if row['prob_f1'] > 0.60:
        return 'f1', row['f_1_odds'], row['prob_f1']
    elif row['prob_f2'] > 0.60:
        return 'f2', row['f_2_odds'], row['prob_f2']
    return None, None, None

def very_high_conf(row):
    """Only bet when confidence > 65%"""
    if row['prob_f1'] > 0.65:
        return 'f1', row['f_1_odds'], row['prob_f1']
    elif row['prob_f2'] > 0.65:
        return 'f2', row['f_2_odds'], row['prob_f2']
    return None, None, None

def ultra_high_conf(row):
    """Only bet when confidence > 70%"""
    if row['prob_f1'] > 0.70:
        return 'f1', row['f_1_odds'], row['prob_f1']
    elif row['prob_f2'] > 0.70:
        return 'f2', row['f_2_odds'], row['prob_f2']
    return None, None, None

def value_bet(row):
    """Only bet when edge > 5%"""
    edge1 = row['prob_f1'] - (1/row['f_1_odds'])
    edge2 = row['prob_f2'] - (1/row['f_2_odds'])
    if edge1 > 0.05:
        return 'f1', row['f_1_odds'], row['prob_f1']
    elif edge2 > 0.05:
        return 'f2', row['f_2_odds'], row['prob_f2']
    return None, None, None

def big_value(row):
    """Only bet when edge > 10%"""
    edge1 = row['prob_f1'] - (1/row['f_1_odds'])
    edge2 = row['prob_f2'] - (1/row['f_2_odds'])
    if edge1 > 0.10:
        return 'f1', row['f_1_odds'], row['prob_f1']
    elif edge2 > 0.10:
        return 'f2', row['f_2_odds'], row['prob_f2']
    return None, None, None

def underdog_value(row):
    """Only bet on underdogs with value"""
    edge1 = row['prob_f1'] - (1/row['f_1_odds'])
    edge2 = row['prob_f2'] - (1/row['f_2_odds'])
    if row['f_1_odds'] > 2.0 and edge1 > 0.05:
        return 'f1', row['f_1_odds'], row['prob_f1']
    elif row['f_2_odds'] > 2.0 and edge2 > 0.05:
        return 'f2', row['f_2_odds'], row['prob_f2']
    return None, None, None

def favorite_value(row):
    """Only bet on favorites with value"""
    edge1 = row['prob_f1'] - (1/row['f_1_odds'])
    edge2 = row['prob_f2'] - (1/row['f_2_odds'])
    if row['f_1_odds'] < 2.0 and edge1 > 0.03:
        return 'f1', row['f_1_odds'], row['prob_f1']
    elif row['f_2_odds'] < 2.0 and edge2 > 0.03:
        return 'f2', row['f_2_odds'], row['prob_f2']
    return None, None, None

# Run all strategies
print("\n" + "="*70)
print("BETTING STRATEGIES (Kelly 0.1)")
print("="*70)

strategies = [
    ('All Predictions', flat_all),
    ('High Conf (>60%)', high_conf),
    ('Very High Conf (>65%)', very_high_conf),
    ('Ultra High Conf (>70%)', ultra_high_conf),
    ('Value (edge>5%)', value_bet),
    ('Big Value (edge>10%)', big_value),
    ('Underdog Value', underdog_value),
    ('Favorite Value', favorite_value),
]

results = []
for name, fn in strategies:
    r = simulate_betting(test, name, fn, kelly_fraction=0.1)
    results.append(r)
    print(f"{name:25} | Bets: {r['bets']:3} | Win: {r['win_rate']:5.1f}% | ROI: {r['roi']:+7.1f}%")

# Try different Kelly fractions
print("\n" + "="*70)
print("KELLY FRACTION ANALYSIS (Value edge>5%)")
print("="*70)

for kf in [0.05, 0.1, 0.15, 0.2, 0.25]:
    r = simulate_betting(test, f'Kelly {kf}', value_bet, kelly_fraction=kf)
    print(f"Kelly {kf:.2f} | Bets: {r['bets']:3} | Win: {r['win_rate']:5.1f}% | ROI: {r['roi']:+7.1f}%")

print("\n" + "="*70)


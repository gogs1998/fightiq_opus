"""
Ensemble Prop Models - Multiple models combined
Try XGBoost + LightGBM + Random Forest ensemble
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("ENSEMBLE PROP MODELS")
print("="*70)

# ============================================================
# DATA PREPARATION (same as before)
# ============================================================
df = pd.read_csv('../data/UFC_full_data_silver.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)

def categorize_method(row):
    result = str(row['result']).upper()
    if 'KO' in result or 'TKO' in result:
        return 'KO'
    elif 'SUB' in result:
        return 'SUB'
    elif 'DEC' in result:
        return 'DEC'
    return None

def categorize_round(row):
    result = str(row['result']).upper()
    if 'DEC' in result:
        return 'DEC'
    r = row.get('finish_round', 0)
    if pd.isna(r) or r == 0:
        return 'DEC'
    r = int(r)
    if r == 1: return 'R1'
    elif r == 2: return 'R2'
    elif r == 3: return 'R3'
    else: return 'R4+'

df['method'] = df.apply(categorize_method, axis=1)
df['round_cat'] = df.apply(categorize_round, axis=1)
df['winner_is_f1'] = (df['winner'] == df['f_1_name']).astype(int)
df = df[df['method'].notna()].copy()
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna()].copy()

# ============================================================
# FIGHTER HISTORY CLASS
# ============================================================
class FighterHistory:
    def __init__(self):
        self.fighters = {}
    
    def get_stats(self, name):
        if name not in self.fighters or len(self.fighters[name]) == 0:
            return self._default_stats()
        
        h = self.fighters[name]
        total = len(h)
        wins = sum(1 for f in h if f['won'])
        
        wins_by_ko = sum(1 for f in h if f['won'] and f['method'] == 'KO')
        wins_by_sub = sum(1 for f in h if f['won'] and f['method'] == 'SUB')
        
        losses = total - wins
        got_kod = sum(1 for f in h if not f['won'] and f['method'] == 'KO')
        got_subbed = sum(1 for f in h if not f['won'] and f['method'] == 'SUB')
        
        ko_involvement = sum(1 for f in h if f['method'] == 'KO') / total
        sub_involvement = sum(1 for f in h if f['method'] == 'SUB') / total
        dec_involvement = sum(1 for f in h if f['method'] == 'DEC') / total
        
        r1_rate = sum(1 for f in h if f['round'] == 'R1') / total
        r2_rate = sum(1 for f in h if f['round'] == 'R2') / total
        r3_rate = sum(1 for f in h if f['round'] == 'R3') / total
        early_rate = sum(1 for f in h if f['round'] in ['R1', 'R2']) / total
        
        recent = h[-5:]
        recent_finishes = sum(1 for f in recent if f['method'] in ['KO', 'SUB']) / len(recent)
        recent_r1 = sum(1 for f in recent if f['round'] == 'R1') / len(recent)
        
        # Finish streak
        finish_streak = 0
        for f in reversed(h):
            if f['method'] in ['KO', 'SUB']:
                finish_streak += 1
            else:
                break
        
        return {
            'n_fights': total,
            'win_rate': wins / total,
            'ko_finish_rate': wins_by_ko / wins if wins > 0 else 0.33,
            'sub_finish_rate': wins_by_sub / wins if wins > 0 else 0.20,
            'ko_vuln': got_kod / losses if losses > 0 else 0.33,
            'sub_vuln': got_subbed / losses if losses > 0 else 0.20,
            'ko_involvement': ko_involvement,
            'sub_involvement': sub_involvement,
            'dec_involvement': dec_involvement,
            'finish_involvement': ko_involvement + sub_involvement,
            'r1_rate': r1_rate,
            'r2_rate': r2_rate,
            'r3_rate': r3_rate,
            'early_rate': early_rate,
            'recent_finishes': recent_finishes,
            'recent_r1': recent_r1,
            'finish_streak': min(finish_streak, 5),
        }
    
    def _default_stats(self):
        return {
            'n_fights': 0, 'win_rate': 0.5,
            'ko_finish_rate': 0.33, 'sub_finish_rate': 0.20,
            'ko_vuln': 0.33, 'sub_vuln': 0.20,
            'ko_involvement': 0.33, 'sub_involvement': 0.20, 'dec_involvement': 0.47,
            'finish_involvement': 0.53,
            'r1_rate': 0.15, 'r2_rate': 0.10, 'r3_rate': 0.05, 'early_rate': 0.25,
            'recent_finishes': 0.5, 'recent_r1': 0.15, 'finish_streak': 0,
        }
    
    def add_fight(self, name, won, method, round_cat):
        if name not in self.fighters:
            self.fighters[name] = []
        self.fighters[name].append({'won': won, 'method': method, 'round': round_cat})
    
    def copy(self):
        new = FighterHistory()
        new.fighters = {k: [f.copy() for f in v] for k, v in self.fighters.items()}
        return new


def build_features(row, s1, s2):
    return {
        # Winner features
        'ip': 1 / row['f_1_odds'],
        'ipd': 1/row['f_1_odds'] - 1/row['f_2_odds'],
        'wr': ((row.get('f_1_fighter_w', 0) or 0) / ((row.get('f_1_fighter_w', 0) or 0) + (row.get('f_1_fighter_l', 0) or 0) + 1)) - \
              ((row.get('f_2_fighter_w', 0) or 0) / ((row.get('f_2_fighter_w', 0) or 0) + (row.get('f_2_fighter_l', 0) or 0) + 1)),
        'slpm_diff': (row.get('f_1_fighter_SlpM', 0) or 0) - (row.get('f_2_fighter_SlpM', 0) or 0),
        'sdef_diff': (row.get('f_1_fighter_Str_Def', 0) or 0) - (row.get('f_2_fighter_Str_Def', 0) or 0),
        
        # KO features
        'f1_ko_rate': s1['ko_finish_rate'],
        'f2_ko_rate': s2['ko_finish_rate'],
        'ko_rate_sum': s1['ko_finish_rate'] + s2['ko_finish_rate'],
        'f1_ko_vuln': s1['ko_vuln'],
        'f2_ko_vuln': s2['ko_vuln'],
        'ko_vuln_sum': s1['ko_vuln'] + s2['ko_vuln'],
        'ko_involve_sum': s1['ko_involvement'] + s2['ko_involvement'],
        
        # KO matchup (F1 finishes vs F2 gets finished)
        'ko_matchup': s1['ko_finish_rate'] * s2['ko_vuln'] + s2['ko_finish_rate'] * s1['ko_vuln'],
        
        # SUB features
        'f1_sub_rate': s1['sub_finish_rate'],
        'f2_sub_rate': s2['sub_finish_rate'],
        'sub_rate_sum': s1['sub_finish_rate'] + s2['sub_finish_rate'],
        'f1_sub_vuln': s1['sub_vuln'],
        'f2_sub_vuln': s2['sub_vuln'],
        'sub_vuln_sum': s1['sub_vuln'] + s2['sub_vuln'],
        'sub_involve_sum': s1['sub_involvement'] + s2['sub_involvement'],
        'sub_avg_sum': (row.get('f_1_fighter_Sub_Avg', 0) or 0) + (row.get('f_2_fighter_Sub_Avg', 0) or 0),
        
        # SUB matchup
        'sub_matchup': s1['sub_finish_rate'] * s2['sub_vuln'] + s2['sub_finish_rate'] * s1['sub_vuln'],
        
        # DEC features
        'dec_involve_sum': s1['dec_involvement'] + s2['dec_involvement'],
        'dec_involve_min': min(s1['dec_involvement'], s2['dec_involvement']),
        
        # Round features
        'r1_rate_sum': s1['r1_rate'] + s2['r1_rate'],
        'r2_rate_sum': s1['r2_rate'] + s2['r2_rate'],
        'r3_rate_sum': s1['r3_rate'] + s2['r3_rate'],
        'early_rate_sum': s1['early_rate'] + s2['early_rate'],
        
        # Form
        'recent_finish_sum': s1['recent_finishes'] + s2['recent_finishes'],
        'recent_r1_sum': s1['recent_r1'] + s2['recent_r1'],
        'finish_streak_sum': s1['finish_streak'] + s2['finish_streak'],
        
        # Overall finish propensity
        'finish_propensity': (s1['finish_involvement'] + s2['finish_involvement']) / 2,
        
        # Stats sums
        'slpm_sum': (row.get('f_1_fighter_SlpM', 0) or 0) + (row.get('f_2_fighter_SlpM', 0) or 0),
        'sapm_sum': (row.get('f_1_fighter_SApM', 0) or 0) + (row.get('f_2_fighter_SApM', 0) or 0),
        'str_def_avg': ((row.get('f_1_fighter_Str_Def', 0) or 0) + (row.get('f_2_fighter_Str_Def', 0) or 0)) / 2,
        'td_def_avg': ((row.get('f_1_fighter_TD_Def', 0) or 0) + (row.get('f_2_fighter_TD_Def', 0) or 0)) / 2,
        
        # Context
        'num_rounds': row.get('num_rounds', 3) or 3,
        'is_5_rounder': 1 if (row.get('num_rounds', 3) or 3) == 5 else 0,
        'exp_sum': s1['n_fights'] + s2['n_fights'],
    }


def build_features_for_split(train_df, test_df):
    history = FighterHistory()
    train_features = []
    
    for _, row in train_df.iterrows():
        f1, f2 = row['f_1_name'], row['f_2_name']
        s1, s2 = history.get_stats(f1), history.get_stats(f2)
        train_features.append(build_features(row, s1, s2))
        
        f1_won = row['winner_is_f1'] == 1
        history.add_fight(f1, f1_won, row['method'], row['round_cat'])
        history.add_fight(f2, not f1_won, row['method'], row['round_cat'])
    
    test_history = history.copy()
    test_features = []
    
    for _, row in test_df.iterrows():
        f1, f2 = row['f_1_name'], row['f_2_name']
        s1, s2 = test_history.get_stats(f1), test_history.get_stats(f2)
        test_features.append(build_features(row, s1, s2))
        
        f1_won = row['winner_is_f1'] == 1
        test_history.add_fight(f1, f1_won, row['method'], row['round_cat'])
        test_history.add_fight(f2, not f1_won, row['method'], row['round_cat'])
    
    return pd.DataFrame(train_features), pd.DataFrame(test_features)


# ============================================================
# WALK-FORWARD WITH ENSEMBLE
# ============================================================
print("\nRunning walk-forward validation with ensemble...")

years = [2020, 2021, 2022, 2023, 2024]
results = []

for year in years:
    train_df = df[df['event_date'] < f'{year}-01-01'].copy()
    test_df = df[(df['event_date'] >= f'{year}-01-01') & (df['event_date'] < f'{year+1}-01-01')].copy()
    
    if len(train_df) < 100 or len(test_df) < 50:
        continue
    
    X_train_df, X_test_df = build_features_for_split(train_df, test_df)
    
    X_train = X_train_df.fillna(0).values
    X_test = X_test_df.fillna(0).values
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    # ======== WINNER ========
    y_train_win = train_df['winner_is_f1'].values
    y_test_win = test_df['winner_is_f1'].values
    
    win_model = xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=0, verbosity=0)
    win_model.fit(X_train_s, y_train_win)
    win_pred = win_model.predict(X_test_s)
    win_acc = accuracy_score(y_test_win, win_pred)
    
    # ======== METHOD ENSEMBLE ========
    le_method = LabelEncoder()
    y_train_method = le_method.fit_transform(train_df['method'].values)
    y_test_method = le_method.transform(test_df['method'].values)
    
    # XGBoost
    xgb_method = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42, verbosity=0)
    xgb_method.fit(X_train_s, y_train_method)
    xgb_proba = xgb_method.predict_proba(X_test_s)
    
    # LightGBM
    lgb_method = lgb.LGBMClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1)
    lgb_method.fit(X_train_s, y_train_method)
    lgb_proba = lgb_method.predict_proba(X_test_s)
    
    # Random Forest
    rf_method = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
    rf_method.fit(X_train_s, y_train_method)
    rf_proba = rf_method.predict_proba(X_test_s)
    
    # Ensemble (average probabilities)
    method_proba = (xgb_proba + lgb_proba + rf_proba) / 3
    method_pred = method_proba.argmax(axis=1)
    method_acc = accuracy_score(y_test_method, method_pred)
    
    # ======== ROUND ENSEMBLE ========
    le_round = LabelEncoder()
    y_train_round = le_round.fit_transform(train_df['round_cat'].values)
    y_test_round = le_round.transform(test_df['round_cat'].values)
    
    # XGBoost
    xgb_round = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42, verbosity=0)
    xgb_round.fit(X_train_s, y_train_round)
    xgb_proba_r = xgb_round.predict_proba(X_test_s)
    
    # LightGBM
    lgb_round = lgb.LGBMClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1)
    lgb_round.fit(X_train_s, y_train_round)
    lgb_proba_r = lgb_round.predict_proba(X_test_s)
    
    # Random Forest
    rf_round = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
    rf_round.fit(X_train_s, y_train_round)
    rf_proba_r = rf_round.predict_proba(X_test_s)
    
    # Ensemble
    round_proba = (xgb_proba_r + lgb_proba_r + rf_proba_r) / 3
    round_pred = round_proba.argmax(axis=1)
    round_acc = accuracy_score(y_test_round, round_pred)
    
    # Trifecta
    trifecta_correct = (win_pred == y_test_win) & (method_pred == y_test_method) & (round_pred == y_test_round)
    trifecta_acc = trifecta_correct.mean()
    
    results.append({
        'Year': year,
        'Win': win_acc,
        'Method': method_acc,
        'Round': round_acc,
        'Trifecta': trifecta_acc,
        'N': len(test_df)
    })
    
    print(f"{year}: Win={win_acc:.1%}, Method={method_acc:.1%}, Round={round_acc:.1%}, Tri={trifecta_acc:.1%}")

# ============================================================
# COMPARISON
# ============================================================
results_df = pd.DataFrame(results)

gemini = {
    2020: {'Win': 0.687, 'Method': 0.536, 'Round': 0.500, 'Trifecta': 0.331},
    2021: {'Win': 0.716, 'Method': 0.547, 'Round': 0.511, 'Trifecta': 0.346},
    2022: {'Win': 0.717, 'Method': 0.486, 'Round': 0.472, 'Trifecta': 0.316},
    2023: {'Win': 0.683, 'Method': 0.524, 'Round': 0.522, 'Trifecta': 0.337},
    2024: {'Win': 0.729, 'Method': 0.567, 'Round': 0.517, 'Trifecta': 0.355},
}

print("\n" + "="*70)
print("FINAL COMPARISON: ENSEMBLE OPUS vs GEMINI")
print("="*70)

opus_avg = results_df[['Win', 'Method', 'Round', 'Trifecta']].mean()
gem_avg = pd.DataFrame(gemini).T.mean()

print(f"\n{'Metric':<10} {'Opus':>8} {'Gemini':>8} {'Diff':>8} {'Status':>8}")
print("-"*48)
for metric in ['Win', 'Method', 'Round', 'Trifecta']:
    o = opus_avg[metric]
    g = gem_avg[metric]
    status = "✓ AHEAD" if o >= g else "✗ behind"
    print(f"{metric:<10} {o:>7.1%} {g:>7.1%} {o-g:>+7.1%} {status:>8}")

print("\n" + "="*70)
print("YEARLY BREAKDOWN")
print("="*70)

for _, row in results_df.iterrows():
    year = int(row['Year'])
    if year in gemini:
        wins = sum(1 for m in ['Win', 'Method', 'Round', 'Trifecta'] if row[m] >= gemini[year][m])
        print(f"\n{year}: {wins}/4 metrics ahead")
        for metric in ['Win', 'Method', 'Round', 'Trifecta']:
            o = row[metric]
            g = gemini[year][metric]
            status = "✓" if o >= g else "✗"
            print(f"  {metric:<8}: {o:.1%} vs {g:.1%} ({o-g:+.1%}) {status}")


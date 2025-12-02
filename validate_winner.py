"""
RIGOROUS VALIDATION
1. Leakage Tests (Monkey Tests)
2. Walk-Forward Testing (2020-2025)
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("RIGOROUS MODEL VALIDATION")
print("="*70)

# ============================================================
# DATA PREPARATION
# ============================================================
df = pd.read_csv('data/UFC_full_data_silver.csv')
df['event_date'] = pd.to_datetime(df['event_date'])
df = df.sort_values('event_date').reset_index(drop=True)
df = df[df['winner'].notna() & ~df['winner'].isin(['Draw', 'NC', 'No Contest'])].copy()
df['y'] = (df['winner'] == df['f_1_name']).astype(int)
df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna()].copy()

print(f"Total fights with odds: {len(df)}")
print(f"Date range: {df['event_date'].min().date()} to {df['event_date'].max().date()}")

# ============================================================
# STRICT TEMPORAL FEATURE BUILDER
# ============================================================
def build_features_strict(train_data, test_data):
    """Build features with STRICT temporal integrity"""
    
    # Build history from training data only
    train_history = {}
    train_recency = []
    
    for idx, row in train_data.iterrows():
        f1, f2 = row['f_1_name'], row['f_2_name']
        h1 = train_history.get(f1, [])
        h2 = train_history.get(f2, [])
        w1 = sum(1 for h in h1[-5:] if h['won']) if h1 else 0
        w2 = sum(1 for h in h2[-5:] if h['won']) if h2 else 0
        s1 = sum(1 for h in reversed(h1) if h['won']) if h1 else 0
        s2 = sum(1 for h in reversed(h2) if h['won']) if h2 else 0
        train_recency.append({'rwdiff': w1-w2, 'sdiff': min(s1,5)-min(s2,5)})
        
        f1_won = row['y'] == 1
        if f1 not in train_history: train_history[f1] = []
        if f2 not in train_history: train_history[f2] = []
        train_history[f1].append({'won': f1_won})
        train_history[f2].append({'won': not f1_won})
    
    # Test with incremental history
    test_history = {k: v.copy() for k, v in train_history.items()}
    test_recency = []
    
    for idx, row in test_data.iterrows():
        f1, f2 = row['f_1_name'], row['f_2_name']
        h1 = test_history.get(f1, [])
        h2 = test_history.get(f2, [])
        w1 = sum(1 for h in h1[-5:] if h['won']) if h1 else 0
        w2 = sum(1 for h in h2[-5:] if h['won']) if h2 else 0
        s1 = sum(1 for h in reversed(h1) if h['won']) if h1 else 0
        s2 = sum(1 for h in reversed(h2) if h['won']) if h2 else 0
        test_recency.append({'rwdiff': w1-w2, 'sdiff': min(s1,5)-min(s2,5)})
        
        f1_won = row['y'] == 1
        if f1 not in test_history: test_history[f1] = []
        if f2 not in test_history: test_history[f2] = []
        test_history[f1].append({'won': f1_won})
        test_history[f2].append({'won': not f1_won})
    
    def add_features(data, recency_list):
        data = data.copy().reset_index(drop=True)
        rec_df = pd.DataFrame(recency_list)
        data['rwdiff'] = rec_df['rwdiff'].values
        data['sdiff'] = rec_df['sdiff'].values
        data['ip'] = 1 / data['f_1_odds']
        data['ipd'] = 1/data['f_1_odds'] - 1/data['f_2_odds']
        data['wr'] = (data['f_1_fighter_w'].fillna(0) / (data['f_1_fighter_w'].fillna(0) + data['f_1_fighter_l'].fillna(0) + 1)) - \
                     (data['f_2_fighter_w'].fillna(0) / (data['f_2_fighter_w'].fillna(0) + data['f_2_fighter_l'].fillna(0) + 1))
        data['slpm'] = data['f_1_fighter_SlpM'].fillna(0) - data['f_2_fighter_SlpM'].fillna(0)
        data['sdef'] = data['f_1_fighter_Str_Def'].fillna(0) - data['f_2_fighter_Str_Def'].fillna(0)
        data['tdef'] = data['f_1_fighter_TD_Def'].fillna(0) - data['f_2_fighter_TD_Def'].fillna(0)
        return data
    
    train_data = add_features(train_data, train_recency)
    test_data = add_features(test_data, test_recency)
    
    return train_data, test_data

FEATURES = ['ip', 'ipd', 'wr', 'slpm', 'sdef', 'tdef', 'rwdiff', 'sdiff']

# ============================================================
# PART 1: LEAKAGE TESTS
# ============================================================
print("\n" + "="*70)
print("PART 1: LEAKAGE TESTS")
print("="*70)

# Use 2024+ as test set
train_df = df[df['event_date'] < '2024-01-01'].copy()
test_df = df[df['event_date'] >= '2024-01-01'].copy()

train_df, test_df = build_features_strict(train_df, test_df)

X_train = train_df[FEATURES].fillna(0).values
X_test = test_df[FEATURES].fillna(0).values
y_train = train_df['y'].values
y_test = test_df['y'].values

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Test 1: Feature Name Scan
print("\n[TEST 1] Feature Name Scan")
forbidden = ['winner', 'result', 'outcome', 'decision', 'target', 'label']
found = [f for f in FEATURES if any(term in f.lower() for term in forbidden)]
if found:
    print(f"  ❌ FAIL: Found forbidden terms: {found}")
else:
    print("  ✓ PASS: No forbidden terms in feature names")

# Test 2: Correlation Check
print("\n[TEST 2] Correlation Check (>0.95 = leak)")
max_corr = 0
max_feat = None
for i, f in enumerate(FEATURES):
    corr = abs(np.corrcoef(X_train[:, i], y_train)[0, 1])
    if corr > max_corr:
        max_corr = corr
        max_feat = f

if max_corr > 0.95:
    print(f"  ❌ FAIL: {max_feat} has {max_corr:.3f} correlation")
else:
    print(f"  ✓ PASS: Max correlation = {max_corr:.3f} ({max_feat})")

# Test 3: Monkey Test - Random Labels
print("\n[TEST 3] Monkey Test - Random Labels")
y_train_shuffled = np.random.permutation(y_train)
m = xgb.XGBClassifier(n_estimators=100, max_depth=3, random_state=42, verbosity=0)
m.fit(X_train_s, y_train_shuffled)
acc_shuffled = accuracy_score(y_test, m.predict(X_test_s))
baseline = max(y_test.mean(), 1 - y_test.mean())

print(f"  Shuffled labels accuracy: {acc_shuffled:.1%}")
print(f"  Expected baseline: ~{baseline:.1%}")

if acc_shuffled > baseline + 0.05:
    print(f"  ❌ FAIL: Model predicts shuffled labels too well")
else:
    print("  ✓ PASS: Cannot predict shuffled labels")

# Test 4: Monkey Test - Random Features
print("\n[TEST 4] Monkey Test - Random Features")
X_random_train = np.random.randn(len(X_train), 8)
X_random_test = np.random.randn(len(X_test), 8)

m = xgb.XGBClassifier(n_estimators=100, max_depth=3, random_state=42, verbosity=0)
m.fit(X_random_train, y_train)
acc_random = accuracy_score(y_test, m.predict(X_random_test))

print(f"  Random features accuracy: {acc_random:.1%}")
print(f"  Expected: ~50%")

if acc_random > 0.60:
    print(f"  ❌ FAIL: Random features predict too well")
else:
    print("  ✓ PASS: Random features don't predict")

# Test 5: Real Model
print("\n[TEST 5] Real Model Baseline")
m = xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=0, verbosity=0)
m.fit(X_train_s, y_train)
real_acc = accuracy_score(y_test, m.predict(X_test_s))
fav_acc = accuracy_score(y_test, (test_df['f_1_odds'] < test_df['f_2_odds']).astype(int))

print(f"  Model accuracy: {real_acc:.1%}")
print(f"  Favorite baseline: {fav_acc:.1%}")
print(f"  Improvement: +{(real_acc - fav_acc)*100:.1f}%")

# ============================================================
# PART 2: WALK-FORWARD TESTING (2020-2025)
# ============================================================
print("\n" + "="*70)
print("PART 2: WALK-FORWARD TESTING (2020-2025)")
print("="*70)

walk_forward_results = []

for test_year in range(2020, 2026):
    # Train on all data before test_year
    train = df[df['event_date'] < f'{test_year}-01-01'].copy()
    test = df[(df['event_date'] >= f'{test_year}-01-01') & 
              (df['event_date'] < f'{test_year+1}-01-01')].copy()
    
    if len(train) < 100 or len(test) < 10:
        continue
    
    # Build strict features
    train, test = build_features_strict(train, test)
    
    X_train = train[FEATURES].fillna(0).values
    X_test = test[FEATURES].fillna(0).values
    y_train = train['y'].values
    y_test = test['y'].values
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    # Train model
    m = xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=0, verbosity=0)
    m.fit(X_train_s, y_train)
    
    # Predict
    preds = m.predict(X_test_s)
    probs = m.predict_proba(X_test_s)[:, 1]
    
    acc = accuracy_score(y_test, preds)
    fav_acc = accuracy_score(y_test, (test['f_1_odds'] < test['f_2_odds']).astype(int))
    
    walk_forward_results.append({
        'year': test_year,
        'train_fights': len(train),
        'test_fights': len(test),
        'accuracy': acc,
        'fav_baseline': fav_acc,
        'improvement': acc - fav_acc
    })
    
    print(f"\n{test_year}:")
    print(f"  Train: {len(train)} fights, Test: {len(test)} fights")
    print(f"  Model: {acc:.1%}, Favorite: {fav_acc:.1%}, Improvement: {(acc-fav_acc)*100:+.1f}%")

# Summary
print("\n" + "="*70)
print("WALK-FORWARD SUMMARY")
print("="*70)

wf_df = pd.DataFrame(walk_forward_results)
print(f"\n{'Year':<6} {'Fights':<8} {'Model':<10} {'Favorite':<10} {'Edge':<10}")
print("-"*50)
for _, r in wf_df.iterrows():
    print(f"{r['year']:<6} {r['test_fights']:<8} {r['accuracy']*100:<9.1f}% {r['fav_baseline']*100:<9.1f}% {r['improvement']*100:+.1f}%")

print(f"\nOverall Walk-Forward:")
print(f"  Average accuracy: {wf_df['accuracy'].mean()*100:.1f}%")
print(f"  Average favorite: {wf_df['fav_baseline'].mean()*100:.1f}%")
print(f"  Average edge: {wf_df['improvement'].mean()*100:+.1f}%")
print(f"  Years tested: {len(wf_df)}")

total_test_fights = wf_df['test_fights'].sum()
weighted_acc = sum(r['accuracy'] * r['test_fights'] for _, r in wf_df.iterrows()) / total_test_fights
weighted_fav = sum(r['fav_baseline'] * r['test_fights'] for _, r in wf_df.iterrows()) / total_test_fights

print(f"\nWeighted by fight count:")
print(f"  Weighted accuracy: {weighted_acc*100:.1f}%")
print(f"  Weighted favorite: {weighted_fav*100:.1f}%")
print(f"  Weighted edge: {(weighted_acc-weighted_fav)*100:+.1f}%")

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "="*70)
print("FINAL VALIDATION SUMMARY")
print("="*70)

leakage_pass = (len(found) == 0 and max_corr <= 0.95 and 
                acc_shuffled <= baseline + 0.05 and acc_random <= 0.60)

print(f"\nLeakage Tests: {'✓ ALL PASSED' if leakage_pass else '❌ SOME FAILED'}")
print(f"Walk-Forward Accuracy: {weighted_acc*100:.1f}%")
print(f"Edge Over Favorites: {(weighted_acc-weighted_fav)*100:+.1f}%")
print(f"Model is {'VALID' if leakage_pass else 'SUSPECT'}")


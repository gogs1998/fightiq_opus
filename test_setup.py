"""
FightIQ Opus - Test Setup

Quick test to verify all paths and imports work correctly.
"""
import os
import sys

print("="*70)
print("FIGHTIQ OPUS - SETUP TEST")
print("="*70)

# Test 1: Check data file exists
print("\n[TEST 1] Data file")
data_path = os.path.join(os.path.dirname(__file__), 'data', 'UFC_full_data_silver.csv')
if os.path.exists(data_path):
    import pandas as pd
    df = pd.read_csv(data_path)
    print(f"  ✓ PASS: {len(df)} fights loaded")
else:
    print(f"  ✗ FAIL: Data file not found at {data_path}")
    sys.exit(1)

# Test 2: Check imports
print("\n[TEST 2] Dependencies")
try:
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb
    import lightgbm as lgb
    import joblib
    print("  ✓ PASS: All core imports successful")
except ImportError as e:
    print(f"  ✗ FAIL: {e}")
    print("  Run: pip install -r requirements.txt")
    sys.exit(1)

# Test 3: Check folder structure
print("\n[TEST 3] Folder structure")
required_dirs = ['data', 'models', 'winner', 'props', 'results']
for d in required_dirs:
    path = os.path.join(os.path.dirname(__file__), d)
    if os.path.isdir(path):
        print(f"  ✓ {d}/")
    else:
        print(f"  ✗ Missing: {d}/")

# Test 4: Check key files
print("\n[TEST 4] Key files")
required_files = [
    'winner/train.py',
    'winner/predict.py',
    'props/train.py',
    'props/predict.py',
    'validate.py',
    'backtest.py',
    'README.md',
    'requirements.txt',
]
for f in required_files:
    path = os.path.join(os.path.dirname(__file__), f)
    if os.path.exists(path):
        print(f"  ✓ {f}")
    else:
        print(f"  ✗ Missing: {f}")

print("\n" + "="*70)
print("SETUP TEST COMPLETE")
print("="*70)
print("""
Next steps:
  1. cd fightiq_opus
  2. python winner/train.py    # Train winner model
  3. python props/train.py     # Train prop models
  4. python validate.py        # Run validation
  5. python backtest.py        # Run betting backtest
""")


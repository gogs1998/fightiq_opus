"""
FightIQ Gold Pipeline - Model Training

Train the validated XGBoost model with strict temporal features.
Saves model and scaler for production use.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import xgboost as xgb
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
FEATURES = ['ip', 'ipd', 'wr', 'slpm', 'sdef', 'tdef', 'rwdiff', 'sdiff']

MODEL_PARAMS = {
    'n_estimators': 300,
    'max_depth': 3,
    'learning_rate': 0.05,
    'random_state': 0,
    'verbosity': 0
}

# ============================================================
# STRICT TEMPORAL FEATURE BUILDER
# ============================================================
def build_features_strict(train_data, test_data=None):
    """
    Build features with STRICT temporal integrity.
    Fighter history is built incrementally - no future leakage.
    """
    
    # Build history from training data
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
    
    if test_data is not None:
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
        
        test_data = add_features(test_data, test_recency)
        return train_data, test_data, train_history
    
    return train_data, train_history

# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================
def train_model(holdout_year=2024, save=True):
    """
    Train the model with data before holdout_year.
    
    Args:
        holdout_year: Year to use as test set (default 2024)
        save: Whether to save model files (default True)
    
    Returns:
        model, scaler, accuracy, fighter_history
    """
    print("="*70)
    print(f"TRAINING FIGHTIQ GOLD MODEL (holdout: {holdout_year}+)")
    print("="*70)
    
    # Load data
    df = pd.read_csv('../data/UFC_full_data_silver.csv')
    df['event_date'] = pd.to_datetime(df['event_date'])
    df = df.sort_values('event_date').reset_index(drop=True)
    df = df[df['winner'].notna() & ~df['winner'].isin(['Draw', 'NC', 'No Contest'])].copy()
    df['y'] = (df['winner'] == df['f_1_name']).astype(int)
    df = df[df['f_1_odds'].notna() & df['f_2_odds'].notna()].copy()
    
    print(f"Total fights: {len(df)}")
    
    # Split
    train_df = df[df['event_date'] < f'{holdout_year}-01-01'].copy()
    test_df = df[df['event_date'] >= f'{holdout_year}-01-01'].copy()
    
    print(f"Train: {len(train_df)} fights (before {holdout_year})")
    print(f"Test: {len(test_df)} fights ({holdout_year}+)")
    
    # Build features
    train_df, test_df, fighter_history = build_features_strict(train_df, test_df)
    
    X_train = train_df[FEATURES].fillna(0).values
    X_test = test_df[FEATURES].fillna(0).values
    y_train = train_df['y'].values
    y_test = test_df['y'].values
    
    # Scale
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    # Train
    print("\nTraining XGBoost...")
    model = xgb.XGBClassifier(**MODEL_PARAMS)
    model.fit(X_train_s, y_train)
    
    # Evaluate
    train_acc = accuracy_score(y_train, model.predict(X_train_s))
    test_acc = accuracy_score(y_test, model.predict(X_test_s))
    fav_acc = accuracy_score(y_test, (test_df['f_1_odds'] < test_df['f_2_odds']).astype(int))
    
    print(f"\nResults:")
    print(f"  Train accuracy: {train_acc:.1%}")
    print(f"  Test accuracy: {test_acc:.1%}")
    print(f"  Favorite baseline: {fav_acc:.1%}")
    print(f"  Edge over favorites: {(test_acc - fav_acc)*100:+.1f}%")
    
    # Save
    if save:
        os.makedirs('../models', exist_ok=True)
        joblib.dump(model, '../models/xgb_model.pkl')
        joblib.dump(scaler, '../models/scaler.pkl')
        joblib.dump(fighter_history, '../models/fighter_history.pkl')
        joblib.dump(FEATURES, '../models/features.pkl')
        print(f"\nModel saved to ../models/")
    
    return model, scaler, test_acc, fighter_history


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    model, scaler, accuracy, history = train_model(holdout_year=2024, save=True)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)
    print(f"Model accuracy: {accuracy:.1%}")
    print(f"Fighters in database: {len(history)}")
    print(f"\nFiles saved:")
    print(f"  - models/xgb_model.pkl")
    print(f"  - models/scaler.pkl")
    print(f"  - models/fighter_history.pkl")
    print(f"  - models/features.pkl")

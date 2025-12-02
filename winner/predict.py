"""
FightIQ Gold Pipeline - Prediction

Load saved model and make predictions for upcoming fights.
"""
import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# LOAD MODEL
# ============================================================
def load_model():
    """Load trained model, scaler, and fighter history"""
    model = joblib.load('../models/xgb_model.pkl')
    scaler = joblib.load('../models/scaler.pkl')
    fighter_history = joblib.load('../models/fighter_history.pkl')
    features = joblib.load('../models/features.pkl')
    
    # Load fighter stats from data
    df = pd.read_csv('../data/UFC_full_data_silver.csv')
    fighter_stats = {}
    
    for idx, row in df.iterrows():
        fighter_stats[row['f_1_name']] = {
            'w': row.get('f_1_fighter_w', 0) or 0,
            'l': row.get('f_1_fighter_l', 0) or 0,
            'SlpM': row.get('f_1_fighter_SlpM', 0) or 0,
            'Str_Def': row.get('f_1_fighter_Str_Def', 0) or 0,
            'TD_Def': row.get('f_1_fighter_TD_Def', 0) or 0,
        }
        fighter_stats[row['f_2_name']] = {
            'w': row.get('f_2_fighter_w', 0) or 0,
            'l': row.get('f_2_fighter_l', 0) or 0,
            'SlpM': row.get('f_2_fighter_SlpM', 0) or 0,
            'Str_Def': row.get('f_2_fighter_Str_Def', 0) or 0,
            'TD_Def': row.get('f_2_fighter_TD_Def', 0) or 0,
        }
    
    return model, scaler, fighter_history, fighter_stats, features


# ============================================================
# PREDICT SINGLE FIGHT
# ============================================================
def predict_fight(model, scaler, fighter_history, fighter_stats, 
                  f1_name, f2_name, f1_odds, f2_odds):
    """
    Predict probability of Fighter 1 winning.
    
    Args:
        model: Trained XGBoost model
        scaler: Fitted StandardScaler
        fighter_history: Dict of fighter fight history
        fighter_stats: Dict of fighter career stats
        f1_name: Fighter 1 name (must match database)
        f2_name: Fighter 2 name (must match database)
        f1_odds: Decimal odds for Fighter 1
        f2_odds: Decimal odds for Fighter 2
    
    Returns:
        prob_f1: Probability Fighter 1 wins
        prob_f2: Probability Fighter 2 wins
        f1_fights: Number of fights in database for F1
        f2_fights: Number of fights in database for F2
    """
    
    # Get fighter data
    f1_fights = len(fighter_history.get(f1_name, []))
    f2_fights = len(fighter_history.get(f2_name, []))
    
    if f1_fights == 0 and f2_fights == 0:
        print(f"WARNING: Neither fighter in database!")
        return 0.5, 0.5, 0, 0
    
    if f1_fights == 0:
        print(f"WARNING: {f1_name} not in database, using defaults")
    if f2_fights == 0:
        print(f"WARNING: {f2_name} not in database, using defaults")
    
    # Get stats
    s1 = fighter_stats.get(f1_name, {'w': 0, 'l': 0, 'SlpM': 0, 'Str_Def': 0, 'TD_Def': 0})
    s2 = fighter_stats.get(f2_name, {'w': 0, 'l': 0, 'SlpM': 0, 'Str_Def': 0, 'TD_Def': 0})
    
    # Get history
    h1 = fighter_history.get(f1_name, [])
    h2 = fighter_history.get(f2_name, [])
    
    # Recent wins (last 5)
    w1 = sum(1 for h in h1[-5:] if h['won']) if h1 else 0
    w2 = sum(1 for h in h2[-5:] if h['won']) if h2 else 0
    
    # Current streak
    s1_streak = sum(1 for h in reversed(h1) if h['won']) if h1 else 0
    s2_streak = sum(1 for h in reversed(h2) if h['won']) if h2 else 0
    
    # Build features
    ip = 1 / f1_odds
    ipd = 1/f1_odds - 1/f2_odds
    wr = (s1['w'] / (s1['w'] + s1['l'] + 1)) - (s2['w'] / (s2['w'] + s2['l'] + 1))
    slpm = s1['SlpM'] - s2['SlpM']
    sdef = s1['Str_Def'] - s2['Str_Def']
    tdef = s1['TD_Def'] - s2['TD_Def']
    rwdiff = w1 - w2
    sdiff = min(s1_streak, 5) - min(s2_streak, 5)
    
    features = np.array([[ip, ipd, wr, slpm, sdef, tdef, rwdiff, sdiff]])
    features_s = scaler.transform(features)
    
    prob_f1 = model.predict_proba(features_s)[0, 1]
    
    return prob_f1, 1 - prob_f1, f1_fights, f2_fights


# ============================================================
# BET RECOMMENDATION
# ============================================================
def get_bet_recommendation(prob_f1, f1_odds, f2_odds, f1_name, f2_name,
                           min_edge=0.08, min_conf=0.55):
    """
    Get betting recommendation based on model probability.
    
    Uses underdog value strategy:
    - Only bet on underdogs
    - Require 8%+ edge over implied odds
    - Require 55%+ model confidence
    """
    
    implied_f1 = 1 / f1_odds
    implied_f2 = 1 / f2_odds
    
    prob_f2 = 1 - prob_f1
    
    edge_f1 = prob_f1 - implied_f1
    edge_f2 = prob_f2 - implied_f2
    
    is_underdog_f1 = f1_odds > f2_odds
    is_underdog_f2 = f2_odds > f1_odds
    
    # Check F1
    if edge_f1 >= min_edge and prob_f1 >= min_conf and is_underdog_f1:
        return {
            'bet': f1_name,
            'odds': f1_odds,
            'prob': prob_f1,
            'edge': edge_f1,
            'stake': 20  # Flat stake
        }
    
    # Check F2
    if edge_f2 >= min_edge and prob_f2 >= min_conf and is_underdog_f2:
        return {
            'bet': f2_name,
            'odds': f2_odds,
            'prob': prob_f2,
            'edge': edge_f2,
            'stake': 20  # Flat stake
        }
    
    return None


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("="*70)
    print("FIGHTIQ PREDICTION DEMO")
    print("="*70)
    
    # Check if model exists
    if not os.path.exists('../models/xgb_model.pkl'):
        print("Model not found. Run train.py first.")
        exit(1)
    
    # Load model
    print("\nLoading model...")
    model, scaler, history, stats, features = load_model()
    print(f"Loaded model with {len(history)} fighters")
    
    # Example prediction
    print("\n" + "="*70)
    print("EXAMPLE: Merab Dvalishvili vs Petr Yan")
    print("="*70)
    
    f1 = "Merab Dvalishvili"
    f2 = "Petr Yan"
    f1_odds = 1.23
    f2_odds = 4.27
    
    prob_f1, prob_f2, f1_data, f2_data = predict_fight(
        model, scaler, history, stats, f1, f2, f1_odds, f2_odds
    )
    
    print(f"\n{f1} vs {f2}")
    print(f"  Data: {f1_data} fights vs {f2_data} fights")
    print(f"  Odds: {f1_odds} vs {f2_odds}")
    print(f"  Model: {prob_f1*100:.1f}% vs {prob_f2*100:.1f}%")
    
    pick = f1 if prob_f1 > 0.5 else f2
    conf = max(prob_f1, prob_f2)
    print(f"  >>> PICK: {pick} ({conf*100:.1f}%)")
    
    # Check for bet
    bet = get_bet_recommendation(prob_f1, f1_odds, f2_odds, f1, f2)
    if bet:
        print(f"  >>> BET: {bet['bet']} @ {bet['odds']} (Edge: {bet['edge']*100:.1f}%)")
    else:
        print(f"  >>> No value bet found")

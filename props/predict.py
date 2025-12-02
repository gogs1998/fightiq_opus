"""
Gold Prop Pipeline - Prediction Script

Makes predictions for all prop bets on an upcoming fight.
"""
import pandas as pd
import numpy as np
import joblib
import os
import sys
sys.path.insert(0, '../gold')
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# LOAD MODELS
# ============================================================
def load_all_models():
    """Load all models needed for prop predictions"""
    
    models = {}
    
    # Winner model (from gold)
    models['winner'] = {
        'model': joblib.load('../gold/models/xgb_model.pkl'),
        'scaler': joblib.load('../gold/models/scaler.pkl'),
        'history': joblib.load('../gold/models/fighter_history.pkl'),
    }
    
    # Method model
    models['method'] = {
        'model': joblib.load('models/method_model.pkl'),
        'scaler': joblib.load('models/method_scaler.pkl'),
        'encoder': joblib.load('models/method_encoder.pkl'),
        'history': joblib.load('models/fighter_finish_history.pkl'),
    }
    
    # Finish model
    models['finish'] = {
        'model': joblib.load('models/finish_model.pkl'),
        'scaler': joblib.load('models/finish_scaler.pkl'),
    }
    
    # Round model
    models['round'] = {
        'model': joblib.load('models/round_model.pkl'),
        'u15_model': joblib.load('models/round_u15_model.pkl'),
        'u25_model': joblib.load('models/round_u25_model.pkl'),
        'scaler': joblib.load('models/round_scaler.pkl'),
        'encoder': joblib.load('models/round_encoder.pkl'),
        'history': joblib.load('models/fighter_round_history.pkl'),
    }
    
    # Prop models (F1/F2 by method)
    models['props'] = {
        'models': joblib.load('models/prop_models.pkl'),
        'scaler': joblib.load('models/prop_scaler.pkl'),
    }
    
    # Load fighter stats
    df = pd.read_csv('../data/UFC_full_data_silver.csv')
    fighter_stats = {}
    
    for _, row in df.iterrows():
        fighter_stats[row['f_1_name']] = {
            'w': row.get('f_1_fighter_w', 0) or 0,
            'l': row.get('f_1_fighter_l', 0) or 0,
            'SlpM': row.get('f_1_fighter_SlpM', 0) or 0,
            'SApM': row.get('f_1_fighter_SApM', 0) or 0,
            'Str_Def': row.get('f_1_fighter_Str_Def', 0) or 0,
            'TD_Def': row.get('f_1_fighter_TD_Def', 0) or 0,
            'Sub_Avg': row.get('f_1_fighter_Sub_Avg', 0) or 0,
            'TD_Avg': row.get('f_1_fighter_TD_Avg', 0) or 0,
        }
        fighter_stats[row['f_2_name']] = {
            'w': row.get('f_2_fighter_w', 0) or 0,
            'l': row.get('f_2_fighter_l', 0) or 0,
            'SlpM': row.get('f_2_fighter_SlpM', 0) or 0,
            'SApM': row.get('f_2_fighter_SApM', 0) or 0,
            'Str_Def': row.get('f_2_fighter_Str_Def', 0) or 0,
            'TD_Def': row.get('f_2_fighter_TD_Def', 0) or 0,
            'Sub_Avg': row.get('f_2_fighter_Sub_Avg', 0) or 0,
            'TD_Avg': row.get('f_2_fighter_TD_Avg', 0) or 0,
        }
    
    models['fighter_stats'] = fighter_stats
    
    return models


# ============================================================
# PREDICTION FUNCTION
# ============================================================
def predict_fight(models, f1_name, f2_name, f1_odds, f2_odds, num_rounds=3):
    """
    Predict all props for a fight.
    
    Returns dict with all probabilities.
    """
    
    # Get fighter data
    stats = models['fighter_stats']
    s1 = stats.get(f1_name, {'w': 0, 'l': 0, 'SlpM': 0, 'SApM': 0, 'Str_Def': 0, 'TD_Def': 0, 'Sub_Avg': 0, 'TD_Avg': 0})
    s2 = stats.get(f2_name, {'w': 0, 'l': 0, 'SlpM': 0, 'SApM': 0, 'Str_Def': 0, 'TD_Def': 0, 'Sub_Avg': 0, 'TD_Avg': 0})
    
    # Fighter history
    win_hist = models['winner']['history']
    h1 = win_hist.get(f1_name, [])
    h2 = win_hist.get(f2_name, [])
    
    # Recent wins
    w1 = sum(1 for h in h1[-5:] if h['won']) if h1 else 0
    w2 = sum(1 for h in h2[-5:] if h['won']) if h2 else 0
    
    # Win rates
    wr1 = s1['w'] / (s1['w'] + s1['l'] + 1)
    wr2 = s2['w'] / (s2['w'] + s2['l'] + 1)
    
    # Finish history
    fin_hist = models['method']['history']
    fh1 = fin_hist.get(f1_name, [])
    fh2 = fin_hist.get(f2_name, [])
    
    f1_ko_rate = sum(1 for h in fh1 if h.get('method') == 'KO/TKO') / len(fh1) if fh1 else 0.33
    f1_sub_rate = sum(1 for h in fh1 if h.get('method') == 'SUB') / len(fh1) if fh1 else 0.20
    f2_ko_rate = sum(1 for h in fh2 if h.get('method') == 'KO/TKO') / len(fh2) if fh2 else 0.33
    f2_sub_rate = sum(1 for h in fh2 if h.get('method') == 'SUB') / len(fh2) if fh2 else 0.20
    
    # Round history
    rnd_hist = models['round']['history']
    rh1 = rnd_hist.get(f1_name, [])
    rh2 = rnd_hist.get(f2_name, [])
    
    f1_r1_rate = sum(1 for h in rh1 if h.get('round') == 'R1') / len(rh1) if rh1 else 0.15
    f2_r1_rate = sum(1 for h in rh2 if h.get('round') == 'R1') / len(rh2) if rh2 else 0.15
    
    # ========== WINNER PREDICTION ==========
    winner_features = np.array([[
        1 / f1_odds,  # ip
        1/f1_odds - 1/f2_odds,  # ipd
        wr1 - wr2,  # wr
        s1['SlpM'] - s2['SlpM'],  # slpm
        s1['Str_Def'] - s2['Str_Def'],  # sdef
        s1['TD_Def'] - s2['TD_Def'],  # tdef
        w1 - w2,  # rwdiff
        0,  # sdiff
    ]])
    winner_s = models['winner']['scaler'].transform(winner_features)
    f1_win_prob = models['winner']['model'].predict_proba(winner_s)[0, 1]
    
    # ========== FINISH PREDICTION ==========
    finish_features = np.array([[
        f1_odds, f2_odds, f1_odds - f2_odds, 1/f1_odds,
        0.5, 0.5, 1.0, 0,  # finish rates (default)
        0.5, 0.5, 1.0,  # been finished rates
        len(h1), len(h2), len(h1) - len(h2), len(h1) + len(h2),
        s1['SlpM'] + s2['SlpM'], s1['SApM'] + s2['SApM'], (s1['Str_Def'] + s2['Str_Def'])/2,
        s1['Sub_Avg'] + s2['Sub_Avg'],
        s1['TD_Avg'] + s2['TD_Avg'], (s1['TD_Def'] + s2['TD_Def'])/2,
        num_rounds, 0,  # is_title_fight
    ]])
    finish_s = models['finish']['scaler'].transform(finish_features)
    finish_prob = models['finish']['model'].predict_proba(finish_s)[0, 1]
    
    # ========== ROUND PREDICTION ==========
    round_features = np.array([[
        f1_odds, f2_odds, f1_odds - f2_odds, 1/f1_odds,
        f1_r1_rate, f2_r1_rate, f1_r1_rate + f2_r1_rate,
        0.1, 0.1, 0.2,  # r2 rates
        0.05, 0.05, 0.1,  # r3 rates
        0.5, 0.5, 1.0,  # dec rates
        0.5, 0.5, 1.0,  # finish rates
        0.25, 0.25, 0.5,  # early finish rates
        len(h1), len(h2), len(h1) + len(h2),
        s1['SlpM'] + s2['SlpM'], s1['SApM'] + s2['SApM'], (s1['Str_Def'] + s2['Str_Def'])/2,
        s1['Sub_Avg'] + s2['Sub_Avg'],
        num_rounds, 0,
    ]])
    round_s = models['round']['scaler'].transform(round_features)
    round_proba = models['round']['model'].predict_proba(round_s)[0]
    round_classes = models['round']['encoder'].classes_
    
    # ========== PROP PREDICTIONS ==========
    prop_features = np.array([[
        1/f1_odds, 1/f1_odds - 1/f2_odds, wr1 - wr2,
        s1['SlpM'] - s2['SlpM'], s1['Str_Def'] - s2['Str_Def'], s1['TD_Def'] - s2['TD_Def'],
        w1 - w2, 0,
        f1_ko_rate, f2_ko_rate, f1_sub_rate, f2_sub_rate,
        f1_ko_rate + f2_ko_rate, f1_sub_rate + f2_sub_rate,
        s1['Sub_Avg'] + s2['Sub_Avg'], s1['SlpM'] + s2['SlpM'],
        num_rounds,
    ]])
    prop_s = models['props']['scaler'].transform(prop_features)
    
    prop_probs = {}
    for prop, model in models['props']['models'].items():
        prop_probs[prop] = model.predict_proba(prop_s)[0, 1]
    
    # ========== COMPILE RESULTS ==========
    results = {
        'f1_name': f1_name,
        'f2_name': f2_name,
        'f1_odds': f1_odds,
        'f2_odds': f2_odds,
        'f1_data_count': len(h1),
        'f2_data_count': len(h2),
        
        # Winner
        'f1_win': f1_win_prob,
        'f2_win': 1 - f1_win_prob,
        
        # Finish/Decision
        'finish': finish_prob,
        'decision': 1 - finish_prob,
        
        # Rounds
        'r1': round_proba[list(round_classes).index('R1')] if 'R1' in round_classes else 0,
        'r2': round_proba[list(round_classes).index('R2')] if 'R2' in round_classes else 0,
        'r3': round_proba[list(round_classes).index('R3')] if 'R3' in round_classes else 0,
        
        # Winner by method
        'f1_ko': prop_probs['f1_ko'],
        'f1_sub': prop_probs['f1_sub'],
        'f1_dec': prop_probs['f1_dec'],
        'f2_ko': prop_probs['f2_ko'],
        'f2_sub': prop_probs['f2_sub'],
        'f2_dec': prop_probs['f2_dec'],
    }
    
    return results


def print_prediction(pred):
    """Pretty print prediction"""
    print("\n" + "="*60)
    print(f"{pred['f1_name']} vs {pred['f2_name']}")
    print(f"Odds: {pred['f1_odds']} vs {pred['f2_odds']}")
    print(f"Data: {pred['f1_data_count']} fights vs {pred['f2_data_count']} fights")
    print("="*60)
    
    print("\n📊 WINNER")
    f1_pick = "→" if pred['f1_win'] > 0.5 else " "
    f2_pick = "→" if pred['f2_win'] > 0.5 else " "
    print(f"  {f1_pick} {pred['f1_name']}: {pred['f1_win']*100:.1f}%")
    print(f"  {f2_pick} {pred['f2_name']}: {pred['f2_win']*100:.1f}%")
    
    print("\n🥊 METHOD")
    print(f"  Finish: {pred['finish']*100:.1f}%")
    print(f"  Decision: {pred['decision']*100:.1f}%")
    
    print("\n⏱️ ROUND")
    print(f"  R1: {pred['r1']*100:.1f}%")
    print(f"  R2: {pred['r2']*100:.1f}%")
    print(f"  R3: {pred['r3']*100:.1f}%")
    
    print("\n🎯 WINNER + METHOD")
    props = [
        (pred['f1_ko'], f"{pred['f1_name']} by KO/TKO"),
        (pred['f1_sub'], f"{pred['f1_name']} by SUB"),
        (pred['f1_dec'], f"{pred['f1_name']} by DEC"),
        (pred['f2_ko'], f"{pred['f2_name']} by KO/TKO"),
        (pred['f2_sub'], f"{pred['f2_name']} by SUB"),
        (pred['f2_dec'], f"{pred['f2_name']} by DEC"),
    ]
    props.sort(key=lambda x: -x[0])
    
    for prob, desc in props[:3]:
        print(f"  {desc}: {prob*100:.1f}%")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("="*60)
    print("GOLD PROP PREDICTIONS")
    print("="*60)
    
    # Check models exist
    if not os.path.exists('models/prop_models.pkl'):
        print("Models not found. Run train scripts first.")
        exit(1)
    
    # Load models
    print("\nLoading models...")
    models = load_all_models()
    print("Models loaded!")
    
    # Example predictions
    fights = [
        ("Islam Makhachev", "Arman Tsarukyan", 1.38, 3.15, 5),
        ("Merab Dvalishvili", "Umar Nurmagomedov", 2.00, 1.83, 5),
        ("Jiri Prochazka", "Jamahal Hill", 1.74, 2.15, 5),
    ]
    
    for f1, f2, o1, o2, rounds in fights:
        pred = predict_fight(models, f1, f2, o1, o2, rounds)
        print_prediction(pred)


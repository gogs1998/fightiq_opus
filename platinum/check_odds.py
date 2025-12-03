"""Check odds format and favorite accuracy"""
import pandas as pd
import numpy as np

df = pd.read_csv('../../UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])

print('='*60)
print('ODDS ANALYSIS')
print('='*60)

print('\nSample odds:')
print(df[['f_1_odds', 'f_2_odds']].head(10))

print(f'\nOdds range: {df["f_1_odds"].min():.2f} to {df["f_1_odds"].max():.2f}')
print(f'Missing f_1_odds: {df["f_1_odds"].isna().sum()}')
print(f'Missing f_2_odds: {df["f_2_odds"].isna().sum()}')

# Filter 2020-2025 with valid odds
mask = (df['event_date'].dt.year >= 2020) & (df['f_1_odds'].notna()) & (df['f_2_odds'].notna())
recent = df[mask].copy()

print(f'\nFights 2020-2025 with odds: {len(recent)}')

# Target
if 'winner_encoded' not in recent.columns:
    recent['winner_encoded'] = (recent['winner'] == 'Fighter 1').astype(int)

# Different ways to compute favorite
print('\n--- Favorite Computation ---')

# Method 1: Lower American odds = favorite (for negative/positive American)
# American: -200 < -100 < +100 < +200
recent['fav_f1_v1'] = recent['f_1_odds'] < recent['f_2_odds']

# Method 2: If odds look like decimal (>1), higher = underdog
# Decimal: 1.5 = favorite, 2.5 = underdog
if recent['f_1_odds'].min() > 0:  # Probably decimal
    recent['fav_f1_v2'] = recent['f_1_odds'] < recent['f_2_odds']
else:  # American
    # In American, more negative = bigger favorite
    recent['fav_f1_v2'] = recent['f_1_odds'] < recent['f_2_odds']

acc_v1 = (recent['fav_f1_v1'].astype(int) == recent['winner_encoded']).mean()
print(f'Method 1 (lower odds = favorite): {acc_v1*100:.1f}%')

# Per year
print('\n--- Per Year ---')
for year in [2020, 2021, 2022, 2023, 2024, 2025]:
    year_df = recent[recent['event_date'].dt.year == year]
    if len(year_df) > 0:
        fav = (year_df['fav_f1_v1'].astype(int) == year_df['winner_encoded']).mean()
        print(f'{year}: {fav*100:.1f}% (N={len(year_df)})')

# Check if 2025 odds are weird
print('\n--- 2025 Odds Sample ---')
y2025 = recent[recent['event_date'].dt.year == 2025]
print(y2025[['event_date', 'f_1_odds', 'f_2_odds', 'winner']].head(10))


"""Explore the UFC_full_data_golden.csv dataset"""
import pandas as pd
import numpy as np

df = pd.read_csv('../../UFC_full_data_golden.csv')

print('='*70)
print('GOLDEN DATA STRUCTURE')
print('='*70)
print(f'Columns: {len(df.columns)}')
print(f'Rows: {len(df)}')

# Check date column
date_cols = [c for c in df.columns if 'date' in c.lower()]
print(f'\nDate columns: {date_cols}')

if 'event_date' in df.columns:
    print(f'Date range: {df["event_date"].min()} to {df["event_date"].max()}')
elif 'date' in df.columns:
    print(f'Date range: {df["date"].min()} to {df["date"].max()}')

# Check for winner column
winner_cols = [c for c in df.columns if 'winner' in c.lower()]
print(f'\nWinner columns: {winner_cols}')

# Check feature types by prefix
print('\n' + '='*70)
print('FEATURE TYPES BY PREFIX')
print('='*70)
prefixes = {}
for c in df.columns:
    parts = c.split('_')
    if len(parts) >= 2:
        prefix = parts[0]
        prefixes[prefix] = prefixes.get(prefix, 0) + 1

for p, count in sorted(prefixes.items(), key=lambda x: -x[1])[:30]:
    print(f'  {p}: {count} columns')

# Check for odds
print('\n' + '='*70)
print('ODDS COLUMNS')
print('='*70)
odds_cols = [c for c in df.columns if 'odds' in c.lower() or 'implied' in c.lower()]
print(f'Found {len(odds_cols)} odds-related columns:')
for c in odds_cols[:15]:
    print(f'  {c}')

# Sample of rolling feature names
print('\n' + '='*70)
print('SAMPLE ROLLING FEATURES')
print('='*70)
rolling_features = [c for c in df.columns if any(f'_{w}_f_' in c for w in ['3', '5', '10', '15'])]
print(f'Found {len(rolling_features)} rolling features')
sample_bases = set()
for c in rolling_features[:100]:
    parts = c.split('_')
    if len(parts) >= 3:
        base = parts[0]
        sample_bases.add(base)
print(f'Base feature types: {sorted(sample_bases)[:20]}')

# Check for leakage - do stats change over time for a fighter?
print('\n' + '='*70)
print('LEAKAGE CHECK: Jon Jones stats over time')
print('='*70)

# Find fighter name columns
name_cols = [c for c in df.columns if 'fighter' in c.lower() and 'name' in c.lower()]
print(f'Fighter name columns: {name_cols}')

# Try to find Jon Jones
if 'f_1_fighter' in df.columns:
    jones = df[df['f_1_fighter'].str.contains('Jones', case=False, na=False)]
    print(f'\nJon Jones fights (as f_1): {len(jones)}')
    if len(jones) > 0:
        # Check a rolling stat
        stat_cols = [c for c in df.columns if c.startswith('sig_str_acc_5_f_1')]
        if stat_cols:
            print(f'\nChecking: {stat_cols[0]}')
            for idx, row in jones.head(10).iterrows():
                date = row.get('event_date', row.get('date', 'N/A'))
                val = row[stat_cols[0]]
                print(f'  {date}: {val}')


"""
Deep leakage check on UFC_full_data_golden.csv
We need to verify that rolling stats actually change over time for a fighter
"""
import pandas as pd
import numpy as np

df = pd.read_csv('../../UFC_full_data_golden.csv')
df['event_date'] = pd.to_datetime(df['event_date'])

print('='*70)
print('DEEP LEAKAGE CHECK: GOLDEN DATA')
print('='*70)

# First, let's look at target/result columns that might be leaking
print('\n1. CHECKING FOR RESULT-RELATED COLUMNS')
print('-'*70)
suspicious = []
for c in df.columns:
    lower = c.lower()
    if any(x in lower for x in ['winner', 'result', 'outcome', 'win', 'loss', 'method', 'round', 'time', 'finish']):
        suspicious.append(c)

print(f'Suspicious columns ({len(suspicious)}):')
for c in suspicious[:30]:
    print(f'  {c}')

# Check if "finish" columns include the current fight result
print('\n2. CHECKING FINISH COLUMNS')
print('-'*70)
finish_cols = [c for c in df.columns if c.startswith('finish_')]
print(f'Finish columns: {finish_cols[:10]}')

# Look for a fighter and check their stats over time
print('\n3. FIGHTER STATS OVER TIME')
print('-'*70)

# Find Jon Jones fights
# First need to identify fighter columns
name_cols = [c for c in df.columns if 'name' in c.lower() and 'fighter' in c.lower()]
print(f'Name columns: {name_cols}')

# Try to find by checking for 'Jon' in first name
if 'f_1_fighter_f_name' in df.columns:
    jones_f1 = df[df['f_1_fighter_f_name'].str.contains('Jon', case=False, na=False) & 
                  df['f_1_fighter_l_name'].str.contains('Jones', case=False, na=False)]
    print(f'\nJon Jones fights as Fighter 1: {len(jones_f1)}')
    
    if len(jones_f1) > 3:
        # Check wins_5 (rolling wins over last 5 fights)
        stat_col = 'wins_5_f_1' if 'wins_5_f_1' in df.columns else None
        if stat_col:
            print(f'\nChecking {stat_col} over time:')
            for idx, row in jones_f1.sort_values('event_date').head(10).iterrows():
                date = row['event_date']
                val = row[stat_col]
                opponent = f"{row.get('f_2_fighter_f_name', '')} {row.get('f_2_fighter_l_name', '')}"
                print(f'  {date.date()}: wins_5={val} vs {opponent}')

# Check if all values are the same (static = leakage)
print('\n4. CHECKING IF ROLLING STATS ARE TRULY ROLLING')
print('-'*70)

# Pick a few rolling stat columns
test_cols = ['wins_5_f_1', 'wins_10_f_1', 'streak_5_f_1', 'slpm_5_f_1', 'td_acc_5_f_1']
for c in test_cols:
    if c in df.columns:
        unique_vals = df[c].nunique()
        print(f'{c}: {unique_vals} unique values')

# For a specific fighter, are their stats constant or changing?
print('\n5. SPECIFIC FIGHTER ANALYSIS')
print('-'*70)

# Find Conor McGregor
mcgregor = df[(df['f_1_fighter_f_name'].str.contains('Conor', case=False, na=False)) | 
              (df['f_2_fighter_f_name'].str.contains('Conor', case=False, na=False))]
print(f'Conor McGregor fights: {len(mcgregor)}')

if len(mcgregor) > 0:
    print('\nMcGregor stats over time:')
    for idx, row in mcgregor.sort_values('event_date').iterrows():
        date = row['event_date']
        # Determine if he's f_1 or f_2
        if 'Conor' in str(row.get('f_1_fighter_f_name', '')):
            wins5 = row.get('wins_5_f_1', 'N/A')
            slpm5 = row.get('slpm_5_f_1', 'N/A')
            suffix = 'f_1'
        else:
            wins5 = row.get('wins_5_f_2', 'N/A')
            slpm5 = row.get('slpm_5_f_2', 'N/A')
            suffix = 'f_2'
        winner = row.get('winner', 'N/A')
        print(f'  {date.date()}: wins_5={wins5:.1f}, slpm_5={slpm5:.2f}, winner={winner}')

# Check correlation with target
print('\n6. FEATURE CORRELATION WITH TARGET')
print('-'*70)
target = 'winner_encoded'
if target not in df.columns:
    df['winner_encoded'] = (df['winner'] == 'Fighter 1').astype(int)

# Find highest correlated features
correlations = []
for c in df.columns:
    if pd.api.types.is_numeric_dtype(df[c]) and c != target and df[c].std() > 0:
        corr = df[c].corr(df[target])
        if not np.isnan(corr):
            correlations.append((c, abs(corr)))

correlations.sort(key=lambda x: -x[1])
print('Top 20 correlated features:')
for c, corr in correlations[:20]:
    print(f'  {c}: {corr:.3f}')


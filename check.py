import pandas as pd
df = pd.read_csv('data/Resume.csv')
print('Shape:', df.shape)
print('Columns:', df.columns.tolist())
print('\nDecisions:', df['Decision'].value_counts().to_string())
print('\nRoles:', df['Role'].value_counts().to_string())

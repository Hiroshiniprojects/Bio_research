"""S0: build data/kromp_meta.csv from the public Kromp et al. Gardner annotation files.
Expects the figshare archive unpacked to data/kromp/ (Images/, Gardner_train_silver.csv, Gardner_test_gold_onlyGardnerScores.csv)."""
import os, pandas as pd
D = os.environ.get('BFN_DATA', 'data').rstrip('/') + '/'
tr = pd.read_csv(D + 'kromp/Gardner_train_silver.csv', sep=';').rename(columns={'EXP_silver': 'EXP', 'ICM_silver': 'ICM', 'TE_silver': 'TE'})
te = pd.read_csv(D + 'kromp/Gardner_test_gold_onlyGardnerScores.csv', sep=';', encoding='utf-8-sig').rename(columns={'EXP_gold': 'EXP', 'ICM_gold': 'ICM', 'TE_gold': 'TE'})
te = te[['Image', 'EXP', 'ICM', 'TE']]
tr['split'] = 'train'; te['split'] = 'test'
d = pd.concat([tr, te], ignore_index=True)
d['pid'] = d.Image.str.split('_').str[0].astype(int)
d['path'] = D + 'kromp/Images/' + d.Image
d['source'] = 'kromp'
d.to_csv(D + 'kromp_meta.csv', index=False)
print(len(d), d.split.value_counts().to_dict())

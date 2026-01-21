"""Check predictions for all hour levels."""
import pandas as pd
import pickle
import sys
sys.path.insert(0, '/Users/rishidave/Documents/Marginal-Utility-Time-Allocator/muta')
from muta.ml.features import FeatureEngineer

with open('data/models/model.pkl', 'rb') as f:
    model = pickle.load(f)

df = pd.read_csv('data/raw/synthetic_training.csv')
engineer = FeatureEngineer()

print('Week 10, School - Predictions vs Ground Truth:')
print('='*70)
print('Hours  | Ground Truth  | Predicted     | Error')
print('-'*70)

for hours in [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]:
    # Get ground truth
    mask = (df['week_number'] == 10) & (df['category'] == 'School') & (df['hours'] == hours)
    gt_utility = df[mask]['utility'].values[0]

    # Predict
    features = engineer.extract_features(df, 'School', hours, 10)
    features_df = pd.DataFrame([features])
    pred_utility = model.predict(features_df)[0]

    error = abs(pred_utility - gt_utility)
    print(f'{hours:<6} | {gt_utility:>13.2f} | {pred_utility:>13.2f} | {error:>10.2f}')

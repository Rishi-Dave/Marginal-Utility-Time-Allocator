"""Debug marginal utility predictions."""

import pickle
import pandas as pd
import sys
sys.path.insert(0, '/Users/rishidave/Documents/Marginal-Utility-Time-Allocator/muta')

from muta.ml.features import FeatureEngineer
from muta.services.optimizer import predict_marginal_utilities

# Load data and model
df = pd.read_csv("data/raw/synthetic_training.csv")
with open("data/models/model.pkl", "rb") as f:
    model = pickle.load(f)

feature_engineer = FeatureEngineer()

week_number = 10
category = 'School'

print("="*70)
print("MANUAL STEP-BY-STEP MARGINAL UTILITY CALCULATION")
print("="*70)

utilities = []
marginal_utils = []

# Calculate utilities for hours 0 to 10 manually
for hours in range(0, 11):
    features = feature_engineer.extract_features(df, category, hours, week_number)
    features_df = pd.DataFrame([features])
    utility = model.predict(features_df)[0]
    utilities.append(utility)

    if hours > 0:
        mu = utility - utilities[hours-1]
        marginal_utils.append(mu)

    print(f"Hours {hours:2d}: Utility = {utility:7.2f}", end="")
    if hours > 0:
        print(f"  |  MU({hours-1}→{hours}) = {mu:7.2f}")
    else:
        print()

print("\n" + "="*70)
print("USING predict_marginal_utilities FUNCTION")
print("="*70)

mu_list_function = predict_marginal_utilities(
    model, feature_engineer, df, category, week_number, max_hours=10
)

print(f"\nFirst 10 MU values from function:")
for i, mu in enumerate(mu_list_function):
    print(f"  MU({i}→{i+1}) = {mu:7.2f}")

print("\n" + "="*70)
print("COMPARISON")
print("="*70)
print("Do they match?")
for i in range(len(marginal_utils)):
    manual = marginal_utils[i]
    func = mu_list_function[i]
    diff = abs(manual - func)
    match = "✓" if diff < 0.01 else "✗"
    print(f"  {match} MU({i}→{i+1}): Manual = {manual:7.2f}, Function = {func:7.2f}, Diff = {diff:.4f}")

# Check if MU is decreasing smoothly
print("\n" + "="*70)
print("IS MARGINAL UTILITY DECREASING SMOOTHLY?")
print("="*70)

decreasing = True
for i in range(1, len(marginal_utils)):
    if marginal_utils[i] > marginal_utils[i-1] + 2:  # Allow small noise
        print(f"  ✗ MU increased at hour {i}: {marginal_utils[i-1]:.2f} → {marginal_utils[i]:.2f}")
        decreasing = False

if decreasing:
    print("  ✓ MU is generally decreasing (diminishing returns)")
else:
    print("  ✗ MU is NOT decreasing smoothly - there's a problem!")

# Check ground truth
print("\n" + "="*70)
print("GROUND TRUTH CHECK")
print("="*70)

gt_data = df[(df['week_number'] == week_number) & (df['category'] == category)].sort_values('hours')
print("\nGround truth utilities from synthetic data:")
for _, row in gt_data.head(11).iterrows():
    print(f"  Hours {int(row['hours']):2d}: Utility = {row['utility']:7.2f}")

print("\n" + "="*70)
print("PREDICTIONS vs GROUND TRUTH")
print("="*70)
for i, (_, row) in enumerate(gt_data.head(11).iterrows()):
    pred = utilities[i] if i < len(utilities) else 0
    actual = row['utility']
    diff = abs(pred - actual)
    print(f"  Hours {int(row['hours']):2d}: Predicted = {pred:7.2f}, Actual = {actual:7.2f}, Diff = {diff:7.2f}")

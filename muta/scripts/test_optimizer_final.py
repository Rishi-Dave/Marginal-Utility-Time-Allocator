"""Test the complete optimizer."""
import pickle
import pandas as pd
import sys
sys.path.insert(0, '.')
from muta.ml.features import FeatureEngineer
from muta.services.optimizer import GreedyOptimizer, predict_marginal_utilities

# Load
df = pd.read_csv('data/raw/synthetic_training.csv')
with open('data/models/model.pkl', 'rb') as f:
    model = pickle.load(f)

engineer = FeatureEngineer()
week_number = 10

# Get marginal utilities
marginal_utilities = {}
for category in engineer.categories:
    mu_list = predict_marginal_utilities(model, engineer, df, category, week_number)
    marginal_utilities[category] = mu_list

# Optimize
optimizer = GreedyOptimizer(engineer.categories)
allocation = optimizer.optimize(
    marginal_utilities,
    total_hours=100,
    min_hours={'Fitness': 5, 'Personal/Errands': 5},
    max_hours=40
)

print('Optimal Allocation for Week 10:')
print('='*50)
total = 0
for cat, hours in allocation.items():
    total += hours
    print(f'{cat:25s}: {hours:3d} hours')
print('='*50)
print(f'Total                    : {total:3d} hours')
print(f'Remaining: {100 - total} hours')

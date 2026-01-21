import pandas as pd
import numpy as np
from typing import List, Dict

class FeatureEngineer:
    """Feature Engineer for MUTA Project."""
    def __init__(self):
        self.categories = [
            'School', 'Research', 'Interview Prep',
            'Personal Projects', 'Fitness', 'Personal/Errands'
        ]

    def extract_features(self, df: pd.DataFrame, category: str, hours: float, 
    week_number: int) -> Dict[str, float]:
        """Extract features for the given category, hours, and week number."""
        week_data = df[(df['week_number'] == week_number)].iloc[0]
        features = {}

        #1. Temporal features
        features['week_of_year'] = week_data['week_number']
        features['week_of_semester'] = week_data['week_of_semester']
        features['is_midterm_week'] = week_data['is_midterm_week']
        features['is_finals_week'] = week_data['is_finals_week']
        features['is_holiday_week'] = week_data['is_holiday_week']

        #2. Task Features (synthetic data)
        cat_data = df[(df['category'] == category) & (df['week_number'] == week_number)].iloc[0]
        features['tasks_total'] = cat_data['tasks_total']
        features['tasks_high_priority'] = cat_data['tasks_high_priority']
        features['avg_priority'] = cat_data['avg_priority']

        #3. Historial Features
        if week_number > 1:
            last_week = df[(df['week_number'] == week_number - 1) & (df['category'] == category)]
            if not last_week.empty:
                features['hours_last_week'] = last_week['hours'].mean()
                features['utility_last_week'] = last_week['utility'].mean()
        else:
            features['hours_last_week'] = 0
            features['utility_last_week'] = 0
        #4. 4-week rolling averages
        if week_number > 4:
            recent = df[(df['week_number'] > week_number - 5) &
                        (df['week_number'] < week_number) &
                        (df['category'] == category)]
            if not recent.empty:
                features['hours_rolling_avg_4wk'] = recent['hours'].mean()
                features['utility_rolling_avg_4wk'] = recent['utility'].mean()
            else:
                # Week > 4 but no data found, use 0
                features['hours_rolling_avg_4wk'] = 0
                features['utility_rolling_avg_4wk'] = 0
        else:
            features['hours_rolling_avg_4wk'] = 0
            features['utility_rolling_avg_4wk'] = 0

        #5. Hour-based features
        features['hours'] = hours
        features['hours_squared'] = hours**2
        features['log_hours'] = np.log(hours + 1)
        features['hours_x_tasks'] = hours * features['tasks_total']

        #6. Category one-hot encoding
        for cat in self.categories:
            # Replace spaces with underscores to match training data
            cat_clean = cat.replace(' ', '_')
            features[f'category_{cat_clean}'] = 1 if cat == category else 0
        return features

    def create_training_data(self, df: pd.DataFrame) -> tuple:
        """Create complete feature matrix and target vector"""

        X = []
        y = []

        for _, row in df.iterrows():
            features = self.extract_features(
                df, row['category'], row['hours'], row['week_number']
            )
            X.append(features)
            y.append(row['utility'])

        X_df = pd.DataFrame(X)
        y_arr = np.array(y)
        return X_df, y_arr
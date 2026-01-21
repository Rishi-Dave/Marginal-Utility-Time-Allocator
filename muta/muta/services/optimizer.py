"""Optimizer algorithm for time allocation."""
import numpy as np
import pandas as pd
from typing import Dict, List

class GreedyOptimizer:
    """Greedy optimizer for time allocation."""
    def __init__(self, categories: List[str]):
        self.categories = categories

    def optimize(self,
        marginal_utilities: Dict[str, float],
        total_hours: int = 100,
        min_hours: Dict[str, int] = None,
        max_hours: int = 40
    ) -> Dict[str, int]:
        """
        Allocate hours using greedy algorithm.

        Args:
            marginal_utilities: Dict mapping category to list of MU values
            total_hours: Total hours to allocate
            min_hours: Minimum hours per category
            max_hours: Maximum hours per category

        Returns:
            Dict mapping category to allocated hours
        """

        if min_hours is None:
            min_hours = {}

        allocation = {cat : min_hours.get(cat, 0) for cat in self.categories}
        hours_remaining = total_hours - sum(allocation.values())

        while hours_remaining > 0:
            best_cat = None
            best_mu = -float('inf')

            for cat in self.categories:
                current_hours = int(allocation[cat])

                if current_hours >= max_hours:
                    continue

                # Get marginal utility for current hours
                mu = marginal_utilities[cat][current_hours]

                # Check if marginal utility is better than the best so far
                if mu > best_mu:
                    best_mu = mu
                    best_cat = cat

            if best_cat is None or best_mu <= 0:
                break

            allocation[best_cat] += 1
            hours_remaining -= 1

        return allocation

def predict_marginal_utilities(
    model,
    feature_engineer,
    df,
    category:str,
    week_number: int,
    max_hours: int = 40
) -> List[float]:
    """Predict marginal utilities for a categories up to
    max_hours for a given week.

    Args:
        model: Trained LightGBM model
        feature_engineer: FeatureEngineer instance
        df: DataFrame containing training data
        category: Category to predict marginal utilities for
        week_number: Week number to predict marginal utilities for
        max_hours: Maximum hours to predict marginal utilities for

    Returns:
        List of marginal utilities for the category up to max_hours
    """
    marginal_utilities = []

    # Compute marginal utility for each hour: MU(h→h+1) = U(h+1) - U(h)
    for hours in range(max_hours):
        # Extract features for current hours and next hour
        features = feature_engineer.extract_features(df, category, hours, week_number)
        features_next = feature_engineer.extract_features(df, category, hours + 1, week_number)

        # Convert to DataFrames for model prediction
        features_df = pd.DataFrame([features])
        features_next_df = pd.DataFrame([features_next])

        # Predict utility at h and h+1 hours
        utility_pred = model.predict(features_df)[0]
        utility_pred_next = model.predict(features_next_df)[0]

        # Marginal utility = U(h+1) - U(h)
        mu = utility_pred_next - utility_pred
        marginal_utilities.append(mu)

    return marginal_utilities
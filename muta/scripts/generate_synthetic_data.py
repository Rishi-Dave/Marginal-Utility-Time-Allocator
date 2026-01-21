"""
Synthetic Data Generator for MUTA Project
Generates realistic time allocation data with known ground truth.
"""

from random import seed
from sre_parse import CATEGORIES
import numpy as np
import pandas as pd
from dataclasses import dataclass
from datetime import date, timedelta
from typing import List, Optional, Dict, Any
import argparse
import json
import os

CATEGORIES = [
    "School",
    "Research",
    "Interview Prep",
    "Personal Projects",
    "Fitness",
    "Personal/Errands"
]

UTILITY_PARAMS = {
    'School': {'alpha': 15, 'beta': 0.85, 'optimal': 25},
    'Research': {'alpha': 12, 'beta': 0.80, 'optimal': 15},
    'Interview Prep': {'alpha': 10, 'beta': 0.75, 'optimal': 10},
    'Personal Projects': {'alpha': 8, 'beta': 0.70, 'optimal': 12},
    'Fitness': {'alpha': 6, 'beta': 0.65, 'optimal': 6},
    'Personal/Errands': {'alpha': 5, 'beta': 0.60, 'optimal': 5}
}

@dataclass
class WeekContext:
    """Contextual information about a specific week."""
    week_start: date
    week_number: int
    week_of_semester: int
    is_midterm_week: bool
    is_finals_week: bool
    is_holiday_week: bool
    is_summer: bool
    workload_modifier: float

def generate_week_contexts(start_date: date, num_weeks: int) -> List[WeekContext]:
    """
    Generate contextual information for each week.

    Academic calendar:
    - Fall semester: Weeks 1-16
    - Winter break: Weeks 17-19
    - Spring semester: Weeks 20-35
    - Summer: Weeks 36-52
    """

    contexts = []

    for week_num in range(1, num_weeks + 1):
        week_start = start_date + timedelta(weeks=week_num - 1)

        if 1 <= week_num <= 16:
            semester = 'fall'
            week_of_semester = week_num
        elif 17 <= week_num <= 19:
            semester = 'winter_break'
            week_of_semester = 0
        elif 20 <= week_num <= 35:
            semester = 'spring'
            week_of_semester = week_num - 19
        else:
            semester = 'summer'
            week_of_semester = 0

        is_midterm = week_of_semester in [7,8]
        is_finals = week_of_semester in [15,16]
        is_holiday = semester in ['winter_break', 'summer'] 
        is_summer = semester == 'summer'

        if is_finals:
            workload = 1.5
        elif is_midterm:
            workload = 1.3
        elif is_holiday:
            workload = 0.6
        else:
            workload = np.random.normal(1.0, 0.1)
            workload = np.clip(workload, 0.8, 1.2)

        contexts.append(WeekContext(
            week_start=week_start,
            week_number=week_num,
            week_of_semester=week_of_semester,
            is_midterm_week=is_midterm,
            is_finals_week=is_finals,
            is_holiday_week=is_holiday,
            is_summer=is_summer,
            workload_modifier=workload
        ))

    return contexts

def ground_truth_utility(
    category: str,
    hours: float,
    context: WeekContext,
    noise_std: float = 0.5
) -> float:
    """
    Compute ground truth utility with three components:
    1. Base utility with diminishing returns: alpha * hours^beta
    2. Burnout penalty: if hours > optimal, apply quadratic penalty
    3. Context modifiers: finals week boosts School, etc.
    4. Noise: realistic variation
    """
    params = UTILITY_PARAMS[category]
    alpha = params['alpha']
    beta = params['beta']
    optimal = params['optimal']

    if hours == 0:
        base_utility = 0
    else:
        base_utility = alpha * (hours**beta)

    if hours > optimal:
        excess = hours - optimal
        burnout_penalty = 0.5 * (excess ** 1.5)
        base_utility -= burnout_penalty

    utility = base_utility

    if context.is_finals_week:
        if category == 'School':
            utility *= 1.3
        elif category == 'Interview Prep':
            utility *= 0.9
        else:
            utility *= 0.95

    if context.is_midterm_week and category == 'School':
        utility *= 1.15


    if context.is_holiday_week:
        if category == 'School':
            utility *= 0.9
        elif category == 'Personal Projects':
            utility *= 1.3
        elif category == 'Fitness':
            utility *= 1.2
    
    if context.is_summer:
        if category == 'Research':
            utility *= 1.2
        elif category == 'School':
            utility *= 0.3


    utility *= context.workload_modifier

    noise = np.random.normal(0, noise_std)
    utility += noise

    return max(0, utility)

def generate_tasks(category: str, context: WeekContext, ) -> Dict:
    """Generate realistic task counts and priorities."""
    base_rates = {
        'School': 4.0,
        'Research': 2.0,
        'Interview Prep': 3.0,
        'Personal Projects': 2.0,
        'Fitness': 5.0,
        'Personal/Errands': 3.0
    }

    rate = base_rates[category]

    if context.is_finals_week and category == 'School':
        rate*=2.0

    elif context.is_holiday_week and category == 'School':
        rate*=0.3

    num_tasks = np.random.poisson(rate)

    if num_tasks > 0:
        priorities = np.random.choice([1,2,3,4,5], size=num_tasks, replace=True, p=[0.1, 0.2, 0.4, 0.2, 0.1])

        avg_priority = np.mean(priorities)

        high_priority_count = np.sum(priorities >= 4)
    else:
        avg_priority = 0
        high_priority_count = 0

    return {
        'tasks_total': num_tasks,
        'avg_priority': avg_priority,
        'high_priority_count': high_priority_count
    }


class SyntheticDataGenerator:
    """Synthetic Data Generator for MUTA Project."""
    def __init__(self, start_date: date, num_weeks: int, seed: int = 42):
        self.start_date = start_date
        self.num_weeks = num_weeks
        self.seed = seed
        np.random.seed(self.seed)

        self.contexts = generate_week_contexts(start_date, num_weeks)

    def generate_data(self) -> List[Dict]:
        """Generate synthetic data for all weeks."""
        records = []
        for context in self.contexts:
            for category in CATEGORIES:
                tasks = generate_tasks(category, context)

                # Generate data for EVERY hour (0, 1, 2, 3, ..., 40) instead of just even hours
                for hours in range(0, 41):
                    utility = ground_truth_utility(category, hours, context)

                    record = {
                        'week_start': context.week_start,
                        'week_number': context.week_number,
                        'category': category,
                        'hours': hours,
                        'utility': utility,
                        'week_of_semester': context.week_of_semester,
                        'is_midterm_week': context.is_midterm_week,
                        'is_finals_week': context.is_finals_week,
                        'is_holiday_week': context.is_holiday_week,
                        'is_summer': context.is_summer,
                        'workload_modifier': context.workload_modifier,
                        'tasks_total': tasks['tasks_total'],
                        'tasks_high_priority': tasks['high_priority_count'],
                        'avg_priority': tasks['avg_priority']
                    }
                    records.append(record)

        df = pd.DataFrame(records)
        print(f"Generated {len(df)} training examples")
        print(f"  - {self.num_weeks} weeks × {len(CATEGORIES)} categories × 21 hour levels")

        return df

    def save(self, output_dir: str = "data/raw"):
        """Save generated data to CSV."""
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n" + "=" * 60)
        print("GENERATING TRAINING DATA...")
        print("=" * 60)

        train_df = self.generate_data()
        train_path = os.path.join(output_dir, "synthetic_training.csv")
        train_df.to_csv(train_path, index=False)
        print(f"Saved training data to {train_path}")

        metadata = {
            'start_date': self.start_date.isoformat(),
            'num_weeks': self.num_weeks,
            'seed': self.seed,
            'categories': CATEGORIES,
            'utility_params': UTILITY_PARAMS,
            'training_examples': len(train_df)
        }

        metadata_path = os.path.join(output_dir, "metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        print(f"Saved metadata to {metadata_path}")

def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic time allocation data"
    )
    parser.add_argument('--weeks', type=int, default=52)
    parser.add_argument('--start-date', type=str, default="2024-01-01")
    parser.add_argument('--output', type=str, default="data/raw")
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    start_date = date.fromisoformat(args.start_date)

    generator = SyntheticDataGenerator(
        start_date=start_date,
        num_weeks=args.weeks,
        seed=args.seed
    )

    generator.save(output_dir=args.output)

if __name__ == "__main__":
    main()
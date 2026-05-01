import random
import pandas as pd
from datetime import datetime, timedelta

def generate_transaction():
    return {
        "amount": round(random.uniform(10, 50000), 2),
        "hour": random.randint(0, 23),
        "is_night": random.choice([0, 1]),
        "is_international": random.choice([0, 1]),
        "velocity": random.randint(1, 20)
    }

def simulate_transactions(n=20):
    data = [generate_transaction() for _ in range(n)]
    return pd.DataFrame(data)

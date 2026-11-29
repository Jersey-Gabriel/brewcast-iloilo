"""BrewCast - coffee shop demand forecasting for Iloilo City.

The package holds every piece of logic that must be IDENTICAL between model
training and the web app (feature engineering, preprocessing, the model zoo,
inference and explanations). Keeping it in one place is what guarantees that the
app applies exactly the same transformations the model was trained with.
"""

__version__ = "1.0.0"

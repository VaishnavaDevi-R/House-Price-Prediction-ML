def create_features(df):
    df = df.copy()

    # Avoid division by zero
    df["area"] = df["area"].replace(0, 1)

    df["price_per_sqft"] = df["price"] / df["area"]
    df["total_rooms"] = df["bedrooms"] + df["bathrooms"]

    return df
from sklearn.model_selection import GroupShuffleSplit


def split_by_mix(data):
    """Keep each recipe on one side of the split, including at different ages."""
    data = data.drop_duplicates()
    features = data.drop(columns="Strength")
    recipes = features.groupby(list(features.columns.drop("Age")), sort=False).ngroup()
    strengths = data["Strength"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(splitter.split(features, groups=recipes))
    return features.iloc[train], features.iloc[test], strengths.iloc[train], strengths.iloc[test]

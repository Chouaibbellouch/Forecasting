from lightgbm import LGBMRegressor


def train_lgbm(X_train, y_train):
    
    model = LGBMRegressor(
        objective="poisson",
        metric="poisson",
        learning_rate=0.1,
        n_estimators=200,
        max_depth=4,
        num_leaves=31,
        colsample_bytree=0.8,
        subsample=0.8,
        n_jobs=-1,
        verbosity=-1,
        random_state=42,
    )

    model.fit(X_train, y_train)

    return model


def forecast_lgbm(model, X_test):
    return model.predict(X_test)

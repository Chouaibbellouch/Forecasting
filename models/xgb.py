from xgboost import XGBRegressor


def train_xgb(X_train, y_train):

    model = XGBRegressor(
        objective="count:poisson",
        eval_metric="poisson-nloglik",
        max_depth=3,
        learning_rate=0.05,
        n_estimators=300,
        colsample_bytree=0.8,
        subsample=0.6,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model


def forecast_xgb(model, X_test):
    return model.predict(X_test)
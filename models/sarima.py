from pmdarima import auto_arima

def train_sarima(y, X=None):
    model = auto_arima(
        y, exogenous=X,
        seasonal=True, m=7, d=1, D=1,
        start_p=0, start_q=0, max_p=3, max_q=3,
        start_P=0, max_P=2, max_Q=2,
        stepwise=True,
        information_criterion="aic",
        error_action="ignore",
        suppress_warnings=True,
        random_state=42
    )
    return model

def forecast_sarima(model, n_periods, X=None):
    return model.predict(n_periods=n_periods, exogenous=X)

from .arima_model import ARIMAForecaster, SARIMAForecaster
from .prophet_model import ProphetForecaster
from .ets_model import ETSForecaster
from .lstm_model import LSTMForecaster, GRUForecaster
from .tft_model import TFTForecaster
from .gbm_model import XGBoostForecaster, LightGBMForecaster

ALL_MODELS = [
    ARIMAForecaster,
    SARIMAForecaster,
    ProphetForecaster,
    ETSForecaster,
    LSTMForecaster,
    GRUForecaster,
    TFTForecaster,
    XGBoostForecaster,
    LightGBMForecaster,
]

MODEL_REGISTRY = {m.name: m for m in ALL_MODELS}

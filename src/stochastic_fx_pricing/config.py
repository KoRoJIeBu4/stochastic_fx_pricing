from pathlib import Path
from typing import Literal

from yaml import safe_load

from stochastic_fx_pricing.models import (
    MarketModelConfig,
    RangeAccrualContract,
    SimulationConfig,
)

current_file = Path(__file__).resolve()
config_path = current_file.parent.parent.parent / "configs" / "config.yaml"


def load_models(
    measure: Literal["P", "Q_RUB"] = "Q_RUB",
) -> dict[str, RangeAccrualContract | SimulationConfig | MarketModelConfig]:
    with open(config_path, "r", encoding="utf-8") as config_file:
        config = safe_load(config_file)

        range_accrual_contract = RangeAccrualContract.from_config(
            config=config,
        )

        simulation_config = SimulationConfig.from_config(
            config=config,
        )

        market_model_config = MarketModelConfig.from_config(
            config=config,
        )

        if measure == "Q_RUB":
            market_model_config = market_model_config.to_risk_neutral()
        elif measure != "P" or market_model_config.measure != "P":
            raise ValueError("В конфиге нет параметров для запрошенной меры")

        return {
            "range_accrual_contract": range_accrual_contract,
            "simulation_config": simulation_config,
            "market_model_config": market_model_config,
        }

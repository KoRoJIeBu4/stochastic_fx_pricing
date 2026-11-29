from datetime import datetime
from typing import Optional

import numpy as np

from stochastic_fx_pricing.config import load_models
from stochastic_fx_pricing.models import (
    MarketModelConfig,
    RangeAccrualContract,
    SimulationConfig,
    Trajectories,
)
from stochastic_fx_pricing.simulation import SDESimulation


class Pricer:
    def __init__(
        self,
        range_accrual_contract: Optional[RangeAccrualContract] = None,
        simulation_config: Optional[SimulationConfig] = None,
        market_model_config: Optional[MarketModelConfig] = None,
    ):
        if any(
            model is None
            for model in (
                range_accrual_contract,
                simulation_config,
                market_model_config,
            )
        ):
            models = load_models()
            if range_accrual_contract is None:
                range_accrual_contract = models["range_accrual_contract"]
            if simulation_config is None:
                simulation_config = models["simulation_config"]
            if market_model_config is None:
                market_model_config = models["market_model_config"]

        if market_model_config.measure != "Q_RUB":
            raise ValueError("Для прайсинга нужна рублевая риск-нейтральная мера")

        self.range_accrual_contract = range_accrual_contract
        self.simulation_config = simulation_config
        self.market_model_config = market_model_config

        self.simulation = SDESimulation(
            range_accrual_contract=self.range_accrual_contract,
            simulation_config=self.simulation_config,
            market_model_config=self.market_model_config,
        )

    def get_fair_price(
        self,
        trajectories: Optional[Trajectories] = None,
        n_paths: Optional[int] = None,
    ) -> float:
        return float(np.mean(self.get_discounted_payoffs(trajectories, n_paths)))

    def get_discounted_payoffs(
        self,
        trajectories: Optional[Trajectories] = None,
        n_paths: Optional[int] = None,
    ) -> np.ndarray:
        """
        Приведенная выплата по каждой траектории. Массив можно использовать
        для оценки дисперсии и автоматического подбора числа симуляций.
        """
        if trajectories is not None and n_paths is not None:
            raise ValueError("Передайте либо траектории, либо число симуляций")
        if n_paths is not None and n_paths <= 0:
            raise ValueError("Число траекторий должно быть положительным")
        if trajectories is None:
            trajectories = self.simulation.run(n_paths=n_paths)

        payout = self.get_payoffs(trajectories)
        discount_factor = self._calc_discont_factor(
            rub_rates=trajectories.rub_rates,
            timestamps=trajectories.timestamps,
        )

        return discount_factor * payout

    def get_payoffs(self, trajectories: Trajectories) -> np.ndarray:
        """
        Выплаты в конце контракта без дисконтирования.
        """
        if trajectories.measure != "Q_RUB":
            raise ValueError("Для прайсинга нужны траектории под мерой Q_RUB")
        contract = self.range_accrual_contract
        if (
            trajectories.timestamps[0] != contract.start_date
            or trajectories.timestamps[-1] != contract.end_date
        ):
            raise ValueError("Временная сетка должна соответствовать сроку контракта")

        fixing_points: tuple[datetime, ...] = self.simulation._setup_fixing_points()
        indecies = np.searchsorted(
            a=trajectories.timestamps,
            v=fixing_points,
        )
        if any(
            idx >= len(trajectories.timestamps) or trajectories.timestamps[idx] != date
            for idx, date in zip(indecies, fixing_points, strict=True)
        ):
            raise ValueError("В траекториях отсутствуют даты фиксации")

        if not np.all(np.isfinite(trajectories.fx_rates)) or np.any(
            trajectories.fx_rates <= 0
        ):
            raise ValueError("Некорректные значения валютного курса")
        if not np.all(np.isfinite(trajectories.rub_rates)) or np.any(
            trajectories.rub_rates < 0
        ):
            raise ValueError("Некорректные значения рублевой ставки")

        return self._calc_payout(
            indecies=indecies,
            fx_rates=trajectories.fx_rates,
        )

    def _calc_payout(
        self,
        indecies: np.ndarray,
        fx_rates: np.ndarray,
    ) -> np.ndarray:
        lower_bound = self.range_accrual_contract.lower_bound
        upper_bound = self.range_accrual_contract.upper_bound

        share = (
            (fx_rates[:, indecies] >= lower_bound)
            & (fx_rates[:, indecies] <= upper_bound)
        ).mean(axis=1)

        return share * self.range_accrual_contract.notional

    def _calc_discont_factor(
        self,
        rub_rates: np.ndarray,
        timestamps: tuple[datetime, ...],
    ) -> np.ndarray:
        seconds_in_year = 365 * 24 * 60 * 60

        dt = np.array(
            [
                (t_next - t_current).total_seconds() / seconds_in_year
                for t_next, t_current in zip(
                    timestamps[1:], timestamps[:-1], strict=False
                )
            ]
        )

        discount_factor = np.exp(-1 * np.sum(dt * rub_rates[:, :-1], axis=1))

        return discount_factor

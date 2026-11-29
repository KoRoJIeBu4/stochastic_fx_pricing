from datetime import datetime

import numpy as np
from scipy.stats import norm
from tqdm.auto import tqdm

from stochastic_fx_pricing.config import load_models
from stochastic_fx_pricing.models import (
    MarketModelConfig,
    RangeAccrualContract,
    SimulationConfig,
    Trajectories,
)
from stochastic_fx_pricing.plots import plot_pricing_report
from stochastic_fx_pricing.simulation import SDESimulation


class Pricer:
    def __init__(
        self,
        config_path: str | None = None,
        *,
        range_accrual_contract: RangeAccrualContract | None = None,
        simulation_config: SimulationConfig | None = None,
        market_model_config: MarketModelConfig | None = None,
    ):
        self.config_path = config_path

        if (
            range_accrual_contract is None
            or simulation_config is None
            or market_model_config is None
        ):
            if config_path is None:
                raise ValueError("Укажите путь к конфигу или все параметры модели")
            models = load_models(config_path)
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

    def get_fair_price(self, plot: bool = False) -> float:
        """
        Основная функция для прайсинга.
        Используется двухэтапный Монте-Карло для автоматического подбора числа симуляций
        """
        print("[1/2] Предварительная симуляция")
        print(f"Количество траекторий: {self.simulation_config.n_init_trajectories}")
        print(f"Доверительный уровень: {self.simulation_config.confidence_level:.1%}")
        print(f"Допустимая абсолютная ошибка: {self.simulation_config.delta_error}")

        init_discounted_payout, _, _ = self._simulate_discounted_payouts(
            n_trajectories=self.simulation_config.n_init_trajectories,
        )

        init_price = np.mean(init_discounted_payout)
        init_var = np.var(init_discounted_payout, ddof=1)

        delta_error = self.simulation_config.delta_error
        n_init = self.simulation_config.n_init_trajectories

        alpha = 1 - self.simulation_config.confidence_level
        z = norm.ppf(1 - alpha / 2)

        print(f"Предварительная оценка стоимости: {init_price:.6f}")
        print(f"Предварительная оценка дисперсии: {init_var:.6f}")

        n_required = int(np.ceil(z**2 * init_var / delta_error**2))

        if init_var == 0:
            print(
                "Предупреждение: предварительная оценка дисперсии "
                "равна нулю. Надёжно определить необходимое число "
                "траекторий невозможно."
            )
            print(f"Используем минимальное число траекторий: {n_init}")

        elif n_required < n_init:
            print(f"Расчётное число траекторий: {n_required}")
            print(f"Используем минимальное число траекторий: {n_init}")

        else:
            print(f"Расчётное число траекторий: {n_required}")

        n_trajectories = max(n_init, n_required)

        print("\n[2/2] Основная симуляция")
        print(f"Запрошенное число траекторий: {n_trajectories}")

        if n_trajectories > self.simulation_config.max_generated_trajectories:
            n_trajectories = self.simulation_config.max_generated_trajectories
            print(
                "Предупреждение: превышен лимит количества траекторий. "
                "Требуемая точность может быть не достигнута."
            )

        print(f"Итоговое число траекторий: {n_trajectories}")

        discounted_payout, plot_trajectories, payout_shares = (
            self._simulate_discounted_payouts(
                n_trajectories=n_trajectories,
                collect_plot=plot,
            )
        )

        fair_price = float(np.mean(discounted_payout))

        print("\nРезультаты прайсинга")
        print(f"Справедливая стоимость: {fair_price:.6f}")

        if plot:
            plot_pricing_report(
                trajectories=plot_trajectories,
                discounted_payouts=discounted_payout,
                payout_shares=payout_shares,
                fair_price=fair_price,
                contract=self.range_accrual_contract,
                config=self.simulation_config,
            )

        return fair_price

    def get_discounted_payoffs(
        self,
        trajectories: Trajectories | None = None,
        n_trajectories: int | None = None,
    ) -> np.ndarray:
        """
        Приведенные выплаты по заданному числу или готовым траекториям.
        """
        if trajectories is not None and n_trajectories is not None:
            raise ValueError("Передайте либо траектории, либо число симуляций")
        if n_trajectories is not None and n_trajectories <= 0:
            raise ValueError("Число траекторий должно быть положительным")
        if trajectories is None:
            if n_trajectories is None:
                raise ValueError("Укажите число траекторий")
            trajectories = self.simulation.run(n_trajectories=n_trajectories)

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

        fixing_rates = fx_rates[:, indecies]

        share = ((fixing_rates >= lower_bound) & (fixing_rates <= upper_bound)).mean(
            axis=1
        )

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

    def _simulate_discounted_payouts(
        self,
        n_trajectories: int,
        collect_plot: bool = False,
    ) -> tuple[np.ndarray, Trajectories | None, np.ndarray | None]:

        batch_size = self.simulation_config.batch_size
        discounted_payouts = np.empty(n_trajectories)

        plot_trajectories = None
        payout_shares = None

        rub_plot = []
        usd_plot = []
        fx_plot = []

        if collect_plot:
            n_plot = min(
                n_trajectories,
                self.simulation_config.max_plot_trajectories,
            )

            plot_rng = np.random.default_rng(self.simulation_config.seed)

            plot_indecies = np.sort(
                plot_rng.choice(
                    n_trajectories,
                    size=n_plot,
                    replace=False,
                )
            )

            payout_shares = np.empty(n_trajectories)

        for start in tqdm(range(0, n_trajectories, batch_size)):
            end = min(start + batch_size, n_trajectories)

            trajectories = self.simulation.run(
                n_trajectories=end - start,
            )

            payout = self.get_payoffs(trajectories)

            discount_factor = self._calc_discont_factor(
                rub_rates=trajectories.rub_rates,
                timestamps=trajectories.timestamps,
            )

            discounted_payouts[start:end] = payout * discount_factor

            if collect_plot:
                payout_shares[start:end] = payout / self.range_accrual_contract.notional

                batch_indecies = (
                    plot_indecies[(plot_indecies >= start) & (plot_indecies < end)]
                    - start
                )

                rub_plot.append(trajectories.rub_rates[batch_indecies])

                usd_plot.append(trajectories.usd_rates[batch_indecies])

                fx_plot.append(trajectories.fx_rates[batch_indecies])

                timestamps = trajectories.timestamps

            del trajectories

        if collect_plot:
            plot_trajectories = Trajectories(
                timestamps=timestamps,
                rub_rates=np.concatenate(rub_plot, axis=0),
                usd_rates=np.concatenate(usd_plot, axis=0),
                fx_rates=np.concatenate(fx_plot, axis=0),
                measure=self.market_model_config.measure,
            )

        return discounted_payouts, plot_trajectories, payout_shares

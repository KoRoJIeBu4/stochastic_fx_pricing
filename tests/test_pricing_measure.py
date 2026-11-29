import unittest
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
from scipy.stats import norm

from stochastic_fx_pricing.config import load_models
from stochastic_fx_pricing.models import Trajectories
from stochastic_fx_pricing.pricer import Pricer
from stochastic_fx_pricing.simulation import SDESimulation


class PricingMeasureTest(unittest.TestCase):
    def setUp(self):
        config_path = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
        models = load_models(config_path)
        self.contract = replace(
            models["range_accrual_contract"], lower_bound=70.0, upper_bound=80.0
        )
        self.cfg = replace(models["simulation_config"], seed=42, step=timedelta(days=1))
        self.model = models["market_model_config"]
        self.physical_model = load_models(config_path, measure="P")[
            "market_model_config"
        ]

    def get_pricer(self, contract=None, model=None):
        return Pricer(
            range_accrual_contract=contract or self.contract,
            simulation_config=self.cfg,
            market_model_config=model or self.model,
        )

    def test_measure_change(self):
        model_q = self.physical_model.to_risk_neutral()
        self.assertEqual(self.physical_model.measure, "P")
        self.assertEqual(model_q.measure, "Q_RUB")
        self.assertEqual(model_q.fx.lmbda, 0)
        self.assertEqual(model_q.fx.sigma, self.physical_model.fx.sigma)
        self.assertEqual(model_q.rub_cir, self.physical_model.rub_cir)
        self.assertEqual(model_q.usd_cir, self.physical_model.usd_cir)
        np.testing.assert_array_equal(model_q.corr, self.physical_model.corr)
        self.assertEqual(model_q.fx, self.model.fx)
        self.assertIs(model_q.to_risk_neutral(), model_q)

    def test_invalid_correlation_matrix(self):
        for corr in (np.eye(2), np.ones((3, 3)), np.diag([1, 1, 2])):
            with self.subTest(corr=corr):
                with self.assertRaises(ValueError):
                    replace(self.model, corr=corr)

    def test_no_bounds(self):
        contract = replace(self.contract, lower_bound=None, upper_bound=None)
        pricer = self.get_pricer(contract=contract)
        trajectories = pricer.simulation.run(n_trajectories=100)
        np.testing.assert_array_equal(
            pricer.get_payoffs(trajectories), np.full(100, contract.notional)
        )
        discount = pricer._calc_discont_factor(
            trajectories.rub_rates, trajectories.timestamps
        )
        np.testing.assert_allclose(
            pricer.get_discounted_payoffs(trajectories), contract.notional * discount
        )

    def test_invalid_risk_neutral_fx_drift(self):
        with self.assertRaises(ValueError):
            replace(self.model, fx=replace(self.model.fx, lmbda=0.1))

    def test_zero_fx_sigma_cannot_remove_nonzero_drift(self):
        physical = replace(
            self.physical_model,
            fx=replace(self.physical_model.fx, lmbda=0.1, sigma=0),
        )
        with self.assertRaises(ValueError):
            physical.to_risk_neutral()

    def test_physical_model_is_not_accepted_by_pricer(self):
        with self.assertRaises(ValueError):
            self.get_pricer(model=self.physical_model)

    def test_physical_trajectories_are_not_accepted_by_pricer(self):
        pricer = self.get_pricer()
        simulation = SDESimulation(self.contract, self.cfg, self.physical_model)
        with self.assertRaises(ValueError):
            pricer.get_discounted_payoffs(trajectories=simulation.run(n_trajectories=5))

    def test_same_shocks_under_p_and_q(self):
        physical = SDESimulation(self.contract, self.cfg, self.physical_model)
        neutral = SDESimulation(self.contract, self.cfg, self.model)
        p = physical.run(n_trajectories=100)
        q = neutral.run(n_trajectories=100)
        t = np.array(
            [
                (date - q.timestamps[0]).total_seconds() / (365 * 24 * 60 * 60)
                for date in q.timestamps
            ]
        )
        np.testing.assert_array_equal(p.rub_rates, q.rub_rates)
        np.testing.assert_array_equal(p.usd_rates, q.usd_rates)
        np.testing.assert_allclose(
            p.fx_rates / q.fx_rates,
            np.broadcast_to(np.exp(self.physical_model.fx.lmbda * t), q.fx_rates.shape),
            rtol=1e-12,
        )

    def test_pricer_interface(self):
        pricer = self.get_pricer()
        trajectories = pricer.simulation.run(n_trajectories=100)
        payoffs = pricer.get_discounted_payoffs(trajectories=trajectories)
        self.assertEqual(payoffs.shape, (100,))
        payout = pricer.get_payoffs(trajectories)
        discount = pricer._calc_discont_factor(
            trajectories.rub_rates, trajectories.timestamps
        )
        np.testing.assert_allclose(payoffs, payout * discount)
        np.testing.assert_array_equal(
            payoffs, self.get_pricer().get_discounted_payoffs(n_trajectories=100)
        )
        with self.assertRaises(ValueError):
            pricer.get_discounted_payoffs(trajectories=trajectories, n_trajectories=100)

    def test_hand_calculated_payoff_and_discount(self):
        contract = replace(
            self.contract,
            end_date=self.contract.start_date + timedelta(days=3, hours=8),
            observation_step=timedelta(days=1),
            lower_bound=70,
            upper_bound=80,
            notional=120,
        )
        pricer = self.get_pricer(contract=contract)
        dates = pricer.simulation._setup_time_grid()
        # 70 и 80 входят в диапазон. Конец контракта не является фиксингом.
        self.assertEqual(len(dates), 5)
        fx_rates = np.array(
            [
                [73, 70, 80, 90, 75],
                [73, 65, 75, 85, 75],
                [73, 65, 85, 90, 75],
            ],
            dtype=float,
        )
        rub_rates = np.full(fx_rates.shape, 0.07)
        usd_rates = np.full(fx_rates.shape, 0.001)
        trajectories = Trajectories(
            dates, rub_rates, usd_rates, fx_rates, measure="Q_RUB"
        )
        np.testing.assert_allclose(pricer.get_payoffs(trajectories), [80, 40, 0])
        t = (contract.end_date - contract.start_date).total_seconds() / (365 * 86400)
        np.testing.assert_allclose(
            pricer.get_discounted_payoffs(trajectories),
            np.array([80, 40, 0]) * np.exp(-0.07 * t),
        )
        for lower, upper, expected in [
            (None, 80, [80, 80, 40]),
            (70, None, [120, 80, 80]),
        ]:
            one_bound = replace(contract, lower_bound=lower, upper_bound=upper)
            np.testing.assert_allclose(
                self.get_pricer(contract=one_bound).get_payoffs(trajectories), expected
            )

    def test_missing_fixing_rejected(self):
        pricer = self.get_pricer()
        trajectories = pricer.simulation.run(n_trajectories=5)
        indices = [0, -1]
        missing = Trajectories(
            (trajectories.timestamps[0], trajectories.timestamps[-1]),
            trajectories.rub_rates[:, indices],
            trajectories.usd_rates[:, indices],
            trajectories.fx_rates[:, indices],
            measure="Q_RUB",
        )
        with self.assertRaises(ValueError):
            pricer.get_discounted_payoffs(trajectories=missing)

    def test_price_scales_with_notional(self):
        pricer = self.get_pricer()
        trajectories = pricer.simulation.run(n_trajectories=100)
        larger = self.get_pricer(
            contract=replace(self.contract, notional=2 * self.contract.notional)
        )
        self.assertAlmostEqual(
            larger.get_discounted_payoffs(trajectories).mean(),
            2 * pricer.get_discounted_payoffs(trajectories).mean(),
        )

    def test_discounted_foreign_account_martingale(self):
        pricer = self.get_pricer()
        trajectories = pricer.simulation.run(n_trajectories=20_000)
        dt = np.array(
            [
                (b - a).total_seconds() / (365 * 86400)
                for a, b in zip(
                    trajectories.timestamps[:-1],
                    trajectories.timestamps[1:],
                    strict=True,
                )
            ]
        )
        diff = trajectories.usd_rates[:, :-1] - trajectories.rub_rates[:, :-1]
        discounted_fx = (
            trajectories.fx_rates[:, -1]
            / self.model.fx.start_value
            * np.exp((diff * dt).sum(axis=1))
        )
        se = discounted_fx.std(ddof=1) / np.sqrt(len(discounted_fx))
        self.assertLess(abs(discounted_fx.mean() - 1), 4 * se)

    def test_saved_brownian(self):
        simulation = SDESimulation(self.contract, self.cfg, self.physical_model)
        p = simulation.run(n_trajectories=100, save_brownian=True)
        dt = np.diff(np.array(p.timestamps, dtype="datetime64[s]")).astype(float)
        dt /= 365 * 86400
        fx = self.physical_model.fx
        drift = p.rub_rates[:, :-1] - p.usd_rates[:, :-1] + fx.lmbda - 0.5 * fx.sigma**2
        w_fx = (
            np.log(p.fx_rates[:, -1] / fx.start_value) - (drift * dt).sum(axis=1)
        ) / fx.sigma
        chol = np.linalg.cholesky(self.physical_model.corr)
        np.testing.assert_allclose((p.z_terminal @ chol.T)[:, 2], w_fx, atol=1e-10)
        next_p = simulation.run(n_trajectories=100, save_brownian=True)
        self.assertFalse(np.array_equal(p.z_terminal, next_p.z_terminal))

    def test_batched_pricing(self):
        cfg = replace(
            self.cfg,
            batch_size=25,
            n_init_trajectories=50,
            max_generated_trajectories=100,
            max_plot_trajectories=20,
        )
        pricer = Pricer(
            range_accrual_contract=self.contract,
            simulation_config=cfg,
            market_model_config=self.model,
        )
        payoffs, paths, shares = pricer._simulate_discounted_payouts(
            60, collect_plot=True
        )
        self.assertEqual(payoffs.shape, (60,))
        self.assertEqual(paths.fx_rates.shape[0], 20)
        self.assertEqual(paths.measure, "Q_RUB")
        self.assertEqual(shares.shape, (60,))
        self.assertFalse(np.array_equal(payoffs[:25], payoffs[25:50]))
        self.assertTrue(np.isfinite(pricer.get_fair_price()))

    def test_constant_rates_analytical_price(self):
        constant_rates = replace(
            self.model,
            rub_cir=replace(
                self.model.rub_cir, b=self.model.rub_cir.start_value, sigma=0
            ),
            usd_cir=replace(
                self.model.usd_cir, b=self.model.usd_cir.start_value, sigma=0
            ),
        )
        pricer = self.get_pricer(model=constant_rates)
        r = constant_rates.rub_cir.start_value
        f = constant_rates.usd_cir.start_value
        s0 = constant_rates.fx.start_value
        sigma = constant_rates.fx.sigma
        mu = r - f - 0.5 * sigma**2
        t = np.array(
            [
                (date - self.contract.start_date).total_seconds() / (365 * 86400)
                for date in pricer.simulation._setup_fixing_points()
            ]
        )
        T = (self.contract.end_date - self.contract.start_date).total_seconds() / (
            365 * 86400
        )
        upper = norm.cdf(
            (np.log(self.contract.upper_bound / s0) - mu * t) / (sigma * np.sqrt(t))
        )
        lower = norm.cdf(
            (np.log(self.contract.lower_bound / s0) - mu * t) / (sigma * np.sqrt(t))
        )
        expected = self.contract.notional * np.exp(-r * T) * (upper - lower).mean()
        payoffs = pricer.get_discounted_payoffs(n_trajectories=20_000)
        se = payoffs.std(ddof=1) / np.sqrt(len(payoffs))
        self.assertLess(abs(payoffs.mean() - expected), 4 * se)


if __name__ == "__main__":
    unittest.main()

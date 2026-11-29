import matplotlib.pyplot as plt
import numpy as np

from stochastic_fx_pricing.models import (
    RangeAccrualContract,
    SimulationConfig,
    Trajectories,
)


def plot_pricing_report(
    trajectories: Trajectories,
    discounted_payouts: np.ndarray,
    payout_shares: np.ndarray,
    fair_price: float,
    contract: RangeAccrualContract,
    config: SimulationConfig,
) -> None:
    """
    Визуализация результатов прайсинга Range Accrual
    """
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(19, 10),
        constrained_layout=True,
    )

    fig.suptitle(
        "Результаты прайсинга Range Accrual\n"
        f"Стоимость: {fair_price:.4f} | "
        f"Траекторий: {len(discounted_payouts):,} | "
        f"Доверительный уровень: {config.confidence_level:.1%} | "
        f"Целевая погрешность: {config.delta_error}",
        fontsize=15,
    )

    ax = axes[0, 0]

    ax.plot(
        trajectories.timestamps,
        trajectories.fx_rates.T,
        color="steelblue",
        alpha=0.07,
        linewidth=0.6,
    )

    if np.isfinite(contract.lower_bound):
        ax.axhline(
            contract.lower_bound,
            color="red",
            linestyle="--",
            label="Нижняя граница",
        )

    if np.isfinite(contract.upper_bound):
        ax.axhline(
            contract.upper_bound,
            color="green",
            linestyle="--",
            label="Верхняя граница",
        )

    ax.set_title("Динамика валютного курса")
    ax.set_ylabel("RUB/USD")

    if ax.get_legend_handles_labels()[0]:
        ax.legend()

    ax = axes[0, 1]

    ax.plot(
        trajectories.timestamps,
        trajectories.rub_rates.T * 100,
        color="steelblue",
        alpha=0.07,
        linewidth=0.6,
    )

    ax.set_title("Динамика процентной ставки RUB")
    ax.set_ylabel("%")

    ax = axes[0, 2]

    ax.plot(
        trajectories.timestamps,
        trajectories.usd_rates.T * 100,
        color="steelblue",
        alpha=0.07,
        linewidth=0.6,
    )

    ax.set_title("Динамика процентной ставки USD")
    ax.set_ylabel("%")

    ax = axes[1, 0]

    ax.hist(
        discounted_payouts,
        bins=50,
        color="steelblue",
        edgecolor="white",
    )

    ax.axvline(
        fair_price,
        color="red",
        linestyle="--",
        label=f"Стоимость: {fair_price:.4f}",
    )

    ax.set_title("Распределение дисконтированных выплат")
    ax.set_xlabel("Дисконтированная выплата, RUB")
    ax.set_ylabel("Количество траекторий")
    ax.legend()

    ax = axes[1, 1]

    ax.hist(
        payout_shares * 100,
        bins=np.linspace(0, 100, 51),
        color="steelblue",
        edgecolor="white",
    )

    ax.set_title("Доля попаданий в диапазон")
    ax.set_xlabel("Доля фиксингов внутри диапазона, %")
    ax.set_ylabel("Количество траекторий")

    ax = axes[1, 2]

    n = len(discounted_payouts)

    points = np.unique(np.linspace(1, n, min(n, 2000), dtype=int))

    cumulative_prices = np.cumsum(discounted_payouts)[points - 1] / points

    ax.plot(
        points,
        cumulative_prices,
        color="steelblue",
    )

    ax.axhline(
        fair_price,
        color="red",
        linestyle="--",
        label="Итоговая стоимость",
    )

    ax.set_title("Сходимость оценки Монте-Карло")
    ax.set_xlabel("Количество траекторий")
    ax.set_ylabel("Стоимость, RUB")
    ax.legend()

    for ax in axes[0]:
        ax.set_xlabel("Дата")
        ax.tick_params(axis="x", rotation=30)

    for ax in axes.flat:
        ax.grid(alpha=0.2)

    plt.show()

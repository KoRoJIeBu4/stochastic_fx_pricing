from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Literal, Optional

import numpy as np


@dataclass(frozen=True)
class RangeAccrualContract:
    lower_bound: Optional[float]
    upper_bound: Optional[float]
    notional: float
    start_date: datetime
    end_date: datetime
    observation_step: timedelta

    def __post_init__(self):
        if self.lower_bound is None:
            object.__setattr__(self, "lower_bound", -float("inf"))
        if self.upper_bound is None:
            object.__setattr__(self, "upper_bound", float("inf"))
        if np.isnan(self.lower_bound) or np.isnan(self.upper_bound):
            raise ValueError("Границы диапазона не должны быть NaN")
        if not np.isfinite(self.notional) or self.notional <= 0:
            raise ValueError("Номинал должен быть положительным")
        if self.start_date >= self.end_date:
            raise ValueError(
                "Дата начала действия контракта должна "
                "быть строго меньше даты его окончания"
            )
        if self.observation_step <= timedelta(0):
            raise ValueError(
                "Длина временного шага наблюдения за состоянием "
                "контракта должны быть положительной"
            )
        if self.lower_bound > self.upper_bound:
            raise ValueError("Нижняя граница должна быть не больше верхней")
        if self.start_date + self.observation_step > self.end_date:
            raise ValueError(
                "За срок действия контракта нужно зафиксировать хотя бы одно состояние"
            )

    @classmethod
    def from_config(cls, config: dict):
        info = config["range_accrual_contract"]

        lower_bound = info.get("lower_bound", None)
        if lower_bound is None:
            lower_bound = -float("inf")

        upper_bound = info.get("upper_bound", None)
        if upper_bound is None:
            upper_bound = float("inf")

        return cls(
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            notional=info["notional"],
            start_date=datetime.fromisoformat(info["start_date"]),
            end_date=datetime.fromisoformat(info["end_date"]),
            observation_step=timedelta(**info["observation_step"]),
        )


@dataclass(frozen=True)
class SimulationConfig:
    step: timedelta
    n_init_trajectories: int
    confidence_level: float
    delta_error: float
    max_generated_trajectories: int
    batch_size: int
    seed: Optional[int]
    max_plot_trajectories: int

    def __post_init__(self):
        if self.step <= timedelta(0):
            raise ValueError(
                "Длина временного шага симуляции должна быть положительной"
            )
        if self.batch_size <= 0:
            raise ValueError("Размер батча должен быть положительным")
        if self.n_init_trajectories < 2:
            raise ValueError(
                "Число предварительных траекторий должно быть не меньше двух"
            )
        if self.max_generated_trajectories <= 0:
            raise ValueError("Максимальное число траекторий должно быть положительным")
        if not 0 < self.confidence_level < 1:
            raise ValueError(
                "Доверительный уровень должен принадлежать интервалу (0, 1)"
            )
        if self.delta_error <= 0 or not np.isfinite(self.delta_error):
            raise ValueError("Неверное значение погрешности")
        if self.max_plot_trajectories <= 0:
            raise ValueError(
                "Количество траекторий для визуализации должно быть положительным"
            )
        if self.max_generated_trajectories < self.n_init_trajectories:
            raise ValueError(
                "Максимальное число траекторий"
                "не должно быть меньше изначального числа траекторий"
            )

    @classmethod
    def from_config(cls, config: dict):
        info = config["simulation"]

        return cls(
            step=timedelta(**info["step"]),
            n_init_trajectories=info["n_init_trajectories"],
            confidence_level=info["confidence_level"],
            delta_error=info["delta_error"],
            max_generated_trajectories=info["max_generated_trajectories"],
            batch_size=info["batch_size"],
            seed=info["seed"],
            max_plot_trajectories=info["max_plot_trajectories"],
        )


@dataclass(frozen=True)
class Trajectories:
    timestamps: tuple[datetime, ...]
    rub_rates: np.ndarray
    usd_rates: np.ndarray
    fx_rates: np.ndarray
    measure: Optional[Literal["P", "Q_RUB"]] = None
    z_terminal: Optional[np.ndarray] = None

    def __post_init__(self):
        shape = self.fx_rates.shape

        if len(shape) != 2:
            raise ValueError("Массив траекторий должен быть двумерным")
        if shape[0] == 0 or shape[1] < 2 or shape[1] != len(self.timestamps):
            raise ValueError("Размер массива не соответствует временной сетке")
        if self.z_terminal is not None and self.z_terminal.shape != (shape[0], 3):
            raise ValueError("Некорректная размерность винеровских процессов")
        if self.rub_rates.shape != shape or self.usd_rates.shape != shape:
            raise ValueError("Размерности всех трех массивов должны быть согласованы")
        if any(
            t1 >= t2
            for t1, t2 in zip(self.timestamps, self.timestamps[1:], strict=False)
        ):
            raise ValueError("Временные метки должны строго возрастать")


@dataclass(frozen=True)
class CIRParams:
    a: float
    b: float
    sigma: float
    start_value: float

    def __post_init__(self):
        values = (
            self.a,
            self.b,
            self.sigma,
            self.start_value,
        )

        if any(value is None for value in values):
            raise ValueError("Все значения в конфиге должны быть заполнены")
        if not np.all(np.isfinite(values)):
            raise ValueError("Параметры модели должны быть конечными")

        if self.sigma < 0 or self.start_value <= 0 or self.a <= 0 or self.b <= 0:
            raise ValueError("Некорректные параметры")


@dataclass(frozen=True)
class FXParams:
    lmbda: float
    sigma: float
    start_value: float

    def __post_init__(self):
        values = (
            self.lmbda,
            self.sigma,
            self.start_value,
        )

        if any(value is None for value in values):
            raise ValueError("Все значения в конфиге должны быть заполнены")
        if not np.all(np.isfinite(values)):
            raise ValueError("Параметры модели должны быть конечными")

        if self.sigma < 0 or self.start_value <= 0:
            raise ValueError("Некорректные параметры")


@dataclass(frozen=True)
class MarketModelConfig:
    rub_cir: CIRParams
    usd_cir: CIRParams
    fx: FXParams
    corr: np.ndarray
    measure: Literal["P", "Q_RUB"] = "Q_RUB"

    def to_risk_neutral(self):
        """
        Переход к рублевой риск-нейтральной мере в рамках принятого
        в проекте допущения: дрейфы CIR не меняются, lambda для FX = 0.
        """
        if self.measure == "Q_RUB":
            return self
        if self.fx.sigma == 0 and self.fx.lmbda != 0:
            raise ValueError(
                "При нулевой волатильности FX нельзя убрать lambda сменой меры"
            )

        return replace(
            self,
            fx=replace(self.fx, lmbda=0.0),
            measure="Q_RUB",
        )

    @classmethod
    def from_config(cls, config: dict):
        market_models = config["market_models"]

        rub_cir = CIRParams(**market_models["rub_cir"])
        usd_cir = CIRParams(**market_models["usd_cir"])
        fx = FXParams(**market_models["fx"])

        # Будем придерживаться порядка [rub, usd, fx]
        rub_fx = market_models["corr"]["rub_fx"]
        rub_usd = market_models["corr"]["rub_usd"]
        fx_usd = market_models["corr"]["fx_usd"]

        corr = np.array(
            [
                [1, rub_usd, rub_fx],
                [rub_usd, 1, fx_usd],
                [rub_fx, fx_usd, 1],
            ]
        )

        return cls(
            rub_cir=rub_cir,
            usd_cir=usd_cir,
            fx=fx,
            corr=corr,
            measure=market_models.get("measure", "Q_RUB"),
        )

    def __post_init__(self):
        if self.measure not in ("P", "Q_RUB"):
            raise ValueError("Неизвестная вероятностная мера")
        if self.measure == "Q_RUB" and self.fx.lmbda != 0:
            raise ValueError("Под рублевой риск-нейтральной мерой lambda FX = 0")

        matrix = np.array(
            self.corr,
            dtype=float,
            copy=True,
        )

        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError("Заполните корреляционную матрицу 3x3")
        if not np.allclose(matrix, matrix.T) or not np.allclose(np.diag(matrix), 1):
            raise ValueError("Некорректная корреляционная матрица")
        if np.any(np.abs(matrix) > 1):
            raise ValueError("Корреляции должны лежать в диапазоне от -1 до 1")

        try:
            np.linalg.cholesky(matrix)
        except np.linalg.LinAlgError as error:
            raise ValueError("Матрица должна быть положительно определённой") from error

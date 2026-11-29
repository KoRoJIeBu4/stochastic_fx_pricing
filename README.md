# Stochastic FX Pricing

Проект по оценке стоимости валютного дериватива **Range Accrual** методом Монте-Карло. Работа включает моделирование траекторий процентных ставок RUB и USD, валютного курса USD/RUB и расчет приведенной стоимости выплат по деривативу.

## 1. Установка проекта

Клонировать репозиторий и перейти в его директорию:

```bash
git clone https://github.com/KoRoJIeBu4/stochastic_fx_pricing.git
cd stochastic_fx_pricing
```

Установить зависимости:

```bash
uv sync --locked
```

## 2. TODO

- Кол-во симуляций должно быть автоматически
- Провалидировать, что на графиках единицы измерения соотвествуют
- Отшлифовать репо для сдачи
- написать в ридми, что проверять работу и объяснения стоит в ноутбуках
- проговорть как мы берем начальные значения. В частности, для руонии за 8 число, так как у нее задежрка, у остальных за вчера - так там котировки закрытия (вроде, надо проверить)

## XXX. Источники

- Для понимания моделирования мнгновенной процентной ставки вдохновились видео с [ютуб](https://www.youtube.com/watch?v=4pntpLikPN8&list=LL&index=1)

- Динамика ставки [RUONIA](https://www.cbr.ru/hd_base/ruonia/dynamics/)
- Динамика [EFFR](https://fred.stlouisfed.org/series/EFFR). И RUONIA и EFFR будут использоваться дальше для моделирования мнгновенных процентных ставок, т.к. оба показателя относятся к необеспеченному сегменту сделок и распространяются на однодневные операции
- Динамика [обменного курса](https://www.finam.ru/quote/moex/usd000utstom/) с Финама

- Brigo D., Mercurio F. Interest Rate Models - Theory and Practice.
  2nd ed. Springer, 2006
  [SpringerLink](https://link.springer.com/book/10.1007/978-3-540-34604-3)
- Ballabio L., Balaraman G. QuantLib Python Cookbook
  [Leanpub](https://leanpub.com/quantlibpythoncookbook)

Использованные разделы литературы и номера страниц
приведены в [references](references/README.md)

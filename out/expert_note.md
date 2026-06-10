# Экспертное заключение (черновик)

## 1. Цель верификации
Проверка математической корректности модели расчета процента несоблюдения квот выбросов.

## 2. Метод проверки
- Анализ размерностей и входных ограничений; инварианты корректности; тесты монотонности; анализ устойчивости.
- Сравнение с альтернативным агрегированием (максимальное нарушение по веществу).

## 3. Результаты по сценариям

### Scenario A: baseline moderate exceedance — PASS
- Модельный показатель: 13.62%
- Альтернативный показатель (max): 24.00%
- Sensitivity band (+/-5% emissions): 9.61% .. 17.66% (base 13.62%).
- Manipulation risk: MEDIUM: moderate masking effect between weighted and max-based indicators.

### Scenario B: high single-pollutant violation — PASS
- Модельный показатель: 33.33%
- Альтернативный показатель (max): 100.00%
- Sensitivity band (+/-5% emissions): 30.07% .. 36.67% (base 33.33%).
- Manipulation risk: HIGH: weighted aggregation may hide severe exceedance in one pollutant.

### Scenario C: dimensional mismatch check — FAIL
- Модельный показатель: 4.17%
- Альтернативный показатель (max): 5.00%
- Dimension mismatch for NOx: emission=kg/day, quota=tpy
- Sensitivity band (+/-5% emissions): 0.00% .. 9.34% (base 4.17%).
- Manipulation risk: LOW: no major masking effect detected.

## 4. Итоговые рекомендации
- Зафиксировать единицы измерения для всех входов и блокировать смешение размерностей.
- Параллельно основному индикатору использовать индикатор max-нарушения как анти-манипуляционный контроль.
- Утвердить обязательный пакет контрольных сценариев для регрессионной проверки модели.
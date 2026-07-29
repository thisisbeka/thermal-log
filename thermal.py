"""Estimate the time constant of a first-order thermal process from a CSV trace."""
import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean


@dataclass(frozen=True)
class Reading:
    minute: float
    temp_c: float


@dataclass(frozen=True)
class Model:
    ambient_c: float
    initial_c: float
    rate_per_min: float
    rmse_c: float
    mae_c: float

    @property
    def tau(self):
        return 1 / self.rate_per_min

    def predict(self, minutes):
        if not 0 <= minutes <= 1e12:
            raise ValueError("время прогноза от 0 до 10¹² минут")
        return self.ambient_c + (self.initial_c - self.ambient_c) * math.exp(-minutes / self.tau)

    def crossing(self, target):
        if not -273.15 <= target <= 1e5:
            raise ValueError("цель должна лежать в пределах от −273.15 до 100000 °C")
        if target == self.ambient_c:
            raise ValueError("температура среды достигается лишь в пределе")
        fraction = (target - self.ambient_c) / (self.initial_c - self.ambient_c)
        if not 0 < fraction <= 1:
            raise ValueError("цель должна лежать между начальной оценкой и температурой среды")
        value = -math.log(fraction) * self.tau
        if value > 1e12:
            raise ValueError("прогноз превышает 10¹² минут")
        return max(0.0, value)


def read_trace(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != ["minute", "temp_c"]:
            raise ValueError("ожидается заголовок minute,temp_c")
        rows = []
        for i, row in enumerate(reader, 2):
            if not row:
                continue
            if len(row) != 2 or len(rows) >= 50000:
                raise ValueError(f"строка {i}: нужно два поля и не больше 50000 измерений")
            rows.append(Reading(*map(float, row)))
        return rows


def fit(rows, ambient):
    if len(rows) < 3 or not -273.15 <= ambient <= 1e5:
        raise ValueError("нужно три измерения или больше и допустимая температура среды")
    first = rows[0]
    if first.minute != 0:
        raise ValueError("первое измерение должно соответствовать нулевой минуте")
    direction = 1 if first.temp_c > ambient else -1
    previous = -1
    times, logs = [], []
    for point in rows:
        if not previous < point.minute <= 1e7:
            raise ValueError("время должно строго возрастать, максимум 10⁷ минут")
        delta = direction * (point.temp_c - ambient)
        if not -273.15 <= point.temp_c <= 1e5 or delta < 1e-8:
            raise ValueError("все измерения должны лежать по одну сторону от среды и отличаться от неё")
        times.append(point.minute)
        logs.append(math.log(delta))
        previous = point.minute
    # Fit log(|T - Ta|) = intercept − k t, without forcing the first measurement.
    xbar, ybar = fmean(times), fmean(logs)
    variance = math.fsum((x - xbar) ** 2 for x in times)
    if variance <= 1e-16:
        raise ValueError("измерения слишком близки по времени")
    covariance = math.fsum((x-xbar)*(y-ybar) for x, y in zip(times, logs))
    rate = -covariance / variance
    if not 1e-12 <= rate <= 1e10:
        raise ValueError("нет устойчивого приближения к среде или масштаб времени вне диапазона")
    amplitude = direction * math.exp(ybar + rate * xbar)
    initial = ambient + amplitude
    if not -273.15 <= initial <= 1e5 or initial == ambient:
        raise ValueError("начальная оценка вне допустимого диапазона")
    residuals = [row.temp_c - (ambient + amplitude * math.exp(-rate * row.minute)) for row in rows]
    return Model(ambient, initial, rate, math.sqrt(fmean(r*r for r in residuals)),
                 fmean(abs(r) for r in residuals))


def report(model, rows, target=None):
    result = dict(asdict(model), tau_min=model.tau, half_life_min=math.log(2) * model.tau)
    if target is not None:
        eta = model.crossing(target)
        result.update(target_c=target, target_min=eta, extrapolated=eta > rows[-1].minute)
    result["readings"] = []
    for r in rows:
        prediction = model.predict(r.minute)
        result["readings"].append(dict(asdict(r), predicted_c=prediction,
                                       residual_c=r.temp_c - prediction))
    return result


def plot(model, rows, summary):
    target = summary.get("target_c")
    eta = summary.get("target_min", 0)
    end = max(rows[-1].minute, eta) * 1.07
    end = min(end, 1e12)
    levels = [model.ambient_c, model.initial_c] + [r.temp_c for r in rows]
    lo, hi = min(levels), max(levels)

    def x(t):
        return 94 + 870 * t / end

    def y(v):
        return 421 - 270 * (v - lo) / (hi - lo)

    caption = "Охлаждение" if model.initial_c > model.ambient_c else "Нагрев"
    svg = [f"""<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="565" viewBox="0 0 1040 565">
<title>{caption} в среде {model.ambient_c:g} °C</title>
<rect width="1040" height="565" rx="20" fill="#faf7f0"/>
<g font-family="sans-serif" fill="#253e46" font-size="16">
<text x="43" y="55" font-size="29" font-weight="bold">{caption}   /   °C</text>
<text x="964" y="53" font-size="19" text-anchor="end">τ = {model.tau:.5g} мин    ·    RMSE = {model.rmse_c:.3g} °C</text>
<text x="43" y="99" font-size="18">Среда   {model.ambient_c:g} °C</text>"""]
    for i in range(6):
        temp = lo + (hi-lo) * i / 5
        time = end * i / 5
        svg.append(f'<path d="M94 {y(temp):.2f}h870M{x(time):.2f} 151V421" stroke="#d3dcd6"/>'
                   f'<text x="78" y="{y(temp)+5:.2f}" text-anchor="end">{temp:.4g}</text>'
                   f'<text x="{x(time):.2f}" y="451" text-anchor="middle">{time:.4g}</text>')
    if target is not None:
        svg.append(f'<path d="M94 {y(target):.2f}H{x(eta):.2f}V421" fill="none" stroke="#bc532f" '
                   'stroke-width="2" stroke-dasharray="5 4"/>'
                   f'<text x="964" y="99" text-anchor="end" fill="#a13c21" font-size="18">'
                   f'{target:g} °C    →    {eta:.5g} мин</text>')
    # Denser near zero to show the rapid initial part of a long extrapolation.
    ts = [end*(i/350)**2 for i in range(351)]
    points = " ".join(f"{x(t):.2f},{y(model.predict(t)):.2f}" for t in ts)
    svg.append(f'<polyline points="{points}" fill="none" stroke="#087969" stroke-width="4"/>')
    for r in rows:
        svg.append(f'<circle cx="{x(r.minute):.2f}" cy="{y(r.temp_c):.2f}" r="5" '
                   'fill="#243e51" stroke="white" stroke-width="1.5"/>')
    if target is not None:
        svg.append(f'<circle cx="{x(eta):.2f}" cy="{y(target):.2f}" r="7" fill="#c45327"/>')
    svg.append("""<circle cx="94" cy="514" r="5" fill="#243e51"/>
<text x="112" y="520">Измерения</text>
<path d="M261 514h33" stroke="#087969" stroke-width="4"/>
<text x="306" y="520">Модель Ньютона</text>
<text x="965" y="520" text-anchor="end">Время от начала, мин</text></g></svg>""")
    return "\n".join(svg)


def main():
    parser = argparse.ArgumentParser(description="Оценка времени нагрева и охлаждения по измерениям")
    parser.add_argument("input", type=Path)
    parser.add_argument("--ambient", type=float, required=True, help="температура среды, °C")
    parser.add_argument("--target", type=float, help="целевая температура, °C")
    parser.add_argument("--at", type=float, help="момент прогноза, минуты")
    parser.add_argument("--svg", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    try:
        names = [f.resolve() for f in (args.input, args.svg, args.json) if f]
        if len(names) != len(set(names)):
            raise ValueError("укажите разные файлы")
        rows = read_trace(args.input)
        model = fit(rows, args.ambient)
        summary = report(model, rows, args.target)
        print(f"Начало {model.initial_c:.3f} °C · τ {model.tau:.3f} мин · "
              f"полупериод разности {summary['half_life_min']:.3f} мин")
        print(f"RMSE {model.rmse_c:.4g} °C · MAE {model.mae_c:.4g} °C")
        if args.at is not None:
            value = model.predict(args.at)
            summary.update(at_min=args.at, prediction_c=value)
            flag = " · экстраполяция" if args.at > rows[-1].minute else ""
            print(f"{args.at:g} мин → {value:.3f} °C{flag}")
        if args.target is not None:
            flag = " · экстраполяция" if summary["extrapolated"] else ""
            print(f"{args.target:g} °C → {summary['target_min']:.3f} мин от начала{flag}")
        if args.svg:
            args.svg.write_text(plot(model, rows, summary), encoding="utf-8")
        if args.json:
            args.json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (ValueError, OSError, csv.Error, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

"""Обучение ML-модели Taza Aua.

Два режима:
  1) С реальными датчиками (рекомендуется): задайте ключ OpenAQ (бесплатно на explore.openaq.org)
       set OPENAQ_API_KEY=ваш_ключ        (Windows)
       export OPENAQ_API_KEY=ваш_ключ     (macOS/Linux)
     Модель учится исправлять прогноз CAMS по измерениям наземных датчиков PM2.5:
     цель = измеренный PM2.5, признаки = CAMS + метеоусловия.
  2) Без ключа (демо): модель учится по истории связывать метеоусловия (застой воздуха,
     инверсия, отопительный сезон) с уровнем PM2.5 из реанализа CAMS. В браузере её прогноз
     смешивается с текущим прогнозом CAMS.

Запуск:  python ml/train.py --cities almaty astana --start 2023-01-01
Результат: model.js (для сайта), ml/model.json (для бота), ml/report.md (метрики для защиты).
"""
import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score

sys.path.insert(0, os.path.dirname(__file__))
from smog_core import ALL_FEATURES, AQ_URL, CITIES, WX_HIST_URL, WX_VARS, features, get_json  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(HERE, "cache")


def date_chunks(start, end, days=90):
    cur = start
    while cur <= end:
        nxt = min(cur + dt.timedelta(days=days - 1), end)
        yield cur, nxt
        cur = nxt + dt.timedelta(days=1)


def load_history(city_id, start, end):
    os.makedirs(CACHE, exist_ok=True)
    cache = os.path.join(CACHE, f"{city_id}_{start}_{end}.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache)
    _, lat, lon = CITIES[city_id]
    frames = []
    for a, b in date_chunks(start, end):
        part = os.path.join(CACHE, f"{city_id}_part_{a}_{b}.csv")
        if os.path.exists(part):
            frames.append(pd.read_csv(part))
            continue
        print(f"  {city_id}: {a} … {b}", flush=True)
        base = {"latitude": lat, "longitude": lon, "timezone": "auto",
                "start_date": a.isoformat(), "end_date": b.isoformat()}
        aq = get_json(AQ_URL, {**base, "hourly": "pm2_5"})
        wx = get_json(WX_HIST_URL, {**base, "hourly": WX_VARS, "wind_speed_unit": "ms"})
        A = pd.DataFrame({"t": aq["hourly"]["time"], "pm25": aq["hourly"]["pm2_5"]})
        W = pd.DataFrame(wx["hourly"]).rename(columns={
            "time": "t", "temperature_2m": "temp", "relative_humidity_2m": "rh", "wind_speed_10m": "wind",
            "boundary_layer_height": "blh", "temperature_850hPa": "t850"})
        chunk = A.merge(W, on="t", how="inner")
        chunk["offset"] = aq.get("utc_offset_seconds", 18000)
        chunk.to_csv(part, index=False)
        frames.append(chunk)
        time.sleep(0.3)
    df = pd.concat(frames, ignore_index=True)
    df["city"] = city_id
    df.to_csv(cache, index=False)
    return df


def load_openaq(city_id, start, end, key, offset_sec):
    """Почасовые измерения PM2.5 со всех датчиков OpenAQ в радиусе 25 км (медиана по датчикам)."""
    _, lat, lon = CITIES[city_id]
    hdr = {"X-API-Key": key, "User-Agent": "TazaAua/1.0"}
    locs = get_json("https://api.openaq.org/v3/locations",
                    {"coordinates": f"{lat},{lon}", "radius": 25000, "limit": 100}, hdr)
    sensors = [s["id"] for loc in locs.get("results", []) for s in loc.get("sensors", [])
               if s.get("parameter", {}).get("name") == "pm25"][:8]
    print(f"  OpenAQ {city_id}: датчиков PM2.5 найдено {len(sensors)}")
    rows = []
    for sid in sensors:
        page = 1
        while page <= 60:
            try:
                r = get_json(f"https://api.openaq.org/v3/sensors/{sid}/hours",
                             {"datetime_from": start.isoformat(), "datetime_to": end.isoformat(),
                              "limit": 1000, "page": page}, hdr)
            except Exception as e:  # noqa: BLE001
                print("   ошибка OpenAQ:", e)
                break
            res = r.get("results", [])
            for x in res:
                try:
                    utc = pd.Timestamp(x["period"]["datetimeFrom"]["utc"]).tz_localize(None)
                except TypeError:
                    utc = pd.Timestamp(x["period"]["datetimeFrom"]["utc"]).tz_convert(None)
                v = x.get("value")
                if v is not None and 0 <= v < 1000:
                    rows.append((utc + pd.Timedelta(seconds=offset_sec), v))
            if len(res) < 1000:
                break
            page += 1
            time.sleep(0.25)
    if not rows:
        return None
    obs = pd.DataFrame(rows, columns=["ts", "obs"])
    obs["t"] = obs["ts"].dt.strftime("%Y-%m-%dT%H:00")
    return obs.groupby("t")["obs"].median().reset_index()


def build_xy(df, feats, target_col):
    X = pd.DataFrame([features(r) for r in df.to_dict("records")])[feats]
    y = np.log1p(df[target_col].clip(lower=0).values)
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", nargs="+", default=["almaty", "astana", "karaganda"])
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default=(dt.date.today() - dt.timedelta(days=3)).isoformat())
    args = ap.parse_args()
    start, end = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    key = os.environ.get("OPENAQ_API_KEY")
    mode = "openaq" if key else "meteo"
    print(f"Режим: {mode}. Города: {', '.join(args.cities)}. Период: {start} … {end}")

    parts = []
    for c in args.cities:
        if c not in CITIES:
            print("  неизвестный город:", c)
            continue
        df = load_history(c, start, end)
        if mode == "openaq":
            obs = load_openaq(c, start, end, key, int(df["offset"].iloc[0]))
            if obs is None:
                print(f"  {c}: нет данных датчиков, город пропущен")
                continue
            df = df.merge(obs, on="t", how="inner")
        parts.append(df)
    if not parts:
        sys.exit("Нет данных для обучения.")
    data = pd.concat(parts, ignore_index=True).dropna(subset=["pm25"]).sort_values("t").reset_index(drop=True)
    print(f"Строк для обучения: {len(data)}")

    if mode == "openaq":
        feats, target = ALL_FEATURES, "obs"
    else:
        feats, target = [f for f in ALL_FEATURES if f != "log_cams"], "pm25"

    X, y = build_xy(data, feats, target)
    split = int(len(X) * 0.8)  # честная проверка: обучаемся на прошлом, проверяем на будущем
    Xtr, Xte, ytr, yte = X.iloc[:split], X.iloc[split:], y[:split], y[split:]
    mean, std = Xtr.mean(), Xtr.std().replace(0, 1)

    ridge = Ridge(alpha=1.0).fit((Xtr - mean) / std, ytr)
    hgb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05).fit(Xtr, ytr)

    true = np.expm1(yte)
    p_ridge = np.expm1(ridge.predict((Xte - mean) / std))
    p_hgb = np.expm1(hgb.predict(Xte))
    if mode == "openaq":
        base_name, p_base = "CAMS без коррекции", data["pm25"].values[split:]
    else:
        base_name, p_base = "среднее значение", np.full_like(true, np.expm1(ytr).mean())

    res = {
        base_name: (mean_absolute_error(true, p_base), r2_score(true, p_base)),
        "Ridge (в браузере)": (mean_absolute_error(true, p_ridge), r2_score(true, p_ridge)),
        "Gradient Boosting": (mean_absolute_error(true, p_hgb), r2_score(true, p_hgb)),
    }
    # Метрика для отопительного сезона, где смог важнее всего
    heat = Xte["heating"].values == 1 if "heating" in Xte else np.ones(len(Xte), bool)
    heat_mae = mean_absolute_error(true[heat], p_ridge[heat]) if heat.any() else float("nan")

    print("\nКачество на отложенной выборке (последние 20% периода):")
    for k, (mae, r2) in res.items():
        print(f"  {k:24s} MAE = {mae:6.2f} мкг/м³   R² = {r2:5.2f}")

    model = {
        "trained": True, "mode": mode, "features": feats,
        "mean": [float(mean[f]) for f in feats], "std": [float(std[f]) for f in feats],
        "coef": [float(c) for c in ridge.coef_], "intercept": float(ridge.intercept_),
        "blend": 0.5, "mae": float(res["Ridge (в браузере)"][0]), "mae_heating": float(heat_mae),
        "cities": args.cities, "period": [start.isoformat(), end.isoformat()], "rows": int(len(X)),
        "created": dt.datetime.now().isoformat(timespec="minutes"),
    }
    with open(os.path.join(HERE, "model.json"), "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False, indent=2)
    with open(os.path.join(ROOT, "model.js"), "w", encoding="utf-8") as f:
        f.write("// Сгенерировано ml/train.py — не редактируйте вручную\nwindow.TAZA_MODEL = ")
        json.dump(model, f, ensure_ascii=False, indent=2)
        f.write(";\n")

    lines = [f"# Отчёт по модели Taza Aua", "",
             f"- Режим: **{mode}** ({'коррекция CAMS по датчикам OpenAQ' if mode == 'openaq' else 'метеомодель смога'})",
             f"- Города: {', '.join(args.cities)}", f"- Период: {start} … {end}, строк: {len(X)}", "",
             "| Модель | MAE, мкг/м³ | R² |", "|---|---|---|"]
    lines += [f"| {k} | {mae:.2f} | {r2:.2f} |" for k, (mae, r2) in res.items()]
    lines += ["", f"MAE Ridge в отопительный сезон: {heat_mae:.2f} мкг/м³", "",
              "## Влияние признаков (коэффициенты Ridge, стандартизованные)", "",
              "| Признак | Коэффициент |", "|---|---|"]
    lines += [f"| {f} | {c:+.3f} |" for f, c in sorted(zip(feats, ridge.coef_), key=lambda x: -abs(x[1]))]
    with open(os.path.join(HERE, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = min(24 * 14, len(true))
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(true[-n:], label="факт", color="#333")
        ax.plot(p_base[-n:], label=base_name, color="#999")
        ax.plot(p_ridge[-n:], label="Taza Aua ML", color="#2ec4b6")
        ax.set_ylabel("PM2.5, мкг/м³")
        ax.set_title("Последние 2 недели тестовой выборки")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(HERE, "forecast_vs_actual.png"), dpi=130)
        print("График: ml/forecast_vs_actual.png")
    except Exception as e:  # noqa: BLE001
        print("График не построен:", e)

    print("\nГотово: model.js обновлён, отчёт в ml/report.md")


if __name__ == "__main__":
    main()

"""Общая логика Taza Aua: признаки, ML-прогноз, индекс риска смога и загрузка прогноза.
Используется в ml/train.py и bot/telegram_bot.py. Совпадает с логикой index.html.
"""
import json
import math
import os
import urllib.parse
import urllib.request

CITIES = {
    "almaty": ("Алматы", 43.238, 76.889),
    "astana": ("Астана", 51.169, 71.449),
    "shymkent": ("Шымкент", 42.315, 69.587),
    "karaganda": ("Караганда", 49.806, 73.085),
    "temirtau": ("Темиртау", 50.054, 72.965),
    "oskemen": ("Усть-Каменогорск", 49.948, 82.628),
    "pavlodar": ("Павлодар", 52.287, 76.967),
    "semey": ("Семей", 50.411, 80.227),
    "aktobe": ("Актобе", 50.283, 57.167),
    "atyrau": ("Атырау", 47.094, 51.924),
    "kostanay": ("Костанай", 53.214, 63.632),
    "petropavl": ("Петропавловск", 54.873, 69.143),
    "kyzylorda": ("Кызылорда", 44.853, 65.509),
    "taraz": ("Тараз", 42.900, 71.367),
    "oral": ("Уральск", 51.233, 51.367),
    "aktau": ("Актау", 43.651, 51.158),
    "ekibastuz": ("Экибастуз", 51.729, 75.322),
    "balkhash": ("Балхаш", 46.848, 74.995),
}

ALL_FEATURES = ["log_cams", "log_blh", "wind", "temp", "rh", "inversion", "hour_sin", "hour_cos", "heating"]

AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_URL = "https://api.open-meteo.com/v1/forecast"
WX_HIST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
WX_VARS = "temperature_2m,relative_humidity_2m,wind_speed_10m,boundary_layer_height,temperature_850hPa"


def get_json(url, params, headers=None, timeout=60, retries=6):
    """GET JSON с повторными попытками: сеть на хакатоне бывает нестабильной."""
    import time
    full = url + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(full, headers=headers or {"User-Agent": "TazaAua/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            wait = 3 * (attempt + 1)
            print(f"   сеть: {e.__class__.__name__}, повтор через {wait} с…", flush=True)
            time.sleep(wait)


def is_heating(t):
    m, d = int(t[5:7]), int(t[8:10])
    return 1 if (m >= 11 or m <= 3 or (m == 10 and d >= 15) or (m == 4 and d <= 15)) else 0


def features(h):
    """h: dict с ключами t ('YYYY-MM-DDTHH:MM'), pm25, temp, rh, wind, blh, t850."""
    hour = int(h["t"][11:13])
    blh = h.get("blh")
    if blh is None or (isinstance(blh, float) and math.isnan(blh)):
        blh = 200 if (hour >= 19 or hour <= 8) else 700

    def val(k, default):
        v = h.get(k)
        return default if v is None or (isinstance(v, float) and math.isnan(v)) else v

    temp, t850 = h.get("temp"), h.get("t850")
    inv = (t850 - temp) if (temp is not None and t850 is not None) else -6
    if isinstance(inv, float) and math.isnan(inv):
        inv = -6
    return {
        "log_cams": math.log1p(max(val("pm25", 0), 0)),
        "log_blh": math.log(max(blh, 20)),
        "wind": val("wind", 2),
        "temp": val("temp", 0),
        "rh": val("rh", 60),
        "inversion": inv,
        "hour_sin": math.sin(2 * math.pi * hour / 24),
        "hour_cos": math.cos(2 * math.pi * hour / 24),
        "heating": is_heating(h["t"]),
    }


def load_model(path=None):
    path = path or os.path.join(os.path.dirname(__file__), "model.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"trained": False, "features": ["log_cams", "log_blh", "wind", "inversion", "heating"],
            "mean": [0, 6.4, 3, -6, 0], "std": [1, 1, 1, 1, 1], "coef": [1, -0.12, -0.04, 0.03, 0.10],
            "intercept": 0, "blend": 1.0}


def ml_predict(h, model):
    f = features(h)
    y = model["intercept"] + sum(c * (f[n] - m) / s for n, c, m, s in
                                 zip(model["features"], model["coef"], model["mean"], model["std"]))
    pm = max(0.0, math.expm1(y))
    if "log_cams" not in model["features"] and h.get("pm25") is not None:
        pm = model.get("blend", 0.5) * pm + (1 - model.get("blend", 0.5)) * h["pm25"]
    return pm


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def stagnation(h):
    f = features(h)
    blh = math.exp(f["log_blh"])
    return (0.35 * clamp((800 - blh) / 700) + 0.25 * clamp((3 - f["wind"]) / 3)
            + 0.25 * clamp((f["inversion"] + 8) / 8) + 0.15 * f["heating"])


def risk_score(pm, h):
    return round(100 * (0.6 * clamp(pm / 75) + 0.4 * stagnation(h)))


def risk_label(r):
    return "низкий" if r < 30 else "умеренный" if r < 55 else "высокий" if r < 75 else "очень высокий"


def pm_category(pm):
    for lim, name in [(9, "хорошо"), (35.4, "умеренно"), (55.4, "вредно для чувствительных"),
                      (125.4, "вредно"), (225.4, "очень вредно")]:
        if pm <= lim:
            return name
    return "опасно"


def fetch_forecast(city_id, model=None):
    """Прогноз на 5 дней с ML и риском. Возвращает (hours, utc_offset_seconds)."""
    model = model or load_model()
    _, lat, lon = CITIES[city_id]
    aq = get_json(AQ_URL, {"latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": 5,
                           "hourly": "pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide"})
    wx = get_json(WX_URL, {"latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": 5,
                           "hourly": WX_VARS, "wind_speed_unit": "ms"})
    widx = {t: i for i, t in enumerate(wx["hourly"]["time"])}
    W = wx["hourly"]
    hours = []
    for i, t in enumerate(aq["hourly"]["time"]):
        j = widx.get(t)
        g = (lambda k: W[k][j] if j is not None else None)
        h = {"t": t, "pm25": aq["hourly"]["pm2_5"][i], "temp": g("temperature_2m"), "rh": g("relative_humidity_2m"),
             "wind": g("wind_speed_10m"), "blh": g("boundary_layer_height"), "t850": g("temperature_850hPa")}
        h["ml"] = ml_predict(h, model)
        h["risk"] = risk_score(h["ml"], h)
        hours.append(h)
    return hours, aq.get("utc_offset_seconds", 18000)

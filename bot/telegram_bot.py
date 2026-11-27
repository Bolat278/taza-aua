"""Telegram-бот Taza Aua: push-уведомления о смоге на телефон.

1) Создайте бота у @BotFather и получите токен.
2) Windows:  set TELEGRAM_BOT_TOKEN=123:ABC   |  macOS/Linux: export TELEGRAM_BOT_TOKEN=123:ABC
3) python bot/telegram_bot.py

Команды: /start, /city Алматы, /now, /forecast, /alerts on|off, /threshold 60
Бот проверяет прогноз каждые 30 минут и пишет подписчикам заранее, если риск смога превысит их порог.
Зависимостей нет, только стандартная библиотека Python.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ml"))
from smog_core import CITIES, fetch_forecast, load_model, pm_category, risk_label  # noqa: E402

TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
API = f"https://api.telegram.org/bot{TOKEN}/"
SUBS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "subscribers.json")
CHECK_EVERY = 30 * 60
MODEL = load_model()
_cache = {}


def tg(method, **params):
    data = urllib.parse.urlencode(params).encode()
    with urllib.request.urlopen(API + method, data=data, timeout=40) as r:
        return json.loads(r.read().decode())


def send(chat_id, text):
    try:
        tg("sendMessage", chat_id=chat_id, text=text, parse_mode="HTML")
    except Exception as e:  # noqa: BLE001
        print("send error:", e)


def load_subs():
    try:
        with open(SUBS_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_subs(s):
    with open(SUBS_FILE, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=2)


def find_city(text):
    t = text.strip().lower()
    for cid, (name, _, _) in CITIES.items():
        if t in (cid, name.lower()) or name.lower().startswith(t):
            return cid
    return None


def forecast(cid):
    """Кэш на 20 минут, чтобы не дёргать API на каждое сообщение."""
    c = _cache.get(cid)
    if c and time.time() - c[0] < 20 * 60:
        return c[1], c[2]
    hours, offset = fetch_forecast(cid, MODEL)
    _cache[cid] = (time.time(), hours, offset)
    return hours, offset


def now_index(hours, offset):
    key = time.strftime("%Y-%m-%dT%H:00", time.gmtime(time.time() + offset))
    for i, h in enumerate(hours):
        if h["t"] == key:
            return i
    return 0


def text_now(cid):
    hours, off = forecast(cid)
    i = now_index(hours, off)
    h = hours[i]
    nxt = hours[i:i + 24]
    peak = max(nxt, key=lambda x: x["risk"])
    return (f"<b>{CITIES[cid][0]}: сейчас</b>\n"
            f"PM2.5: <b>{h['ml']:.0f}</b> мкг/м³ ({pm_category(h['ml'])}), норма ВОЗ ×{h['ml'] / 15:.1f}\n"
            f"Риск смога: <b>{h['risk']}</b>/100 ({risk_label(h['risk'])})\n"
            f"Пик в ближайшие 24 ч: {peak['risk']}/100 в {peak['t'][11:16]} ({peak['t'][8:10]}.{peak['t'][5:7]})")


def text_forecast(cid):
    hours, _ = forecast(cid)
    days = {}
    for h in hours:
        days.setdefault(h["t"][:10], []).append(h)
    lines = [f"<b>{CITIES[cid][0]}: риск смога на 5 дней</b>"]
    for d, hs in list(days.items())[:5]:
        r = max(x["risk"] for x in hs)
        pm = sum(x["ml"] for x in hs) / len(hs)
        icon = "🟢" if r < 30 else "🟡" if r < 55 else "🟠" if r < 75 else "🔴"
        lines.append(f"{icon} {d[8:10]}.{d[5:7]}: риск {r}, PM2.5 ~{pm:.0f}")
    return "\n".join(lines)


HELP = ("Я Taza Aua 🌬 и заранее предупреждаю о смоге.\n\n"
        "/city Алматы: выбрать город\n/now: воздух сейчас\n/forecast: прогноз на 5 дней\n"
        "/alerts on|off: уведомления\n/threshold 60: порог риска (20–90)\n\n"
        "Города: " + ", ".join(v[0] for v in CITIES.values()))


def handle(msg, subs):
    chat = str(msg["chat"]["id"])
    text = (msg.get("text") or "").strip()
    s = subs.setdefault(chat, {"city": "almaty", "alerts": True, "thr": 60, "last": ""})
    cmd, _, arg = text.partition(" ")
    cmd = cmd.split("@")[0].lower()
    try:
        if cmd in ("/start", "/help"):
            send(chat, HELP)
        elif cmd == "/city":
            cid = find_city(arg) if arg else None
            if not cid:
                send(chat, "Не нашёл город. Пример: /city Астана")
            else:
                s["city"] = cid
                send(chat, f"Город: {CITIES[cid][0]} ✅\n\n" + text_now(cid))
        elif cmd == "/now":
            send(chat, text_now(s["city"]))
        elif cmd == "/forecast":
            send(chat, text_forecast(s["city"]))
        elif cmd == "/alerts":
            s["alerts"] = arg.strip().lower() != "off"
            send(chat, "Уведомления " + ("включены 🔔" if s["alerts"] else "выключены 🔕"))
        elif cmd == "/threshold":
            try:
                s["thr"] = max(20, min(90, int(arg)))
                send(chat, f"Порог риска: {s['thr']}")
            except ValueError:
                send(chat, "Пример: /threshold 60")
        elif find_city(text):
            s["city"] = find_city(text)
            send(chat, text_now(s["city"]))
        else:
            send(chat, HELP)
    except Exception as e:  # noqa: BLE001
        send(chat, "Не удалось получить данные, попробуйте позже.")
        print("handle error:", e)
    save_subs(subs)


def check_alerts(subs):
    for chat, s in subs.items():
        if not s.get("alerts"):
            continue
        try:
            hours, off = forecast(s["city"])
        except Exception as e:  # noqa: BLE001
            print("forecast error:", e)
            continue
        i = now_index(hours, off)
        hit = next((h for h in hours[i:i + 24] if h["risk"] >= s["thr"]), None)
        if not hit:
            continue
        key = f"{s['city']}{hit['t'][:10]}{s['thr']}"
        if s.get("last") == key:
            continue
        s["last"] = key
        send(chat, f"⚠️ <b>Смог: {CITIES[s['city']][0]}</b>\n"
                   f"{hit['t'][8:10]}.{hit['t'][5:7]} около {hit['t'][11:16]}: риск {hit['risk']}/100, "
                   f"PM2.5 ~{hit['ml']:.0f} мкг/м³.\nЗакройте окна заранее, перенесите спорт в помещение, "
                   f"на улице используйте респиратор N95/FFP2.")
    save_subs(subs)


def main():
    if not TOKEN:
        sys.exit("Задайте переменную окружения TELEGRAM_BOT_TOKEN (токен от @BotFather).")
    print("Taza Aua bot запущен. Ctrl+C для остановки.")
    subs, offset, last_check = load_subs(), 0, 0
    while True:
        try:
            upd = tg("getUpdates", offset=offset, timeout=25)
            for u in upd.get("result", []):
                offset = u["update_id"] + 1
                if "message" in u:
                    handle(u["message"], subs)
        except Exception as e:  # noqa: BLE001
            print("poll error:", e)
            time.sleep(5)
        if time.time() - last_check > CHECK_EVERY:
            check_alerts(subs)
            last_check = time.time()


if __name__ == "__main__":
    main()

import json, re, urllib.request
from playwright.sync_api import sync_playwright

s = chr(47)
TARGETS = [
    ("All Cups (VK)", f"https:{s}{s}cups.online{s}ru{s}contests"),
    ("Codenrock", f"https:{s}{s}codenrock.com{s}contests"),
    ("Олимпиада.ру (8 кл, Инф/ИИ)", f"https:{s}{s}olimpiada.ru{s}activities?type=any&class=8&subject=inf"),
]

def scrape_rf():
    raw_blocks = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        for name, url in TARGETS:
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=20000)
                page.wait_for_timeout(2500)
                txt = page.evaluate("() => document.body ? document.body.innerText : ''")
                clean = re.sub(r"\n{2,}", "\n", txt)[:3500]
                raw_blocks.append(f"=== ПЛОЩАДКА: {name} ({url}) ===\n{clean}")
                print(f"[RADAR-RF] Снято данных с {name}: {len(clean)} симв.")
            except Exception as e:
                print(f"[RADAR-RF] Ошибка {name}: {e}")
        browser.close()
    return "\n\n".join(raw_blocks)

def analyze_rf(dump_text: str) -> str:
    prompt = (
        "Ты стратег по принципу Парето для 14-летнего школьника из России (8 класс, Python, ИИ-агенты, ML-решатель, кибербезопасность). "
        "Проанализируй свежий текст с российских платформ (All Cups, Codenrock, Олимпиада.ру) и выбери ТОП-7 самых выгодных активных или ближайших соревнований/олимпиад/хакатонов. "
        "Отбрасывай те, где строго 18+ или уже закрыта регистрация. "
        "Выведи на русском чёткий список:\n"
        "1. [Площадка] Название | Что дают (приз / БВИ / стажировка) | Сроки | Почему выгодно зайти\n\n"
        + dump_text[:7500]
    )
    payload = json.dumps({"model": "qwen2.5-coder:7b", "prompt": prompt, "stream": False}).encode("utf-8")
    try:
        req = urllib.request.Request("http://localhost:11434/api/generate", data=payload, headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=90).read().decode("utf-8")).get("response", "")
    except Exception as e:
        return f"Ошибка Ollama ({e}). Сырой дамп сохранён в RF_DUMP.txt"

if __name__ == "__main__":
    print("[RADAR-RF] Запускаю сканер российских площадок...")
    dump = scrape_rf()
    open("RF_DUMP.txt", "w", encoding="utf-8").write(dump)
    print("[RADAR-RF] Анализирую выгоду через локальную Qwen2.5 (подожди 15-30 сек)...\n")
    res = analyze_rf(dump)
    print(res)
    open("RADAR_RF_TOP.md", "w", encoding="utf-8").write("# ТОП российских площадок (RADAR-RF)\n\n" + res)
    print("\n[RADAR-RF] Готово! Отчёт сохранён в C:\\Pareto_Pilot\\RADAR_RF_TOP.md")

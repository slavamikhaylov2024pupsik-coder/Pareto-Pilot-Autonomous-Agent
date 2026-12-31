import bot_browser

ws = "http://127.0.0.1:9223"
sl, sq = chr(47), chr(39)

def scan_devpost():
    url = f"https::{sl}{sl}devpost.com{sl}hackathons?themes%5B%5D=Machine+Learning%2FAI&status%5B%5D=open"
    p, br, tab = bot_browser.get_bot_page(url)
    tab.wait_for_timeout(4000)
    js = f"() => Array.from(document.querySelectorAll({sq}a{sq})).filter(a => a.href.includes({sq}.devpost.com{sq}) && !a.href.includes({sq}info.devpost{sq}) && !a.href.includes({sq}help.devpost{sq}) && a.innerText.trim().length > 25).slice(0,8).map(a => a.innerText.split(String.fromCharCode(10)).map(s=>s.trim()).filter(Boolean).join({sq} | {sq}) + {sq} :: {sq} + a.href)"
    items = tab.evaluate(js)
    tab.close()
    p.stop()
    return items

def scan_kaggle():
    url = f"https:{sl}{sl}www.kaggle.com{sl}competitions"
    p, br, tab = bot_browser.get_bot_page(url)
    tab.wait_for_timeout(4500)
    js = f"() => Array.from(document.querySelectorAll({sq}a[href*="/competitions/"]{sq})).filter(a => a.innerText.trim().length > 15).slice(0,8).map(a => a.innerText.split(String.fromCharCode(10)).map(s=>s.trim()).filter(Boolean).join({sq} | {sq}) + {sq} :: {sq} + a.href)"
    items = tab.evaluate(js)
    tab.close()
    p.stop()
    return items

def run_radar():
    dv = scan_devpost()
    kg = scan_kaggle()
    md = "# Live AI/ML Competitions & Hackathons Radar (2027)\n\n## Devpost AI/ML Hackathons\n" + "\n".join("- " + x for x in dv) + "\n\n## Kaggle Active Competitions\n" + "\n".join("- " + x for x in kg)
    open("RADAR_MAX.md", "w", encoding="utf-8").write(md)
    return len(dv), len(kg)

if __name__ == "__main__":
    d,ck = run_radar()
    print("RADAR_V2_OK: Devpost=", d, " Kaggle=", k)

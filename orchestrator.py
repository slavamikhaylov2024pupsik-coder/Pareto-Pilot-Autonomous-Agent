import hashlib, json, os, subprocess, urllib.request

STATE_FILE = "STATE.md"
INBOX_FILE = "INBOX_LOGS.txt"
GUARD_FILE = "retry_guard.json"
MAX_RETRIES = 4

def compress_log(raw_log):
    prompt = "Compress this error log. Keep ONLY: 1) Exception type & message, 2) File & line, 3) 3 lines of traceback. No intro:\n\n" + raw_log[-6000:]
    payload = json.dumps({"model": "qwen2.5-coder:7b", "prompt": prompt, "stream": False}).encode("utf-8")
    url = "http:" + chr(47) + chr(47) + "127.0.0.1:11434" + chr(47) + "api" + chr(47) + "generate"
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8")).get("response", "").strip()

def check_guard(sig):
    data = json.load(open(GUARD_FILE, encoding="utf-8")) if os.path.exists(GUARD_FILE) else {}
    h = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]
    cnt = data.get(h, 0) + 1
    data[h] = cnt
    json.dump(data, open(GUARD_FILE, "w", encoding="utf-8"), indent=2)
    return cnt <= MAX_RETRIES, cnt

def run_pipeline():
    if not os.path.exists(INBOX_FILE):
        return
    raw = open(INBOX_FILE, encoding="utf-8").read().strip()
    if not raw:
        return
    compact = compress_log(raw)
    ok, attempt = check_guard(compact)
    open(INBOX_FILE, "w", encoding="utf-8").write("")
    if not ok:
        open("ALERT_USER.txt", "a", encoding="utf-8").write(f"\n[GUARD_STOP] Repeated {attempt}x:\n{compact}\n")
        print("GUARD_STOP")
        return
    delta = f"Attempt {attempt}/{MAX_RETRIES}:\n{compact}\n"
    open("COMPRESSED_DELTA.txt", "w", encoding="utf-8").write(delta)
    env = os.environ.copy()
    env["PATH"] = r"C:\Pareto_Pilot\node_rt" + os.pathsep + env.get("PATH", "")
    gem_cmd = os.path.join(r"C:\Pareto_Pilot\node_rt", "gemini.cmd")
    if os.path.exists(gem_cmd):
        res = subprocess.run((gem_cmd, "-p", "Fix this issue based on STATE.md and error delta:\n" + delta), capture_output=True, text=True, env=env, timeout=60)
        open("CLI_LAST_OUT.txt", "w", encoding="utf-8").write(res.stdout + "\n" + res.stderr)
    print(f"PIPELINE_DONE ({attempt}/{MAX_RETRIES})")

if __name__ == "__main__":
    run_pipeline()

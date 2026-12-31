import os, time, zipfile, bot_browser
def fetch_kaggle_data(comp_slug, out_dir=r"C:\Pareto_Pilot"):
sl = chr(47)
url = comp_slug if comp_slug.startswith("http") else f"https:{sl}{sl}kaggle.com{sl}competitions{sl}{comp_slug}{sl}data"
p, br, tab = bot_browser.get_bot_page(url)
tab.wait_for_timeout(4000)
try:
with tab.expect_download(timeout=15000) as dl_info:
tab.get_by_role("button", name="Download All").click()
dl = dl_info.value
zip_path = os.path.join(out_dir, dl.suggested_filename)
dl.save_as(zip_path)
with zipfile.ZipFile(zip_path, "r") as zf:
zf.extractall(out_dir)
os.remove(zip_path)
print("KAGGLE_DATA_EXTRACTED:", out_dir)
except Exception as e:
print("KAGGLE_LOGIN_OR_RULES_NEEDED:", str(e)[:120])
tab.close()
p.stop()

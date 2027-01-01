import sys, PIL.ImageGrab as ig
def snap(mode="desk"):
	if mode == "web":
		import bot_browser
		p, br, tab = bot_browser.get_bot_page()
		tab.screenshot(path="screen.png")
		print("WEB_SNAP_OK:", tab.title(), tab.url)
		p.stop()
	else:
		img = ig.grab()
		img.save("screen.png")
		print("DESK_SNAP_OK:", img.size)
if len(sys.argv) > 1: snap(sys.argv[1])
else: snap()

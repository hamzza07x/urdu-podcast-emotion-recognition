"""Screenshot a page through the Chrome DevTools Protocol (no drivers)."""
import base64
import json
import sys
import time
import urllib.request

from websockets.sync.client import connect

URL = sys.argv[1]
OUT = sys.argv[2]
WAIT = sys.argv[3] if len(sys.argv) > 3 else ""
PORT = 9222


def cdp(ws, mid, method, params=None):
    ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
    while True:
        msg = json.loads(ws.recv())
        if msg.get("id") == mid:
            return msg


def main():
    req = urllib.request.Request(f"http://localhost:{PORT}/json/new?{URL}", method="PUT")
    tab = json.load(urllib.request.urlopen(req, timeout=10))
    with connect(tab["webSocketDebuggerUrl"], max_size=None) as ws:
        cdp(ws, 1, "Page.enable")
        cdp(ws, 3, "Emulation.setDeviceMetricsOverride",
            {"width": 1500, "height": 2400, "deviceScaleFactor": 1, "mobile": False})
        cdp(ws, 2, "Page.navigate", {"url": URL})
        text = ""
        for i in range(400):
            time.sleep(0.5)
            r = cdp(ws, 100 + i, "Runtime.evaluate",
                    {"expression": "document.body.innerText", "returnByValue": True})
            text = r.get("result", {}).get("result", {}).get("value", "") or ""
            if WAIT and WAIT in text:
                break
        print("body text chars:", len(text), "| contains wait text:", WAIT in text)
        # Expand the Streamlit sidebar if it auto-collapsed, and reset scroll.
        cdp(ws, 490, "Runtime.evaluate", {"expression":
            "document.querySelector('[data-testid=\"stSidebarCollapsedControl\"] button')?.click();"
            "window.scrollTo(0,0);"})
        time.sleep(2)
        shot = cdp(ws, 500, "Page.captureScreenshot",
                   {"format": "png", "captureBeyondViewport": False})
        data = base64.b64decode(shot["result"]["data"])
        with open(OUT, "wb") as f:
            f.write(data)
        print("wrote", OUT, len(data), "bytes")


if __name__ == "__main__":
    main()

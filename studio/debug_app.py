from __future__ import annotations

from flask import Flask, render_template_string

app = Flask(__name__)

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LTX-2.3 Spatial Upscaler Tests</title>
<style>
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#101319;color:#e8edf5}
body{margin:0;padding:30px 18px}.wrap{max-width:900px;margin:auto}
.panel{background:#191f29;border:1px solid #303a49;border-radius:13px;padding:20px;margin:16px 0}
.sub,.note{color:#9ba8b8;line-height:1.5}.note{font-size:12px}
h1{font-size:25px;margin:0 0 8px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d1117;padding:16px;border-radius:8px;min-height:70px}
button{background:#d8e5f6;color:#17202c;border:0;border-radius:8px;padding:10px 14px;font-weight:700;cursor:pointer}
</style>
</head>
<body><main class="wrap">
<h1>LTX-2.3 · Spatial Upscaler Test Bench</h1>
<p class="sub">Isolated testing with pre-generated video. T2V and I2V generation engines and sampler are not part of this test bench.</p>
<section class="panel">
<strong>Test bench reset</strong>
<p class="note">Previous Gemma, connector, sampler, and VAE diagnostic controls have been removed. The next test workflow will be added here for the native LTX-2.3 2× spatial latent upscaler using an existing video as input.</p>
<p class="note">No generation or upscaling runs are exposed yet.</p>
</section>
<section class="panel">
<strong>Report</strong>
<pre id="report">Ready for spatial upscaler test implementation.</pre>
<button type="button" onclick="navigator.clipboard.writeText(document.getElementById('report').textContent)">Copy all</button>
</section>
</main></body></html>
"""


@app.get("/")
def index():
    return render_template_string(PAGE)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5555, debug=False, threaded=True)

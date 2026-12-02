import pathlib
root = pathlib.Path(__file__).parent
html = (root/"src/index.template.html").read_text().replace("/*DSP*/", (root/"src/dsp.js").read_text())
(root/"index.html").write_text(html)
print("index.html", len(html), "bytes")

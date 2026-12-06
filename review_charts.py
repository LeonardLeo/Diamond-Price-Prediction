"""Validate README paths and rendered analytical images."""
from pathlib import Path
import re,base64,xml.etree.ElementTree as ET
from PIL import Image
root=Path(__file__).resolve().parent
for path in re.findall(r"\]\(([^)]+)\)",(root/"README.md").read_text()):
    if not path.startswith(("https://","http://","#")):assert (root/path).exists(),path
ET.parse(root/"docs/model-comparison.svg")
for p in sorted((root/"results").glob("*.png")):
    with Image.open(p) as img:
        img.verify()
    with Image.open(p) as img:
        assert img.width>900 and img.height>500
        img.thumbnail((950,650))
        from io import BytesIO
        buffer=BytesIO();img.convert("RGB").save(buffer,format="JPEG",quality=80)
        data=base64.b64encode(buffer.getvalue()).decode()
        for i in range(0,len(data),6000):print("CHART_"+p.stem+"_"+str(i//6000)+" "+data[i:i+6000])
print("Documentation and image checks passed")

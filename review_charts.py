"""Check local documentation paths and generated visual assets."""
from pathlib import Path
from urllib.parse import unquote
import re
from PIL import Image

root=Path(__file__).resolve().parent
readme=(root/"README.md").read_text(encoding="utf-8")
for target in re.findall(r"\]\(([^)]+)\)",readme):
    if target.startswith(("https://","http://","#")):
        continue
    path=root/unquote(target.split("#",1)[0])
    assert path.is_file(),target
    if path.suffix.lower() in {".jpg",".jpeg",".png"}:
        with Image.open(path) as img:
            img.verify()

for p in sorted((root/"results").glob("*.png")):
    with Image.open(p) as img:
        img.verify()
    with Image.open(p) as img:
        assert img.width>900 and img.height>500
for device in ("desktop","mobile"):
    for view in ("cells","models","bands"):
        path=root/"docs/screenshots"/f"{device}-{view}.jpg"
        generated=root/"results"/f"lens_{device}_{view}.jpg"
        with Image.open(path) as img:
            assert img.width==(1366 if device=="desktop" else 390),path
            img.verify()
        with Image.open(generated) as img:
            img.verify()
assert (root/"results/price_lens.html").is_file()
print("Documentation and image checks passed")

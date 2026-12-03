"""Optional model download; no installation or download happens on Unity Play."""
from pathlib import Path
import zipfile
import urllib.request

root=Path(__file__).resolve().parents[1]/"Models"
root.mkdir(exist_ok=True)
archive=root/"vosk-small-en-us.zip"
url="https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
print("Downloading the optional Vosk small English model (Apache 2.0)...")
urllib.request.urlretrieve(url,archive)
with zipfile.ZipFile(archive) as z:
    for member in z.infolist():
        if not (root/member.filename).resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid model archive path")
    z.extractall(root)
archive.unlink()
print(root/"vosk-model-small-en-us-0.15")

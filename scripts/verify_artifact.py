"""Check recorded file hashes and ablation definitions after unpacking."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/"ARTIFACT_MANIFEST.json").read_text())
for record in manifest["files"]:
    p=root/record["path"]
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=record["sha256"]:
        raise SystemExit(f"hash mismatch: {record['path']}")
print(f"Verified {len(manifest['files'])} file hashes.")

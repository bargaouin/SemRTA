import argparse,csv,wave
from pathlib import Path
from semrta.io import read_jsonl,write_jsonl,digest
p=argparse.ArgumentParser(description="Create a real-recording manifest without inventing audio or labels")
p.add_argument("--data",required=True)
p.add_argument("--csv",required=True)
p.add_argument("--output",required=True)
args=p.parse_args()
known={r["id"]:r for r in read_jsonl(args.data)}
csvpath=Path(args.csv).resolve()
records=list(csv.DictReader(csvpath.open()))
if not records:
    raise SystemExit("The recording CSV is empty; add actual WAV recordings first.")
rows=[]
for record in records:
    if record["base_id"] not in known:
        raise ValueError("unknown source command ID")
    wav=Path(record["wav"])
    if not wav.is_absolute():
        wav=csvpath.parent/wav
    with wave.open(str(wav),"rb") as f:
        rate=f.getframerate()
    rows.append({"id":record["id"],"base_id":record["base_id"],"wav":str(wav.resolve()),
                 "wav_sha256":digest(wav),"sample_rate":rate,"speaker_id":record["speaker_id"],
                 "evidence_level":"human_real_asr"})
if len({r["id"] for r in rows})!=len(rows):
    raise ValueError("duplicate recording IDs")
write_jsonl(args.output,rows)

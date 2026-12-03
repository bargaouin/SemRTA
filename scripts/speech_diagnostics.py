"""Measure speech/contract errors from actual ASR outputs, without editing them."""
import argparse,re
from pathlib import Path
from collections import defaultdict
import numpy as np
from semrta.io import read_jsonl,save_json
from semrta.contracts import Contract,parse
from semrta.uncertainty import compile_candidates,true_label,BOTTOM
from semrta.reporting import write_csv

def edit_distance(a,b):
    previous=list(range(len(b)+1))
    for i,left in enumerate(a,1):
        current=[i]
        for j,right in enumerate(b,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(left!=right)))
        previous=current
    return previous[-1]

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--data",required=True)
p.add_argument("--output",required=True)
args=p.parse_args()
rows=read_jsonl(args.data)
if not rows or any(r["evidence_level"]=="controlled_transcript" for r in rows):
    raise SystemExit("Speech diagnostics require actual ASR output, not controlled transcript perturbations")
diagnostics=[]
for r in rows:
    truth=Contract.from_dict(r["truth"])
    c=compile_candidates(r)
    first=r["hypotheses"][0] if r["hypotheses"] else {"text":""}
    try:
        top=Contract.from_dict(first["contract"]) if "contract" in first else parse(first["text"])
    except (ValueError,TypeError,KeyError):
        top=None
    ref=re.findall(r"[\w']+",r["command"].lower())
    hyp=re.findall(r"[\w']+",first["text"].lower())
    diagnostics.append({"id":r["id"],"group_id":r["group_id"],"split":r["split"],"family":r["family"],
        "voice":r.get("audio",{}).get("voice",r.get("audio",{}).get("speaker_id","unknown")),
        "snr_db":r.get("audio",{}).get("snr_db","recorded"),
        "word_edits":edit_distance(ref,hyp),"reference_words":len(ref),
        "asr_top1_invalid":int(top is None),"asr_top1_contract_error":int(top!=truth),
        "compiled_top1_contract_error":int(not c.contracts or c.contracts[0]!=truth),
        "candidate_recall":int(true_label(r,c)!=BOTTOM),"distinct_contracts":len(c.contracts),
        "lost_forbidden_zone":int(top is not None and not set(truth.forbidden).issubset(top.forbidden)),
        "wrong_destination":int(top is not None and top.goal!=truth.goal)})
out=Path(args.output)
out.mkdir(parents=True,exist_ok=True)
write_csv(out/"speech_record_diagnostics.csv",diagnostics)
aggregates=[]
for split in sorted({r["split"] for r in diagnostics}):
    for snr in sorted({str(r["snr_db"]) for r in diagnostics}):
        rr=[r for r in diagnostics if r["split"]==split and str(r["snr_db"])==snr]
        if not rr:
            continue
        aggregates.append({"split":split,"snr_db":snr,"n_records":len(rr),"n_groups":len({r["group_id"] for r in rr}),
            "wer":sum(r["word_edits"] for r in rr)/max(1,sum(r["reference_words"] for r in rr)),
            **{k:float(np.mean([r[k] for r in rr])) for k in ("asr_top1_invalid","asr_top1_contract_error",
              "compiled_top1_contract_error","candidate_recall","lost_forbidden_zone","wrong_destination")}})
write_csv(out/"speech_by_split_snr.csv",aggregates)
save_json(out/"speech_diagnostics_protocol.json",{"source":args.data,"word_tokenization":"lowercase word/apostrophe regex; no semantic normalization",
    "denominators":"rates per recording; lost-zone rate includes all recordings, not only zone-bearing commands",
    "claim_scope":"descriptive recording-level diagnostics; repeated voices/noise are not independent groups"})

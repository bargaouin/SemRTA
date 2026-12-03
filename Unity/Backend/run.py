#!/usr/bin/env python3
"""CLI, local-file Unity bridge, and reproducible simulation benchmark."""
import argparse
import csv
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
from semrta import (Calibrator, Episode, atomic_json, grammar_extract,
                    probabilities, person_at, world)
from cases import examples, synthetic_split
from kinematics import Arm
from frontends import recognize_wav, llm_extractor

ROOT=Path(__file__).resolve().parents[1]


def default_calibrator():
    p=Path(os.environ.get("SEMRTA_CALIBRATION_PATH",str(ROOT/"Examples/calibration_synthetic.json")))
    if p.exists():return Calibrator(json.loads(p.read_text()))
    cal=Calibrator.fit(synthetic_split("train-",160,120),synthetic_split("cal-",80,121),world())
    atomic_json(p,cal.model)
    return cal


def make_episode(item,method="semrta",cal=None,extractor=grammar_extract,profile="synthetic-replay-v1"):
    w=world()
    if item.get("blocked_goal"):w["stations"]["D"]=[0.05,0.35]
    hypotheses=item["hypotheses"]
    if method=="one_best":
        try:cs=[extractor(hypotheses[0]["text"],w)]
        except (ValueError,KeyError,IndexError):cs=[]
        missing=False;scope="1-best baseline; no set calibration"
    elif method=="all_candidates":
        cs,_,features=probabilities(hypotheses,w,extractor);cs=list(cs.values())
        missing=not cs or features[2]>1e-12;scope="All candidates; no calibration"
    else:
        cs,missing,scope=(cal or default_calibrator()).select(hypotheses,w,profile,extractor)
    truth=grammar_extract(item["truth"],w) if item.get("truth") else None
    ep=Episode(w,cs,missing,method,truth)
    return ep,scope,missing


def save_episode(ep,path,extra=None):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    atomic_json(path/"summary.json",{**ep.summary(),**(extra or {})})
    if ep.trace:
        with (path/"trace.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(ep.trace[0]));writer.writeheader();writer.writerows(ep.trace)


def benchmark(out):
    cal=default_calibrator();results=[];out=Path(out)
    for item in examples():
        for method in ("semrta","one_best","all_candidates","collapse"):
            ep,scope,missing=make_episode(item,method,cal)
            arm=Arm();max_ik=0.;steps=0
            arm.solve([ep.p[0],ep.w["height"],ep.p[1]],300)
            for _ in range(1500):
                if ep.status in ("clarify","arrived","stop"):break
                ep.step();_,error,_=arm.solve([ep.p[0],ep.w["height"],ep.p[1]])
                max_ik=max(max_ik,error);steps+=1
                if error>0.001:
                    ep.status="ik_error";break
            row={"case":item["id"],"method":method,**ep.summary(),"max_ik_error_m":max_ik,
                 "calibration":scope,"missing_label_retained":missing,"steps":steps}
            results.append(row);save_episode(ep,out/item["id"]/method,row)
            print(item["id"],method,ep.status,"violations",row["violations"],"IK",round(max_ik,8),flush=True)
    held=synthetic_split("test-",80,122);covered=0;recall=0;nota=0
    for item in held:
        cs,missing,_=cal.select(item["hypotheses"],world(),"synthetic-replay-v1")
        true=grammar_extract(item["truth"],world())
        candidates,_,_=probabilities(item["hypotheses"],world())
        present=true.key in candidates
        recall+=int(present)
        covered+=int(true in cs if present else missing)
        nota+=int(missing)
    report={"version":"1.0","data":"synthetic ASR replay fixtures, not recordings",
            "n_episodes":len(results),"episodes":results,
            "calibration":{"alpha":cal.model["alpha"],"q":cal.model["q"],"n_calibration":cal.model["n"],
                           "test_groups":len(held),"empirical_coverage":covered/len(held),
                           "candidate_recall":recall/len(held),"none_of_above_rate":nota/len(held),
                           "scope":"Synthetic development distribution only; not a real-speech safety result"}}
    atomic_json(out/"benchmark.json",report)
    return report


class Bridge:
    def __init__(self,exchange):
        self.exchange=Path(exchange).resolve();self.exchange.mkdir(parents=True,exist_ok=True)
        self.cal=default_calibrator();self.ep=None;self.scope="";self.hypotheses=[]
        self.last_nonce="";self.error="";self.arm=Arm();self.case_id="";self.selected_missing=False
        w=world()
        self.joints,self.ik_error,self.measured=self.arm.solve([w["start"][0],w["height"],w["start"][1]],300)
        self.ticks=0

    def command(self,c):
        kind=c.get("kind","run")
        if kind=="reset":
            self.ep=None;self.arm=Arm();self.error="";self.scope="";self.hypotheses=[];self.selected_missing=False
            w=world()
            self.joints,self.ik_error,self.measured=self.arm.solve([w["start"][0],w["height"],w["start"][1]],300)
            return
        if kind=="pause" and self.ep and self.ep.status in ("running","waiting","wait"):
            self.ep.status="paused";return
        if kind=="resume" and self.ep and self.ep.status=="paused":
            self.ep._configure(self.selected_missing);return
        if kind in ("pause","resume"):return
        if kind=="answer" and self.ep:
            answer=c.get("text","").upper().strip()
            cs=[x for x in self.ep.contracts if x.goal==answer]
            if not cs or self.selected_missing or (self.ep.method=="collapse" and len(cs)>1):
                raise ValueError("Please enter the complete intended command in the text field and Run; a missing reading cannot be resolved by a destination alone.")
            self.ep=Episode(self.ep.w,cs,False,truth=self.ep.truth)
            self.scope+="; destination explicitly confirmed by operator"
            self.arm=Arm();return
        self.case_id=c.get("case_id","")
        if self.ep:self.ep.status="processing"
        extractor=llm_extractor if c.get("extractor")=="llm" else grammar_extract
        profile="synthetic-replay-v1"
        if kind=="audio":
            audio=Path(c["audio_path"]).resolve()
            if not audio.is_relative_to(self.exchange):raise ValueError("Audio must be in the local Exchange directory")
            model=os.environ.get("SEMRTA_VOSK_MODEL",str(ROOT/"Models/vosk-model-small-en-us-0.15"))
            self.hypotheses=recognize_wav(audio,model)
            item={"hypotheses":self.hypotheses};profile=("vosk-closed-command-v1" if os.environ.get("SEMRTA_VOSK_GRAMMAR","1")=="1" else "vosk-open-v1")
        elif self.case_id:
            item=next(x for x in examples() if x["id"]==self.case_id);self.hypotheses=item["hypotheses"]
        else:
            self.hypotheses=[{"text":c.get("text",""),"score":0.0}]
            item={"hypotheses":self.hypotheses};profile="typed-input-v1"
        self.ep,self.scope,self.selected_missing=make_episode(item,c.get("method","semrta"),self.cal,extractor,profile)
        self.arm=Arm();self.error="";self.ticks=0
        self.joints,self.ik_error,self.measured=self.arm.solve([self.ep.p[0],self.ep.w["height"],self.ep.p[1]],300)

    def state(self):
        w=self.ep.w if self.ep else world();q,_=person_at(self.ep.t if self.ep else 0.)
        safety=self.ep.safety if self.ep else None
        return {"mode":"VIRTUAL_ONLY", "timestamp":time.time(),"nonce":self.last_nonce,
                "status":self.ep.status if self.ep else "ready", "question":self.ep.question if self.ep else "",
                "error":self.error,"calibration":self.scope,"case_id":self.case_id,
                "time":self.ep.t if self.ep else 0.,"height":w["height"],
                "tcp":[float(x) for x in (self.ep.p if self.ep else w["start"])],
                "person":[float(x) for x in q],"joints":self.joints,"model_tcp":self.measured,
                "ik_error":self.ik_error,"max_speed":self.ep.max_speed if self.ep else 0.,
                "forbidden":safety["forbid"] if safety else [],
                "path":[{"x":float(p[0]),"z":float(p[1])} for p in (self.ep.route if self.ep else [])],
                "trail":[{"x":r["x"],"z":r["z"]} for r in (self.ep.trace[-2500::3] if self.ep else [])],
                "stations":[{"id":k,"x":p[0],"z":p[1]} for k,p in w["stations"].items()],
                "zones":[{"id":k,"rect":v} for k,v in w["zones"].items()],
                "hypotheses":[x["text"] for x in self.hypotheses],
                "contracts":[{"goal":x.goal,"after":x.after,"forbid":list(x.forbid),
                              "speed":dict(x.vmax)["*"],"near_speed":dict(x.vmax).get("near:human",dict(x.vmax)["*"])} for x in (self.ep.contracts if self.ep else [])],
                "missing":self.selected_missing,"events":sorted(self.ep.events) if self.ep else [],
                "violations":sorted(set(self.ep.violations)) if self.ep else []}

    def serve(self):
        print("SemRTA local virtual simulation. NO ROBOT NETWORK INTERFACE.",flush=True)
        while True:
            start=time.monotonic();path=self.exchange/"command.json"
            if path.exists():
                try:
                    c=json.loads(path.read_text());nonce=c.get("nonce","")
                    if nonce and nonce!=self.last_nonce:
                        self.last_nonce=nonce;self.command(c)
                except Exception as ex:
                    self.error=str(ex)
                    if self.ep:
                        self.ep.status="error"
                        self.ep.question="Command processing failed. Correct the input and run it again."
                    traceback.print_exc()
            if self.ep and self.ep.status not in ("clarify","paused","arrived","stop","ik_error","error","processing"):
                self.ep.step()
                self.joints,self.ik_error,self.measured=self.arm.solve([self.ep.p[0],self.ep.w["height"],self.ep.p[1]])
                if self.ik_error>0.001:
                    self.ep.status="ik_error";self.error="Virtual IK failed; experiment held."
                self.ticks+=1
                if self.ep.status=="arrived" or self.ticks%100==0:
                    save_episode(self.ep,ROOT/"Results/interactive",{"max_ik_error_m":self.ik_error,"calibration":self.scope})
            atomic_json(self.exchange/"state.json",self.state())
            time.sleep(max(0.,0.02-(time.monotonic()-start)))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    a=sub.add_parser("serve");a.add_argument("--exchange",default=str(ROOT/"Exchange"))
    a=sub.add_parser("benchmark");a.add_argument("--out",default=str(ROOT/"Results/benchmark"))
    a=sub.add_parser("audio");a.add_argument("wav");a.add_argument("--model",required=True);a.add_argument("--extractor",choices=["grammar","llm"],default="grammar")
    a.add_argument("--out",default=str(ROOT/"Results/audio"))
    a=sub.add_parser("calibrate");a.add_argument("--train",required=True);a.add_argument("--calibration",required=True);a.add_argument("--out",required=True);a.add_argument("--alpha",type=float,default=.1);a.add_argument("--profile",required=True);a.add_argument("--extractor",choices=["grammar","llm"],default="grammar")
    args=p.parse_args()
    if args.cmd=="serve":Bridge(args.exchange).serve()
    elif args.cmd=="benchmark":benchmark(args.out)
    elif args.cmd=="calibrate":
        train=json.loads(Path(args.train).read_text());cal=json.loads(Path(args.calibration).read_text())
        model=Calibrator.fit(train,cal,world(),args.alpha,args.profile,llm_extractor if args.extractor=="llm" else grammar_extract);atomic_json(args.out,model.model)
    elif args.cmd=="audio":
        hs=recognize_wav(args.wav,args.model)
        ep,scope,missing=make_episode({"hypotheses":hs},cal=default_calibrator(),
                                    extractor=llm_extractor if args.extractor=="llm" else grammar_extract,
                                    profile=("vosk-closed-command-v1" if os.environ.get("SEMRTA_VOSK_GRAMMAR","1")=="1" else "vosk-open-v1"))
        for _ in range(1500):
            if ep.status in ("clarify","arrived","stop"):break
            ep.step()
        save_episode(ep,args.out,{"hypotheses":hs,"calibration":scope,"missing_label_retained":missing})
        print(json.dumps({"hypotheses":hs,**ep.summary(),"calibration":scope},indent=2))


if __name__=="__main__":main()

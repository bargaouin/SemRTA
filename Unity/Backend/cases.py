"""Clearly labelled ASR replay fixtures and independent synthetic split groups."""
import random


def h(text,score=0.,no_speech=0.):
    return {"text":text,"score":score,"no_speech":no_speech}


def examples():
    return [
        {"id":"negation","name":"Dropped NOT: keep bay 4 forbidden",
         "truth":"Go to station D and do not enter bay four",
         "hypotheses":[h("Go to station D and do enter bay four",0),h("Go to station D and do not enter bay four",-.12)]},
        {"id":"ambiguity","name":"B versus D: ask first",
         "truth":"Go to station D",
         "hypotheses":[h("Go to station D",0),h("Go to station B",-.1)]},
        {"id":"slow","name":"Slow down near the moving virtual person",
         "truth":"Slow down near the human and go to station G",
         "hypotheses":[h("Slow down near the human and go to station G",0)]},
        {"id":"temporal","name":"Wait until the person leaves bay 2",
         "truth":"After the human leaves bay two go to station G",
         "hypotheses":[h("After the human leaves bay two go to station G",0)]},
        {"id":"missing","name":"Missing reading: request a repeat",
         "truth":"Go to station D",
         "hypotheses":[h("purple sandwich sideways",-25,.92)]},
        {"id":"plain","name":"Unambiguous move to station E",
         "truth":"Go to station E","hypotheses":[h("Go to station E",0)]},
        {"id":"blocked","name":"Destination inside a forbidden region",
         "truth":"Go to station D and do not enter bay four",
         "hypotheses":[h("Go to station D and do not enter bay four",0)],"blocked_goal":True},
    ]


def synthetic_split(prefix,n,seed):
    rng=random.Random(seed);rows=[]
    for i in range(n):
        station=rng.choice(list("BDEGPT"));other=rng.choice([s for s in "BDEGPT" if s!=station])
        truth="Go to station "+station
        kind=i%4
        if kind==0:
            hypotheses=[h(truth,rng.uniform(-1,.1))]
        elif kind==1:
            hypotheses=[h(truth,0),h("Go to station "+other,rng.uniform(-.4,0))]
        elif kind==2:
            truth+=" and do not enter bay four"
            hypotheses=[h("Go to station "+station+" and do enter bay four",0),h(truth,rng.uniform(-.4,0))]
        else:
            hypotheses=[h("unrecognized speech",rng.uniform(-28,-20),rng.uniform(.7,1.))]
        rows.append({"group":prefix+str(i),"truth":truth,"hypotheses":hypotheses})
    return rows

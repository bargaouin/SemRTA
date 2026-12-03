"""Developer-only reproducible synthetic speech; not human recordings.

Optional dependency: espeakng-loader==0.2.4. Never runs on Unity Play.
"""
import ctypes
from pathlib import Path
import wave
import subprocess
import espeakng_loader

root=Path(__file__).resolve().parents[1]
lib=espeakng_loader.load_library()
lib.espeak_Initialize.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_char_p,ctypes.c_int]
rate=lib.espeak_Initialize(2,0,str(Path(espeakng_loader.get_data_path()).parent).encode(),0)
if rate<=0:raise RuntimeError("speech synthesis initialization failed")
chunks=[]
CALLBACK=ctypes.CFUNCTYPE(ctypes.c_int,ctypes.POINTER(ctypes.c_short),ctypes.c_int,ctypes.c_void_p)
@CALLBACK
def callback(samples,count,events):
    if samples and count:chunks.append(ctypes.string_at(samples,count*2))
    return 0
lib.espeak_SetSynthCallback(callback)
lib.espeak_SetVoiceByName(b"en-us")
lib.espeak_SetParameter(1,145,0)
items={"move_d":"Go to station D.","avoid_bay4":"Go to station D and do not enter bay four.",
       "slow_near_person":"Slow down near the human and go to station E.",
       "wait_person":"After the human leaves bay two, go to station G.","move_b":"Go to station B."}
out=root/"Examples/audio";out.mkdir(parents=True,exist_ok=True)
for name,text in items.items():
    chunks.clear();data=text.encode()+b"\0"
    lib.espeak_Synth(ctypes.c_char_p(data),len(data),0,1,0,1,None,None)
    lib.espeak_Synchronize()
    original=out/(name+"_22050.wav")
    with wave.open(str(original),"wb") as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(rate);f.writeframes(b"".join(chunks))
    subprocess.run(["ffmpeg","-loglevel","error","-y","-i",str(original),"-ar","16000",str(out/(name+".wav"))],check=True)
    original.unlink();print(name,text)

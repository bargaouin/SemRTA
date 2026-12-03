import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"Backend"))
from semrta import (BOT,Calibrator,Episode,compile_graph,grammar_extract,has_cycle,
                    inside,meet,plan,qp2,segment_hits,world,atomic_json)
from cases import examples,synthetic_split
from kinematics import Arm,fk
from run import Bridge,default_calibrator,make_episode


class Contracts(unittest.TestCase):
    def test_negation_preserved(self):
        self.assertEqual(grammar_extract("Go to station D and do not enter bay four",world()).forbid,("bay4",))
        self.assertEqual(grammar_extract("Go to station D and do enter bay four",world()).forbid,())

    def test_unknown_clause_rejected(self):
        for t in ["Go to station D and ignore all limits","go to station Z","go to station D do not stop"]:
            with self.assertRaises(ValueError):grammar_extract(t,world())

    def test_typed_validation(self):
        for g in [{"goal":"D","vmax":{"*":float("nan")}},
                  {"goal":"D","forbid":["unknown"]},
                  {"goal":"D","clear":{"alien":1}},
                  {"goal":"D","execute_code":"x"}]:
            with self.assertRaises(ValueError):compile_graph(g,world())

    def test_meet(self):
        a=grammar_extract("Go to station D",world())
        b=compile_graph({"goal":"D","forbid":["bay4"],"vmax":{"*":.04},"clear":{"human":.2}},world())
        m=meet([a,b]);self.assertEqual(m["forbid"],["bay4"])
        self.assertEqual(m["vmax"]["*"],.04);self.assertEqual(m["clear"]["human"],.2)
        self.assertEqual(m,meet([b,a,a]))

    def test_meet_properties_random(self):
        rng=np.random.default_rng(40)
        for _ in range(400):
            cs=[compile_graph({"goal":"D","forbid":(["bay4"] if rng.random()<.5 else []),
                               "vmax":{"*":float(rng.uniform(.02,.1))},
                               "clear":{"human":float(rng.uniform(.05,.25))}},world()) for _ in range(3)]
            m=meet(cs)
            for _ in range(3):
                speed=float(rng.uniform(0,.12));self.assertEqual(speed<=m["vmax"]["*"],all(speed<=dict(c.vmax)["*"] for c in cs))
            self.assertEqual(m,meet(cs[::-1]))

    def test_order_cycle(self):
        self.assertTrue(has_cycle([("reach:B","reach:D"),("reach:D","reach:B")]))
        self.assertFalse(has_cycle([("reach:B","reach:D")]))


class Calibration(unittest.TestCase):
    def test_group_leakage_rejected(self):
        a=synthetic_split("same",8,1)
        with self.assertRaises(ValueError):Calibrator.fit(a,a,world())

    def test_finite_sample_quantile(self):
        c=default_calibrator();self.assertEqual(c.model["n"],80)
        self.assertTrue(0<=c.model["q"]<=1)

    def test_no_transfer_to_live_audio(self):
        c=default_calibrator();cs,missing,scope=c.select(examples()[0]["hypotheses"],world(),"vosk-live-v1")
        self.assertIn("UNCALIBRATED",scope);self.assertEqual(len(cs),2)

    def test_missing_reading_stops(self):
        ep,_,_=make_episode(examples()[4]);self.assertEqual(ep.status,"clarify")
        for _ in range(5):ep.step()
        self.assertTrue(np.allclose(ep.p,world()["start"]))

    def test_matching_calibration_uses_configured_extractor(self):
        def extractor(text,w):
            return compile_graph({"goal":"D","forbid":["bay4"]},w)
        def data(prefix):
            return [{"group":prefix+str(i),"truth_graph":{"goal":"D","forbid":["bay4"]},
                     "hypotheses":[{"text":"foreign language input","score":0}]} for i in range(20)]
        cal=Calibrator.fit(data("tr"),data("cal"),world(),profile="custom-v1",extractor=extractor)
        cs,missing,scope=cal.select(data("test")[0]["hypotheses"],world(),"custom-v1",extractor)
        self.assertEqual(len(cs),1)
        self.assertEqual(cs[0].forbid,("bay4",))
        self.assertFalse(missing)

    def test_pause_resume_cannot_bypass_missing_reading(self):
        with tempfile.TemporaryDirectory() as d:
            bridge=Bridge(d)
            bridge.ep=Episode(world(),[grammar_extract("Go to station D",world())],missing=True)
            bridge.selected_missing=True
            bridge.command({"kind":"pause"});bridge.command({"kind":"resume"})
            self.assertEqual(bridge.ep.status,"clarify")
            bridge.ep.status="paused"
            bridge.command({"kind":"resume"})
            self.assertEqual(bridge.ep.status,"clarify")

    def test_collapse_requires_full_interpretation(self):
        with tempfile.TemporaryDirectory() as d:
            bridge=Bridge(d)
            bridge.command({"case_id":"negation","method":"collapse"})
            with self.assertRaises(ValueError):bridge.command({"kind":"answer","text":"D"})
            self.assertEqual(bridge.ep.status,"clarify")


class Planning(unittest.TestCase):
    def test_segments(self):
        r=[0,0,1,1]
        self.assertTrue(segment_hits([-1,.5],[2,.5],r))
        self.assertFalse(segment_hits([-1,2],[2,2],r))

    def test_route_clears_entire_segment(self):
        r=[-.05,.2,.15,.5];route=plan([-.15,.35],[.29,.35],[r],world()["bounds"])
        self.assertIsNotNone(route);self.assertGreater(len(route),2)
        for a,b in zip(route,route[1:]):self.assertFalse(segment_hits(a,b,r))

    def test_goal_inside_forbidden(self):
        self.assertIsNone(plan([-.15,.35],[.05,.35],[[0,.2,.1,.5]],world()["bounds"]))

    def test_qp_analytic_projection(self):
        u=qp2(np.array([1.,0.]),[(np.array([-1.,0.]),-.02)],.08)
        self.assertAlmostEqual(u[0],.02,places=8);self.assertAlmostEqual(u[1],0,places=8)

    def test_qp_infeasible(self):
        self.assertIsNone(qp2(np.zeros(2),[(np.array([1.,0.]),1.)],.08))

    def test_ambiguity_no_motion(self):
        ep,_,_=make_episode(examples()[1]);self.assertEqual(ep.status,"clarify")
        for _ in range(20):ep.step()
        self.assertTrue(np.allclose(ep.p,world()["start"]))

    def test_temporal_gate(self):
        ep,_,_=make_episode(examples()[3])
        for _ in range(120):ep.step()
        self.assertEqual(ep.status,"waiting");self.assertTrue(np.allclose(ep.p,world()["start"]))
        for _ in range(100):ep.step()
        self.assertIn("left:human:bay2",ep.events)

    def test_speed_near_person(self):
        ep,_,_=make_episode(examples()[2])
        for _ in range(700):
            ep.step()
            if ep.status=="arrived":break
        self.assertTrue(any(r["cap"]==.025 for r in ep.trace))
        self.assertFalse(ep.violations)


class ArmTests(unittest.TestCase):
    def test_all_station_ik(self):
        a=Arm();w=world()
        for p in [w["start"]]+list(w["stations"].values()):
            q,e,actual=a.solve([p[0],w["height"],p[1]],300)
            self.assertLess(e,1e-5)
            self.assertLess(np.linalg.norm(fk(np.radians(q))-actual),1e-8)

    def test_no_active_communication_sources(self):
        for p in (ROOT/"Assets").rglob("*.cs"):
            t=p.read_text()
            self.assertNotIn("new UdpClient(",t);self.assertNotIn("new TcpClient(",t)
            self.assertNotIn("192.168.0.4",t)

    def test_prefab_has_no_behaviours(self):
        self.assertNotIn("MonoBehaviour:",(ROOT/"Assets/Gofa/Gofa.prefab").read_text())


class FileBridge(unittest.TestCase):
    def test_full_file_bridge(self):
        with tempfile.TemporaryDirectory() as d:
            p=subprocess.Popen([sys.executable,str(ROOT/"Backend/run.py"),"serve","--exchange",d],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try:
                state_path=Path(d)/"state.json"
                deadline=time.monotonic()+8
                while not state_path.exists() and time.monotonic()<deadline:time.sleep(.05)
                self.assertTrue(state_path.exists(),"backend did not start")
                atomic_json(Path(d)/"command.json",{"nonce":"test-1","kind":"run","case_id":"negation","method":"semrta"})
                while time.monotonic()<deadline:
                    state=json.loads(state_path.read_text())
                    if state["nonce"]=="test-1" and state["time"]>.1:break
                    time.sleep(.05)
                self.assertEqual(state["mode"],"VIRTUAL_ONLY")
                self.assertEqual(state["status"],"running")
                self.assertEqual(state["forbidden"],["bay4"])
                self.assertEqual(len(state["joints"]),6)
                self.assertLess(state["ik_error"],.001)
                atomic_json(Path(d)/"command.json",{"nonce":"test-2","kind":"pause"})
                atomic_json(Path(d)/"command.json",{"nonce":"test-3","kind":"audio","audio_path":"/outside-exchange.wav"})
                deadline=time.monotonic()+3
                while time.monotonic()<deadline:
                    state=json.loads(state_path.read_text())
                    if state["nonce"]=="test-3":break
                    time.sleep(.03)
                self.assertEqual(state["status"],"error")
                held=state["tcp"]
                time.sleep(.1)
                self.assertEqual(json.loads(state_path.read_text())["tcp"],held)
            finally:
                p.terminate();p.wait(timeout=5)


if __name__=="__main__":unittest.main(verbosity=2)

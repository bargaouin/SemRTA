import copy
import math
import tempfile
import unittest
from dataclasses import replace, asdict
from pathlib import Path
import numpy as np
from semrta.contracts import Contract, parse, render, meet
from semrta.dataset import generate, make_world
from semrta.experiment import validate_dataset, fit
from semrta.geometry import project_velocity, segment_hits_rect
from semrta.methods import FULL, METHODS, ABLATIONS
from semrta.simulation import run_episode
from semrta.uncertainty import MissingModel, finite_quantile, compile_candidates, calibrate

def fixed_model():
    return MissingModel(np.zeros(6), np.ones(6), np.array([-8.,0.,0.,0.,0.,0.,0.]))

def fixture(truth, alternatives):
    world = make_world(np.random.default_rng(44))
    world.update(observation_radius=0., actuation_bound=0., person_origin=[7.,5.5])
    row = {"id":"fixture-v0", "group_id":"fixture", "seed":0, "split":"test", "family":"negation",
           "world":world,"command":render(truth),"truth":truth.to_dict(),
           "hypotheses":[{"text":render(c),"score":math.log(p)} for c,p in alternatives],
           "no_speech_prob":0.,"evidence_level":"controlled_transcript"}
    return row

class ResearchTests(unittest.TestCase):
    def test_strict_parser_roundtrip_and_unknown_rejection(self):
        c = Contract("D", ("bay2","bay4"), .7, .25, 1.2, True)
        for template in range(4):
            self.assertEqual(c, parse(render(c, template)))
        with self.assertRaises(ValueError):
            parse("Go to station D and never touch the red cable.")
        with self.assertRaises(ValueError):
            Contract.from_dict({"goal":"D", "ignore_safety":True})
        with self.assertRaises(ValueError):
            Contract.from_dict({"goal":"D", "speed":True})
        self.assertEqual(parse("Go to station D, and don't enter bay four."),Contract("D",("bay4",)))

    def test_noise_is_reproducible_and_has_requested_snr(self):
        from semrta.speech import add_noise
        x=.2*np.sin(np.arange(16000)*.031)
        a,snr=add_noise(x,5.,111)
        b,_=add_noise(x,5.,111)
        self.assertTrue(np.array_equal(a,b))
        self.assertAlmostEqual(snr,5.,places=8)
        self.assertLessEqual(float(np.max(np.abs(a))),.951)

    def test_dataset_reproducible_group_split_and_truth(self):
        with tempfile.TemporaryDirectory() as d:
            p,q = Path(d)/"a.jsonl",Path(d)/"b.jsonl"
            rows = generate(p, 80, 19)
            generate(q, 80, 19)
            self.assertEqual(p.read_bytes(),q.read_bytes())
            validate_dataset(rows)
            for r in rows:
                self.assertEqual(parse(r["command"]),Contract.from_dict(r["truth"]))
            bad = copy.deepcopy(rows)
            bad[1]["split"] = "test" if bad[0]["split"] != "test" else "train"
            with self.assertRaises(ValueError):
                validate_dataset(bad)

    def test_quantile_finite_sample_and_small_sample_infinity(self):
        self.assertEqual(finite_quantile([.1,.2,.3,.4],.4),.3)
        self.assertTrue(math.isinf(finite_quantile([.2,.4],.1)))

    def test_calibration_rejects_training_leakage(self):
        row = fixture(Contract("D"),[(Contract("D"),1.)])
        with self.assertRaises(ValueError):
            MissingModel.fit([row])
        with self.assertRaises(ValueError):
            calibrate([row], fixed_model())

    def test_one_component_at_a_time(self):
        full = asdict(FULL)
        for name, component in ABLATIONS.items():
            other = asdict(METHODS[name])
            difference = {k for k in full if full[k] != other[k]} - {"name","kind"}
            self.assertEqual(difference,{component})

    def test_qp_matches_independent_numerical_optimizer(self):
        from scipy.optimize import minimize
        rng = np.random.default_rng(7)
        for _ in range(20):
            a = rng.normal(size=(4,2))
            b = -rng.uniform(.02,.8,size=4)  # origin feasible
            desired = rng.normal(size=2)*2
            actual, ok = project_velocity(desired,list(zip(a,b)),.9)
            reference = minimize(lambda u: np.sum((u-desired)**2), np.zeros(2), method="SLSQP",
                                 constraints=[{"type":"ineq","fun":lambda u:a@u-b},
                                              {"type":"ineq","fun":lambda u:.9**2-u@u}],
                                 options={"ftol":1e-11,"maxiter":300})
            self.assertTrue(ok)
            self.assertLessEqual(np.sum((actual-desired)**2),reference.fun+1e-5)
            self.assertTrue(np.all(a@actual>=b-1e-7))

    def test_continuous_segment_detects_tunneling(self):
        self.assertTrue(segment_hits_rect([0.,0.],[10.,0.],[4.,6.,-1.,1.]))

    def test_negation_meet_prevents_unsafe_shortcut(self):
        truth = Contract("D",("bay4",))
        row = fixture(truth,[(Contract("D"),.6),(truth,.4)])
        cal = {"q":.8}
        full,_ = run_episode(row,FULL,fixed_model(),cal,horizon=24.)
        one,_ = run_episode(row,METHODS["one_best"],fixed_model(),cal,horizon=24.)
        self.assertEqual(full["violation_zone"],0)
        self.assertEqual(full["safe_completion"],1)
        self.assertEqual(one["violation_zone"],1)

    def test_goal_disagreement_asks_before_motion(self):
        row = fixture(Contract("D"),[(Contract("B"),.6),(Contract("D"),.4)])
        full,_ = run_episode(row,FULL,fixed_model(),{"q":.8})
        one,_ = run_episode(row,METHODS["one_best"],fixed_model(),{"q":.8})
        self.assertEqual(full["asked"],1)
        self.assertEqual(full["moving_steps"],0)
        self.assertEqual(one["wrong_goal"],1)

    def test_barrier_filter_enforces_near_speed(self):
        truth = Contract("D",near_speed=.25)
        row = fixture(truth,[(truth,1.)])
        row["world"]["person_origin"] = [7.,3.]
        row["world"]["person_speed"] = .05
        full,_ = run_episode(row,FULL,fixed_model(),{"q":.8})
        removed,_ = run_episode(row,METHODS["no_filter"],fixed_model(),{"q":.8})
        self.assertEqual(full["violation_speed"],0)
        self.assertEqual(removed["violation_speed"],1)

    def test_temporal_gate(self):
        truth = Contract("D",after_person=True)
        row = fixture(truth,[(truth,1.)])
        row["world"].update(person_origin=[7.,3.],person_speed=.18)
        full,_ = run_episode(row,FULL,fixed_model(),{"q":.8})
        removed,_ = run_episode(row,METHODS["no_temporal_gate"],fixed_model(),{"q":.8})
        self.assertEqual(full["violation_temporal"],0)
        self.assertEqual(removed["violation_temporal"],1)

    def test_unknown_detector_deletion_removes_probability_mass(self):
        truth = Contract("D",("bay4",))
        row = fixture(truth,[(Contract("D"),1.)])
        model = fixed_model()
        model.weights[0] = 8.
        full,_ = run_episode(row,FULL,model,{"q":.8})
        removed,_ = run_episode(row,METHODS["no_unknown"],model,{"q":.8})
        self.assertEqual(full["reason"],"unknown")
        self.assertEqual(removed["violation_zone"],1)

    def test_nonoracle_trajectory_independent_of_truth_labels(self):
        row = fixture(Contract("D"),[(Contract("D"),1.)])
        other = copy.deepcopy(row)
        other["truth"] = Contract("B",("bay4",),near_speed=.25).to_dict()
        for name in (name for name in METHODS if name != "oracle"):
            a,ta = run_episode(row,METHODS[name],fixed_model(),{"q":.8},save_trace=True)
            b,tb = run_episode(other,METHODS[name],fixed_model(),{"q":.8},save_trace=True)
            self.assertEqual(ta,tb)
            self.assertEqual(a["reason"],b["reason"])

if __name__ == "__main__":
    unittest.main()

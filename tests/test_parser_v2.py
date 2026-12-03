import copy
import json
from pathlib import Path
import tempfile
import unittest

from semrta.contracts import Contract
from semrta.parser_v2 import (DEFAULT, SYSTEM_PROMPT_V2, decode_contract,
    materialize_rows, resolve_cached, sha_text, unique_transcripts)


def sample_rows():
    # Synthetic fixtures for software tests, not model observations.
    return [
        {"id":"a","split":"train","truth":{"hidden":"first"},
         "hypotheses":[{"text":"Move to station T.","score":-.1},
                       {"text":"Move to station T.","score":-.2}]},
        {"id":"b","split":"test","truth":{"hidden":"second"},
         "hypotheses":[{"text":"Move to station T.","score":-.3},
                       {"text":"Go to station X.","score":-.4}]},
    ]


def namespace(prompt="first"):
    return {"model":"unit-test-only","resolved_revision":"unit-test-commit",
            "prompt_sha256":sha_text(prompt)}


class ParserV2Tests(unittest.TestCase):
    def test_complete_schema_and_numeric_normalization(self):
        d = dict(DEFAULT, speed=1, near_speed=1)
        contract,error = decode_contract(json.dumps(d))
        self.assertIsNone(error)
        self.assertIsInstance(contract["speed"],float)
        self.assertEqual(Contract.from_dict(contract).key(),Contract("T").key())

    def test_explicit_unsupported_is_distinct_from_invalid_json(self):
        self.assertEqual(decode_contract('{"error":"unsupported"}'),(None,"explicit_unsupported"))
        self.assertEqual(decode_contract('```json\n{}\n```'),(None,"malformed_json"))

    def test_missing_and_extra_fields_are_rejected(self):
        self.assertEqual(decode_contract('{"goal":"T"}')[1],"incomplete_or_extra_fields")
        self.assertEqual(decode_contract(json.dumps(dict(DEFAULT,explanation="text")))[1],"incomplete_or_extra_fields")

    def test_duplicate_json_keys_are_rejected(self):
        raw=json.dumps(DEFAULT)[:-1]+',"after_person":true}'
        self.assertEqual(decode_contract(raw)[1],"duplicate_json_key")

    def test_invalid_values_and_boolean_numbers_rejected(self):
        for d in (dict(DEFAULT,speed=True),dict(DEFAULT,after_person="false"),
                  dict(DEFAULT,goal="X"),dict(DEFAULT,clearance=-1),
                  dict(DEFAULT,near_speed=float('nan'))):
            self.assertEqual(decode_contract(json.dumps(d))[1],"invalid_schema_value")

    def test_validator_preserves_semantic_errors_for_evaluation(self):
        # The decoder must not turn a bad but well-typed prediction into truth.
        prediction = dict(DEFAULT,after_person=True,speed=.25)
        result,error = decode_contract(json.dumps(prediction))
        self.assertIsNone(error)
        self.assertTrue(result["after_person"])
        self.assertEqual(result["speed"],.25)

    def test_exact_text_deduplication_without_semantic_normalization(self):
        rows=sample_rows()
        rows[1]["hypotheses"].append({"text":"move to station T.","score":-.5})
        self.assertEqual(len(unique_transcripts(rows)),3)

    def test_cache_calls_once_and_resume_calls_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            cache=Path(directory)/"cache.json"
            calls=[]
            def generate(text):
                calls.append(text)
                return ('{"error":"unsupported"}' if ' X.' in text else json.dumps(DEFAULT)),.5
            entries,new,stats=resolve_cached(sample_rows(),namespace(),cache,generate,False)
            self.assertEqual(len(calls),2)
            self.assertEqual(stats["duplicate_calls_avoided"],2)
            output=materialize_rows(sample_rows(),entries,new,namespace())
            self.assertEqual(sum(h["parser_seconds"] for r in output for h in r["hypotheses"]),1.)
            def forbidden_call(text):
                raise AssertionError("resume attempted inference")
            _,new_again,stats_again=resolve_cached(sample_rows(),namespace(),cache,forbidden_call,False)
            self.assertFalse(new_again)
            self.assertEqual(stats_again["new_model_calls"],0)

    def test_changed_prompt_cannot_reuse_old_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            cache=Path(directory)/"cache.json"
            resolve_cached(sample_rows(),namespace(),cache,lambda t:(json.dumps(DEFAULT),0.),False)
            with self.assertRaises(ValueError):
                resolve_cached(sample_rows(),namespace("different"),cache,lambda t:(json.dumps(DEFAULT),0.),False)

    def test_labels_and_scores_do_not_affect_requested_model_inputs(self):
        rows=sample_rows()
        changed=copy.deepcopy(rows)
        for r in changed:
            r["truth"]={"hidden":"changed"}
            r["split"]="calibration"
            for h in r["hypotheses"]:
                h["score"]=-999.
        self.assertEqual(unique_transcripts(rows),unique_transcripts(changed))

    def test_materialization_preserves_inputs_and_keeps_rejections(self):
        rows=sample_rows()
        frozen=copy.deepcopy(rows)
        with tempfile.TemporaryDirectory() as directory:
            entries,new,_=resolve_cached(rows,namespace(),Path(directory)/"cache.json",
                lambda text:('{"error":"unsupported"}' if ' X.' in text else json.dumps(DEFAULT),.1),False)
            output=materialize_rows(rows,entries,new,namespace())
        self.assertEqual(rows,frozen)
        for source,target in zip(rows,output):
            self.assertEqual(source["truth"],target["truth"])
            self.assertEqual(source["split"],target["split"])
            self.assertEqual([(h["text"],h["score"]) for h in source["hypotheses"]],
                             [(h["text"],h["score"]) for h in target["hypotheses"]])
        self.assertIsNone(output[1]["hypotheses"][1]["contract"])
        self.assertEqual(output[1]["hypotheses"][1]["contract_error"],"explicit_unsupported")

    def test_corrupt_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            cache=Path(directory)/"cache.json"
            resolve_cached(sample_rows(),namespace(),cache,lambda t:(json.dumps(DEFAULT),0.),False)
            d=json.loads(cache.read_text())
            entry=next(iter(d["entries"].values()))
            entry["contract"]["goal"]="B"
            cache.write_text(json.dumps(d))
            with self.assertRaises(ValueError):
                resolve_cached(sample_rows(),namespace(),cache,lambda t:(json.dumps(DEFAULT),0.),False)


if __name__ == "__main__":
    unittest.main()

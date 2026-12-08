"""Failure-focused tests of the separate paired-precision arithmetic audit."""
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("independent_precision_audit",ROOT/"scripts/audit_precision_probe.py")
audit=importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)


def payload(words,shape):
    raw=np.asarray(words,dtype="<u2").tobytes()
    return {"dtype":"bfloat16","shape":shape,"byteorder":"little",
            "base64":base64.b64encode(raw).decode(),"sha256":hashlib.sha256(raw).hexdigest()}


class PrecisionAuditTests(unittest.TestCase):
    def test_declared_BF16_values_must_be_on_BF16_grid(self):
        self.assertTrue(audit.is_BF16_grid(-1.125))
        self.assertFalse(audit.is_BF16_grid(1.0001))
        self.assertFalse(audit.is_BF16_grid(True))

    def test_BF16_bits_decode_exactly_and_hash_tampering_rejected(self):
        p=payload([0x3f80,0xbf00,0], [1,1,3])
        actual,raw=audit.decode_tensor(p,[1,1,3])
        np.testing.assert_array_equal(actual.reshape(-1),[1.,-.5,0.])
        p["sha256"]="0"*64
        with self.assertRaises(ValueError):
            audit.decode_tensor(p,[1,1,3])

    def test_wrong_shape_byteorder_and_nonfinite_state_rejected(self):
        for p in (payload([0x3f80],[1]),payload([0x7f80],[1,1,1])):
            with self.assertRaises(ValueError):
                audit.decode_tensor(p,[1,1,1])
        p=payload([0x3f80],[1,1,1]); p["byteorder"]="big"
        with self.assertRaises(ValueError):
            audit.decode_tensor(p,[1,1,1])

    def test_safetensors_reads_actual_selected_rows_in_label_order(self):
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)
            raw=np.asarray([[0x3f80,0x4000],[0xbf80,0x3f00],[0,0x4040]],dtype="<u2").tobytes()
            header=json.dumps({"lm_head.weight":{"dtype":"BF16","shape":[3,2],"data_offsets":[0,len(raw)]}}).encode()
            (folder/"part.safetensors").write_bytes(struct.pack("<Q",len(header))+header+raw)
            (folder/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{"lm_head.weight":"part.safetensors"}}))
            self.assertEqual(audit.checkpoint_rows(folder,[2,0],2),raw[8:12]+raw[:4])
            with self.assertRaises(ValueError):
                audit.checkpoint_rows(folder,[3,0],2)

    def test_FP32_dot_check_rejects_manufactured_logits(self):
        p=payload([0x3f80,0x4000],[1,1,2])
        result={"hidden_shape":[1,1,2],"hidden_state":p,"hidden_sha256":p["sha256"],
                "readouts":{name:{"true_logit":5.,"false_logit":-1.} for name in audit.READOUTS}}
        weights=np.asarray([[1.,2.],[1.,-1.]],dtype=np.float32)
        self.assertEqual(audit.audit_dot(result,weights),dict.fromkeys(audit.READOUTS,0.))
        result["readouts"]["two_row_fp32"]["true_logit"]+=.01
        with self.assertRaises(ValueError):
            audit.audit_dot(result,weights)

    def test_unjudged_images_do_not_become_explicit_negatives(self):
        ranking=["u","p","n"]+[f"u{i}" for i in range(7)]
        values=audit.metrics(ranking,{"p","other"},{"n"})
        self.assertEqual(values["ap10"],.25)
        self.assertEqual(values["explicit_negative_rate10"],.1)
        self.assertEqual(values["unjudged_rate10"],.8)

    def test_report_comparison_rejects_missing_fields_and_wrong_flags(self):
        with self.assertRaises(ValueError):
            audit.compare({"quality":1.},{"quality":1.,"eligible":False},"fixture")
        with self.assertRaises(ValueError):
            audit.compare({"eligible":True},{"eligible":False},"fixture")


if __name__=="__main__":
    unittest.main()

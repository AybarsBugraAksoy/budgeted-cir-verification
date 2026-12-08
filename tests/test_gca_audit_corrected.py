"""Regression checks for the documented post-collection UTF-8 audit correction."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def module(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


original = module("audit_gca_smoke_independent.py", "original_gca_audit")
corrected = module("audit_gca_smoke_corrected.py", "corrected_gca_audit")


class UnicodeFingerprintRegression(unittest.TestCase):
    def test_unicode_collector_input_uses_utf8_instead_of_ascii_escaping(self):
        value = {"instruction": "Make a red chair — keep the pattern.", "query_id": "unicode"}
        self.assertNotEqual(original.fingerprint(value), corrected.collector_fingerprint(value))
        self.assertEqual(corrected.collector_fingerprint(value),
                         "ad0a9bdc183ae1d1f20c59f0da7442be97e00d2e7d30bbbfa7f4a4e844a4d0b3")

    def test_controller_context_id_convention_remains_unchanged(self):
        context = {"version": "gca-fixed-groups-v1", "candidate_id": "café", "order": "forward"}
        self.assertEqual(corrected.fingerprint(context), original.fingerprint(context))
        self.assertNotEqual(corrected.fingerprint(context), corrected.collector_fingerprint(context))

    def test_ascii_configuration_is_unchanged_in_both_conventions(self):
        configuration = {"model": "Qwen2.5-VL", "labels": list("ABCDEFGHIU"), "min_label_mass": .9}
        self.assertEqual(corrected.collector_fingerprint(configuration), original.fingerprint(configuration))

    def test_invalid_numeric_values_are_still_rejected(self):
        with self.assertRaises(ValueError):
            corrected.collector_fingerprint({"score": float("nan")})


if __name__ == "__main__":
    unittest.main()

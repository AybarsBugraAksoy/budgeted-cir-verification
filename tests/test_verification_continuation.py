"""Continuation safety checks without waiting for jobs or submitting work."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("verification_continuation",ROOT/"scripts/continue_verification_pilots.py")
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


class ContinuationTests(unittest.TestCase):
    def test_controller_timeout_retries_without_advancing_to_collection(self):
        with TemporaryDirectory() as name:
            state={}
            timeout=module.subprocess.TimeoutExpired("sacct",30)
            with patch.object(module,"scheduler_state",side_effect=[timeout,("COMPLETED","0:0")]),patch.object(module.time,"sleep") as sleep:
                module.wait_job(state,Path(name)/"state.json","123","WAITING",float("inf"),1)
                self.assertEqual(state["scheduler_metadata_retry_count"],1)
                self.assertEqual(state["scheduler_state"],"COMPLETED")
                sleep.assert_called_once_with(1)

    def test_scheduler_requires_exactly_one_actual_allocation(self):
        with patch.object(module.subprocess,"run",return_value=SimpleNamespace(stdout="COMPLETED|0:0|\n")):
            self.assertEqual(module.scheduler_state("123"),("COMPLETED","0:0"))
        with patch.object(module.subprocess,"run",return_value=SimpleNamespace(stdout="")):
            with self.assertRaises(ValueError):
                module.scheduler_state("123")
        with self.assertRaises(ValueError):
            module.scheduler_state("123;bad")

    def test_failed_job_stops_without_any_submit_or_sleep(self):
        with TemporaryDirectory() as name:
            state={}
            with patch.object(module,"scheduler_state",return_value=("FAILED","1:0")),patch.object(module.time,"sleep") as sleep:
                with self.assertRaises(RuntimeError):
                    module.wait_job(state,Path(name)/"state.json","123","WAITING",float("inf"),1)
                sleep.assert_not_called()

    def test_completed_step_does_not_repeat_its_command(self):
        with TemporaryDirectory() as name:
            with patch.object(module.subprocess,"run") as run:
                module.run_step({"completed_steps":{"audited":{"completed":True}}},Path(name)/"state.json","audited",["unused"])
                run.assert_not_called()

    def test_source_change_prevents_followon_action(self):
        with TemporaryDirectory() as name:
            state={"completed_steps":{},"continuation_source_sha256":"0"*64}
            with patch.object(module.subprocess,"run") as run:
                with self.assertRaises(ValueError):
                    module.run_step(state,Path(name)/"state.json","collect",["unused"])
                run.assert_not_called()


if __name__=="__main__":
    unittest.main()

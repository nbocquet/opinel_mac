import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.check_angles import report_session, save_report


class AngleReportTests(unittest.TestCase):
    def test_failure_keeps_completed_checkpoints_and_identifies_the_failed_phase(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "angles.json"
            report = {"model": {}, "phase": "préremplissage"}
            with self.assertRaisesRegex(RuntimeError, "cache vide"):
                with report_session(path, report):
                    report["model"]["préremplissage"] = {1024: {"max_abs_angle": 3.14}}
                    save_report(path, report)
                    self.assertEqual(json.loads(path.read_text())["status"], "running")
                    report["phase"] = "vérification et retour arrière"
                    raise RuntimeError("cache vide")
            saved = json.loads(path.read_text())
            self.assertEqual(saved["status"], "failed")
            self.assertEqual(saved["phase"], "vérification et retour arrière")
            self.assertEqual(saved["error"], "RuntimeError: cache vide")
            self.assertEqual(saved["model"]["préremplissage"]["1024"]["max_abs_angle"], 3.14)

    def test_success_marks_the_final_report_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "angles.json"
            report = {}
            with report_session(path, report):
                report["mixers"] = {0: {"référence MLX CPU": {1024: {"error_max": 0.001}}}}
            saved = json.loads(path.read_text())
            self.assertEqual(saved["status"], "complete")
            self.assertIn("référence MLX CPU", saved["mixers"]["0"])

    def test_failed_replacement_preserves_the_previous_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "angles.json"
            save_report(path, {"tokens": 1024})
            with patch.object(Path, "replace", side_effect=OSError("disque indisponible")):
                with self.assertRaises(OSError):
                    save_report(path, {"tokens": 30000})
            self.assertEqual(json.loads(path.read_text()), {"tokens": 1024})


if __name__ == "__main__":
    unittest.main()

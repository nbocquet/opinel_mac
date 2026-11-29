import subprocess
import sys
import unittest

from opinel_mac import ROOT, __version__


class VersionTests(unittest.TestCase):
    def test_version_is_a_release_or_development_number(self):
        self.assertRegex(__version__, r"^\d+\.\d+\.\d+(\.dev\d+)?$")

    def test_command_line_prints_the_version_without_a_command(self):
        result = subprocess.run([sys.executable, str(ROOT / "opinel_mac.py"), "--version"],
                                capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), f"Opinel {__version__}")


if __name__ == "__main__":
    unittest.main()

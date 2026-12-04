"""Exercise the project launcher without starting Isaac Sim."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class LaunchPresetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.launcher = self.root / "run.sh"
        shutil.copyfile(Path(__file__).resolve().parents[2] / "run.sh", self.launcher)
        (self.root / "env.sh").touch()
        (self.root / "pen").mkdir()
        (self.root / "pen/run_mpc.sh").write_text('printf "%s\\n" "$@"\n')

    def arguments(self, *args):
        return subprocess.check_output(["bash", self.launcher, *args], text=True).splitlines()

    def test_default_and_mpc_alias_select_the_packaged_motion(self):
        args = self.arguments()[2:]
        self.assertEqual(self.arguments("mpc", "my run", "0")[2:], args)
        self.assertEqual(args[args.index("--seconds") + 1], "18.5")
        prefix = self.root / "pen/mpc/presets/middle_yield/prefix.npz"
        self.assertEqual(args[args.index("--thumb-return-prefix") + 1:], [str(prefix), "135"])

    def test_recording_options_keep_motion_and_custom_experiments_keep_baseline(self):
        recording = ["--seconds", "3", "--no-record-video"]
        self.assertIn("--drive-receiver", self.arguments("mpc", *recording))
        self.assertEqual(self.arguments("mpc", *recording)[-3:], recording)
        custom = ["--seed", "2", "--knots", "4"]
        self.assertEqual(self.arguments("mpc", "run", "1", *custom), ["run", "1", *custom])
        self.assertIn("--drive-receiver", self.arguments("middle-yield", "run", "1", *custom))
        self.assertEqual(self.arguments("pen", "continuous", "run", "0"), ["run", "0"])

import contextlib
import io
import unittest
from pathlib import Path

from video_event_highlights import cli


class CliTests(unittest.TestCase):
    def parse(self, *argv):
        return cli.build_parser().parse_args(list(argv))

    def test_every_command_has_a_handler(self):
        parser = cli.build_parser()
        names = parser._subparsers._group_actions[0].choices
        self.assertIn("serve", names)
        self.assertIn("analyse-video", names)
        for name in names:
            argv = [name, "video.mp4", "--output", "out"] if name in ("analyse-video", "analyse-goal") else [name]
            self.assertTrue(callable(self.parse(*argv).handler), name)

    def test_defaults_match_documented_paths(self):
        args = self.parse("train-transformer")
        self.assertEqual(args.config, Path("configs/runs/transformer-pilot.toml"))
        self.assertEqual(args.output, Path("docs/checks/transformer-pilot.windows.json"))
        self.assertIsNone(self.parse("run-smoke").output)
        self.assertIsNone(self.parse("doctor").output)
        args = self.parse("serve")
        self.assertEqual((args.host, args.port), ("127.0.0.1", 8000))

    def test_relative_paths_resolve_under_root(self):
        root = Path("/project").resolve()
        self.assertEqual(cli._under(root, Path("a/b")), root / "a/b")
        absolute = Path("/elsewhere/x").resolve()
        self.assertEqual(cli._under(root, absolute), absolute)
        self.assertIsNone(cli._under(root, None))

    def test_invalid_port_and_missing_output_are_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.parse("serve", "--port", "70000")
            with self.assertRaises(SystemExit):
                self.parse("analyse-video", "video.mp4")

    def test_analyse_goal_defaults_to_the_x3d_audio_system(self):
        args = self.parse("analyse-goal", "video.mkv", "--output", "out")
        self.assertEqual((args.system, args.device, args.start_seconds, args.duration_seconds),
                         ("x3d-audio", "auto", 0., None))
        self.assertEqual(self.parse("analyse-goal", "video.mkv", "--output", "out", "--system", "fusion").system, "fusion")
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.parse("analyse-goal", "video.mkv", "--output", "out", "--system", "other")
            with self.assertRaises(SystemExit):
                self.parse("analyse-goal", "video.mkv")

    def test_no_command_prints_help(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main([])
        self.assertIn("analyse-video", out.getvalue())


if __name__ == "__main__":
    unittest.main()

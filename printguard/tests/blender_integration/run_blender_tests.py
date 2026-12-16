"""Headless Blender CLI test & Real-STL artifact runner.

Invoke via:
  blender --background --factory-startup -noaudio --python-exit-code 1 \
    --python tests/blender_integration/run_blender_tests.py -- [args]
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback


def _parse_cli_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        cli_args = argv[argv.index("--") + 1 :]
    else:
        cli_args = []

    this_dir = os.path.dirname(os.path.abspath(__file__))
    pkg_root = os.path.abspath(os.path.join(this_dir, "..", ".."))
    repo_root = os.path.abspath(os.path.join(pkg_root, ".."))
    default_stl_dir = os.path.join(pkg_root, "tests", "fixtures", "stls")
    default_artifact_dir = os.path.join(repo_root, "test_artifacts")

    parser = argparse.ArgumentParser(
        prog="run_blender_tests.py",
        description="PrintGuard headless Blender integration suite & Real-STL artifact runner",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose unittest output")
    parser.add_argument(
        "--suite",
        choices=["all", "unit_cli", "stl_artifacts"],
        default="all",
        help="Which test suite to execute",
    )
    parser.add_argument(
        "--stl",
        action="append",
        default=None,
        help="Path to a .stl file to test (repeatable)",
    )
    parser.add_argument(
        "--stl-dir",
        default=default_stl_dir,
        help="Directory containing .stl fixtures (defaults to tests/fixtures/stls/)",
    )
    parser.add_argument(
        "--artifact-dir",
        default=default_artifact_dir,
        help="Output root for generated visual & file artifacts (defaults to test_artifacts/)",
    )
    parser.add_argument(
        "--preset",
        choices=["RESIN", "RESIN_SLA", "FDM_04", "FDM_02"],
        default="RESIN",
        help="Printer preset for Real-STL artifact suite",
    )
    parser.add_argument(
        "--target-height-mm",
        type=float,
        default=None,
        help="Optional target Z height (mm) scale normalization override",
    )
    parser.add_argument(
        "--render-res",
        type=int,
        default=800,
        help="Square render resolution in pixels (default: 800)",
    )
    return parser.parse_args(cli_args)


def main() -> int:
    this_dir = os.path.dirname(os.path.abspath(__file__))
    repo_parent = os.path.abspath(os.path.join(this_dir, "..", "..", ".."))
    if repo_parent not in sys.path:
        sys.path.insert(0, repo_parent)

    args = _parse_cli_args(sys.argv)
    verbosity = 2 if args.verbose else 1

    try:
        if args.suite in ("all", "unit_cli"):
            from printguard.tests.blender_integration.test_end_to_end import (
                run_all_integration_tests,
            )

            ok = run_all_integration_tests(verbosity=verbosity)
            if not ok:
                return 1

        if args.suite in ("all", "stl_artifacts"):
            from printguard.tests.blender_integration.stl_artifact_runner import (
                run_stl_artifact_suite,
            )

            summaries = run_stl_artifact_suite(
                stl_paths=args.stl,
                stl_dir=args.stl_dir,
                artifact_dir=args.artifact_dir,
                preset=args.preset,
                target_height_mm=args.target_height_mm,
                render_res=args.render_res,
            )
            for s in summaries:
                print(
                    f"[STL Artifact Suite] {s['stl_stem']}: "
                    f"{'PASS' if s['passed'] else 'FAIL'} "
                    f"({len(s['stages'])} stages, {s['total_time_s']:.2f} s) -> "
                    f"{os.path.join(os.path.abspath(args.artifact_dir), s['stl_stem'])}",
                    flush=True,
                )
                if not s["passed"]:
                    return 1
    except Exception:
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

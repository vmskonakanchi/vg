"""CLI and application entry point for VG.

Starts the local web application server or runs scene-based video generation.
"""
from __future__ import annotations

import argparse
import sys

from vg.core_utils import (
    check_ffmpeg_available,
    format_final_report,
    load_config,
    probe_duration,
    validate_final,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vg",
        description="VG — Scene-Based Engineering Video Production System",
    )
    subparsers = parser.add_subparsers(dest="command")

    # Serve command (default)
    serve_parser = subparsers.add_parser("serve", help="Launch the local web application (default)")
    serve_parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    serve_parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    serve_parser.add_argument("--reload", action="store_true", help="Enable auto-reload on code change")

    # Run command (headless script runner)
    run_parser = subparsers.add_parser("run", help="Run scene-based production headlessly from CLI")
    run_parser.add_argument("--topic", required=True, help="Topic for the video")
    run_parser.add_argument("--scenes", type=int, default=3, help="Target number of scenes (default: 3)")
    run_parser.add_argument("--preview", action="store_true", help="Render in fast low-res preview mode")

    args = parser.parse_args(argv)

    # Default to serve if no subcommand provided
    if args.command is None or args.command == "serve":
        host = getattr(args, "host", "127.0.0.1")
        port = getattr(args, "port", 8000)
        reload = getattr(args, "reload", False)
        print(f"🚀 Starting VG Web Application on http://{host}:{port}")
        import uvicorn
        uvicorn.run("vg.web.app:app", host=host, port=port, reload=reload)
        return 0

    if args.command == "run":
        from scripts.run_scene_production import main as run_main
        sys.argv = ["run_scene_production", "--topic", args.topic, "--scenes", str(args.scenes)]
        if args.preview:
            sys.argv.append("--preview")
        return run_main()

    return 0


if __name__ == "__main__":
    sys.exit(main())

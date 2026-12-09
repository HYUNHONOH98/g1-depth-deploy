import argparse
import fcntl
from pathlib import Path
from zipfile import BadZipFile

from replay.trace import Trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect, export, or download a recorded G1 rollout.")
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("view", "export", "publish"):
        commands.add_parser(mode).add_argument("rollout", type=Path)
    download = commands.add_parser("download")
    download.add_argument("page")
    download.add_argument("destination", type=Path)
    arguments = parser.parse_args()
    if arguments.mode == "download":
        from replay.download import download_rollout

        print(download_rollout(arguments.page, arguments.destination).name)
        return

    trace = Trace(arguments.rollout)
    if arguments.mode == "view":
        from replay.viewer import serve

        serve(trace)
        return

    with (trace.path / ".export.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _export_or_publish(trace, arguments.mode)


def _export_or_publish(trace: Trace, mode: str) -> None:
    if mode == "export":
        from replay.export import build_artifacts

        for file in build_artifacts(trace):
            print(file)
    else:
        from replay.notion import publish

        print(publish(trace))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (ValueError, RuntimeError, OSError, BadZipFile) as error:
        raise SystemExit(f"[Replay] {error}") from None

"""Prepare private station files. Only --read-d435i connects to the camera."""

import argparse
import ipaddress
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from real_camera import RealCamera
from real_config import LOCAL_CONFIG
from real_motion import BenchSetup
from real_projection import d435i_from_urdf, d435i_template, validate_zed

BENCH_TEMPLATE = Path(__file__).resolve().parent / "docs/bench.example.json"


def _save(path, data, replace):
    # Publish a complete 0600 file. A concurrent initializer cannot overwrite it.
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8") as out:
        json.dump(data, out, indent=2, allow_nan=False, ensure_ascii=False)
        out.write("\n")
        out.flush()
        if replace:
            Path(out.name).replace(path)
        else:
            path.hardlink_to(out.name)
    print(f"Saved {path}")


def configure(args):
    bench = LOCAL_CONFIG / "bench.json"
    zed = LOCAL_CONFIG / "head-zed.json"
    d435i = LOCAL_CONFIG / "head-d435i.json"
    sources = {bench: args.bench, zed: args.zed, d435i: args.read_d435i or args.d435i_urdf}
    if args.replace and not any(sources.values()):
        raise ValueError("--replace requires --bench, --zed, --read-d435i or --d435i-urdf")
    for path, source in sources.items():
        if source and path.exists() and not args.replace:
            raise ValueError(f"Keeping {path}. Use --replace to overwrite it.")

    files = {}
    if args.bench:
        files[bench] = asdict(BenchSetup.load(args.bench, observation=True))
        if files[bench]["shadow_contact_kpa"] is None:
            files[bench].pop("shadow_contact_kpa")
    elif not bench.exists():
        files[bench] = json.loads(BENCH_TEMPLATE.read_text())
    if args.zed:
        data = json.loads(args.zed.expanduser().read_text())
        validate_zed(data)
        files[zed] = data
    if args.read_d435i:
        host = ipaddress.IPv4Address(args.robot_host)
        if host.is_unspecified or host.is_multicast or host.is_reserved:
            raise ValueError("Use the unicast IPv4 address of the Jetson")
        with RealCamera(str(host)) as camera:
            files[d435i] = d435i_template(camera.wait())
    if args.d435i_urdf:
        if d435i not in files:
            if not d435i.is_file():
                raise ValueError("Use --read-d435i to obtain the head camera intrinsics first")
            files[d435i] = json.loads(d435i.read_text())
        files[d435i] = d435i_from_urdf(files[d435i], args.d435i_urdf.expanduser())

    LOCAL_CONFIG.mkdir(mode=0o700, parents=True, exist_ok=True)
    for path, data in files.items():
        _save(path, data, replace=args.replace and bool(sources[path]))
    if bench not in files:
        print(f"Kept {bench}")
    elif not args.bench:
        print("Fill all four bench fields with measured values before planning.")
    if args.d435i_urdf:
        print("Nominal D435i mount for Shadow only. Verify XY against independent measurements.")
    elif args.read_d435i:
        print("Add the measured D435i camera-to-torso transform before planning.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="./prometheus configure", description=__doc__, allow_abbrev=False
    )
    parser.add_argument("--bench", type=Path, metavar="FILE", help="Import measured bench JSON")
    parser.add_argument("--zed", type=Path, metavar="FILE", help="Import ZED servo_camera.json")
    parser.add_argument(
        "--read-d435i", action="store_true", help="Read live D435i intrinsics without saving images"
    )
    parser.add_argument(
        "--d435i-urdf", type=Path, metavar="FILE",
        help="Use the nominal G1 head mount with saved or newly read D435i intrinsics (Shadow only)",
    )
    parser.add_argument(
        "--robot-host", default="192.168.123.164", help="Jetson IPv4 address (default %(default)s)"
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace explicitly requested files. Re-reading the D435i clears its mount transform.",
    )
    try:
        configure(parser.parse_args(argv))
    except (OSError, RuntimeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

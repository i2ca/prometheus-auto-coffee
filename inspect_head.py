"""Measure visible landmarks without commanding any robot or simulated motion."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from gpt_cli import MODEL, dump
from head_vision import LANDMARKS, RIMS, Camera, locate_gpt, measure, request

NAMES = {
    "mug": "Mug",
    "grounds": "Dripper",
    "switch": "Switch",
    "lid": "Kettle",
    "handle_top": "Handle top",
    "jar": "Coffee jar",
}


def annotate(frame, targets, out):
    """Plot the original GPT clicks. This image is never sent back to the model."""
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    size = max(12, min(image.size) // 45)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    for name, result in targets.items():
        u, v = result["raw_uv"]
        label = NAMES[name]
        width = draw.textlength(label, font=font) + size
        x = min(max(u, width / 2 + 2), image.width - width / 2 - 2)
        y = v - 2.5 * size if v > 3.5 * size else v + 2.5 * size
        if name == "handle_top":
            x = min(image.width - width / 2 - 2, u + 6 * size)
            y = min(image.height - size, v + 2 * size)
        ink, mark = "#0b182b", "#61f2d1"
        draw.line([u, v, x, y], fill=ink, width=3)
        draw.line([u, v, x, y], fill=mark, width=1)
        draw.ellipse([u - 6, v - 6, u + 6, v + 6], fill=mark, outline=ink, width=2)
        draw.ellipse([u - 1, v - 1, u + 1, v + 1], fill=ink)
        draw.rounded_rectangle(
            [x - width / 2, y - size * 0.85, x + width / 2, y + size * 0.85], radius=6, fill=ink
        )
        draw.text((x, y), label, anchor="mm", font=font, fill=mark)
    image.save(out / "targets.png")


def inspect(frame, kinds, out, camera=None, table_z=None):
    reply = request(frame, kinds, out)
    targets, rejected = {}, {}
    for kind in kinds:
        try:
            if camera is None:
                uv, score = locate_gpt(frame, kind, reply=reply)
                targets[kind] = dict(raw_uv=uv.tolist(), confidence=score)
                if kind == "switch":
                    targets[kind]["mount"] = reply[kind]["mount"]
            else:
                targets[kind] = measure(frame, kind, reply, camera, table_z)
        except ValueError as exc:
            rejected[kind] = str(exc)
            print(f"{kind:8} rejected   {exc}")
    annotate(frame, targets, out)
    return dict(model=MODEL, targets=targets, rejected=rejected)


def evaluate(sim, camera, results):
    """Ground truth is accessed only here, after all RGB estimates have been saved."""
    bodies = {
        "mug": "copo",
        "grounds": "coador",
        "switch": "chave",
        "lid": "chaleira",
        "jar": "pote",
    }
    errors = {}
    for kind, point in results["targets"].items():
        xy = sim.d.body(bodies[kind]).xpos[:2]
        uv = camera.project(xy, point["plane_z_m"])
        errors[kind] = dict(
            reference_xy_m=xy.tolist(),
            raw_error_px=float(np.linalg.norm(point["raw_uv"] - uv)),
            raw_error_mm=float(1000 * np.linalg.norm(point["raw_xy_m"] - xy)),
            refined_error_mm=float(1000 * np.linalg.norm(point["xy_m"] - xy)),
        )
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--image", type=Path, help="Send this photo to GPT for pixel locations only"
    )
    parser.add_argument("--only", choices=LANDMARKS)
    for flag in ("--cup", "--kettle", "--filter-xy"):
        parser.add_argument(flag, nargs=2, type=float)
    args = parser.parse_args(argv)
    config = {k: v for k, v in vars(args).items() if k in ("cup", "kettle", "filter_xy") and v}
    if args.image and config:
        parser.error("Scene options are only valid for simulation.")
    if not args.image and args.only and args.only not in RIMS:
        parser.error("Use --image for uncalibrated landmarks such as the handle top.")
    kinds = [args.only] if args.only else list(LANDMARKS if args.image else RIMS)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    if args.image:
        with Image.open(args.image) as photo:
            frame = np.array(ImageOps.exif_transpose(photo).convert("RGB"))
        results = inspect(frame, kinds, out)
        dump(out / "measurements.json", results)
        for k, p in results["targets"].items():
            print(f"{k:10} GPT pixel {p['raw_uv']} {p.get('mount', '')}")
    else:
        from camera import snap
        from engine import TABLE, Sim, build, mj

        sim = Sim(build(**config))
        sim.wait(0.5)
        with mj.Renderer(sim.m, 720, 960) as renderer:
            frame = snap(renderer, sim.d, "head_camera")
        camera = Camera.from_mujoco(sim.m, sim.d, frame.shape)
        results = inspect(frame, kinds, out, camera, TABLE)
        dump(out / "measurements.json", results)
        errors = evaluate(sim, camera, results)
        dump(out / "evaluation.json", dict(config=config, errors=errors))
        for k, p in results["targets"].items():
            err = errors[k]
            x, y = p["xy_m"]
            print(
                f"{k:8} GPT pixel {str(p['raw_uv']):12}  XY ({x:.4f}, {y:.4f}) m   "
                f"error {err['raw_error_px']:.2f} px / {err['raw_error_mm']:.2f} mm   "
                f"refined {err['refined_error_mm']:.2f} mm"
            )
    print(f"Saved observations to {out}")
    # In a supplied photograph, some objects may legitimately be absent.
    if not results["targets"] or (results["rejected"] and not args.image):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

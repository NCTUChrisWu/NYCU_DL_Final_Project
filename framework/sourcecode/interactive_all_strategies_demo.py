import argparse
import gc
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent


def set_default_cache_env():
    data_disk = Path("/media/zia/88d6caf3-71f2-49cd-b054-48a1711c5def")
    if data_disk.is_dir() and os.access(data_disk, os.W_OK):
        hf_cache = data_disk / "hf_cache"
        model_cache = data_disk / "huggingface"
        tmpdir = data_disk / "tmp"
    else:
        hf_cache = REPO_ROOT / "data" / "hf_cache"
        model_cache = REPO_ROOT / "data" / "model_cache"
        tmpdir = Path(os.environ.get("TMPDIR", "/tmp"))

    os.environ.setdefault("PIPE_HF_CACHE_DIR", str(hf_cache))
    os.environ.setdefault("HF_HOME", str(hf_cache / "home"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(hf_cache))
    os.environ.setdefault("HF_HUB_CACHE", str(hf_cache / "hub"))
    os.environ.setdefault("HF_XET_CACHE", str(hf_cache / "xet"))
    os.environ.setdefault("PIPE_MODEL_CACHE_DIR", str(model_cache))
    os.environ.setdefault("TMPDIR", str(tmpdir))


set_default_cache_env()

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sourcecode.infer_strategy_a import (  # noqa: E402
    bbox_to_mask_tensor as bbox_to_mask_tensor_a,
    checkpoint_paths as strategy_a_checkpoint_paths,
    draw_bbox_overlay,
    generate_strategy_a,
    load_strategy_a_pipeline,
    summarize_strategy_a_checkpoints,
)
from sourcecode.infer_strategy_b import (  # noqa: E402
    composite_outside_bbox,
    expand_bbox,
    generate_strategy_b,
    load_lora_checkpoint,
    load_pipeline as load_strategy_b_pipeline,
)
from sourcecode.infer_strategy_c import (  # noqa: E402
    bbox_to_inner_outer_mask_tensor,
    bbox_to_mask_tensor as bbox_to_mask_tensor_c,
    generate_strategy_c,
    load_controlnet,
    load_pipeline as load_strategy_c_pipeline,
)
from sourcecode.model.modelA import DEFAULT_MODEL_NAME  # noqa: E402


DEFAULT_CHECKPOINT_ROOT = REPO_ROOT / "checkpoints" / "all_strategies_matched"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "interactive_demo"
DEFAULT_FINAL_TAG = "final_epoch_0010_step_002560"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Pick one image, select a bbox, run Strategy A/B/C/C+, and save a "
            "single comparison grid."
        )
    )
    parser.add_argument("--image", default=None, help="Input image path. Opens a file picker if omitted.")
    parser.add_argument("--prompt", default=None, help="Edit instruction. Prompts in terminal if omitted.")
    parser.add_argument("--bbox", nargs=4, type=int, default=None, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--checkpoint-root", default=str(DEFAULT_CHECKPOINT_ROOT))
    parser.add_argument("--strategy-a-checkpoint-dir", default=None)
    parser.add_argument("--strategy-b-checkpoint-dir", default=None)
    parser.add_argument("--strategy-c-checkpoint-dir", default=None)
    parser.add_argument("--strategy-cplus-checkpoint-dir", default=None)
    parser.add_argument("--strategy-a-tag", default=None)
    parser.add_argument("--strategy-b-tag", default=None)
    parser.add_argument("--strategy-c-tag", default=None)
    parser.add_argument("--strategy-cplus-tag", default=None)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=7.0)
    parser.add_argument("--image-guidance-scale", type=float, default=1.5)
    parser.add_argument("--controlnet-conditioning-scale", type=float, default=1.0)
    parser.add_argument("--strategy-b-bbox-padding", type=int, default=24)
    parser.add_argument("--strategy-b-latent-blend-strength", type=float, default=1.0)
    parser.add_argument("--outer-bbox-padding", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--output-name", default=None)
    parser.add_argument("--no-show", action="store_true", help="Do not open matplotlib windows.")
    parser.add_argument("--no-pixel-composite", action="store_true")
    return parser.parse_args()


def choose_image_path():
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as exc:
        raise RuntimeError("Pass --image because the Tk file picker is unavailable.") from exc

    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title="Select demo image",
        filetypes=[
            ("Images", "*.png *.jpg *.jpeg *.bmp *.webp"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    if not path:
        raise RuntimeError("No image selected.")
    return Path(path)


def load_demo_image(path, image_size):
    image = Image.open(path).convert("RGB")
    return image.resize((image_size, image_size), Image.BICUBIC)


def select_bbox_with_tk(image):
    try:
        import tkinter as tk
        from PIL import ImageTk
    except Exception as exc:
        raise RuntimeError("Tk bbox selector is unavailable.") from exc

    selected = {}
    start = {}
    root = tk.Tk()
    root.title("Drag a bbox, then press Enter")
    photo = ImageTk.PhotoImage(image)
    canvas = tk.Canvas(root, width=image.width, height=image.height, cursor="crosshair")
    canvas.pack()
    canvas.create_image(0, 0, anchor="nw", image=photo)
    rect_id = {"value": None}

    def on_press(event):
        start["x"] = event.x
        start["y"] = event.y
        if rect_id["value"] is not None:
            canvas.delete(rect_id["value"])
        rect_id["value"] = canvas.create_rectangle(
            event.x,
            event.y,
            event.x,
            event.y,
            outline="red",
            width=3,
        )

    def on_drag(event):
        if rect_id["value"] is None:
            return
        x = max(0, min(image.width, event.x))
        y = max(0, min(image.height, event.y))
        canvas.coords(rect_id["value"], start["x"], start["y"], x, y)

    def on_release(event):
        if "x" not in start:
            return
        x = max(0, min(image.width, event.x))
        y = max(0, min(image.height, event.y))
        selected["bbox"] = normalize_bbox((start["x"], start["y"], x, y), image.size)

    def on_enter(_event=None):
        if "bbox" in selected:
            root.destroy()

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)
    root.bind("<Return>", on_enter)
    root.bind("<KP_Enter>", on_enter)
    root.mainloop()

    if "bbox" not in selected:
        raise RuntimeError("No bbox selected.")
    return selected["bbox"]


def select_bbox_interactively(image):
    try:
        return select_bbox_with_tk(image)
    except Exception as tk_exc:
        tk_error = tk_exc

    try:
        import matplotlib.pyplot as plt
        from matplotlib.widgets import RectangleSelector
    except Exception as exc:
        raise RuntimeError(
            "Pass --bbox because neither tkinter nor matplotlib bbox selection is available."
        ) from tk_error or exc

    selected = {}
    fig, ax = plt.subplots()
    ax.imshow(image)
    ax.set_title("Drag a bbox, then press Enter")
    ax.axis("off")

    def on_select(click, release):
        x1, y1 = click.xdata, click.ydata
        x2, y2 = release.xdata, release.ydata
        if None in (x1, y1, x2, y2):
            return
        selected["bbox"] = normalize_bbox((x1, y1, x2, y2), image.size)

    def on_key(event):
        if event.key in ("enter", "return") and "bbox" in selected:
            plt.close(fig)

    RectangleSelector(
        ax,
        on_select,
        useblit=True,
        button=[1],
        minspanx=4,
        minspany=4,
        spancoords="pixels",
        interactive=True,
    )
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()

    if "bbox" not in selected:
        raise RuntimeError("No bbox selected.")
    return selected["bbox"]


def normalize_bbox(bbox, image_size):
    width, height = image_size
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    left, right = sorted((max(0, min(width, x1)), max(0, min(width, x2))))
    top, bottom = sorted((max(0, min(height, y1)), max(0, min(height, y2))))
    if right <= left or bottom <= top:
        raise ValueError(f"Invalid bbox: {(x1, y1, x2, y2)}")
    return (left, top, right, bottom)


def pil_to_batch(image):
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    return tensor.unsqueeze(0)


def make_grid(images, labels, columns=5, label_height=34):
    width, height = images[0].size
    rows = int(np.ceil(len(images) / columns))
    grid = Image.new("RGB", (width * columns, rows * (height + label_height)), "white")
    draw = ImageDraw.Draw(grid)
    for idx, (image, label) in enumerate(zip(images, labels)):
        row = idx // columns
        col = idx % columns
        x = col * width
        y = row * (height + label_height)
        draw.text((x + 10, y + 10), label, fill=(0, 0, 0))
        grid.paste(image.resize((width, height)), (x, y + label_height))
    return grid


def find_tag(checkpoint_dir, pattern, prefix, suffix, explicit_tag=None):
    if explicit_tag:
        return explicit_tag

    final_path = sorted(Path(checkpoint_dir).glob(pattern))
    if not final_path:
        return DEFAULT_FINAL_TAG

    base = final_path[-1].name
    if base.startswith(prefix):
        base = base[len(prefix) :]
    if base.endswith(suffix):
        base = base[: -len(suffix)]
    return base


def find_strategy_a_tag(checkpoint_dir, explicit_tag=None):
    checkpoint_dir = Path(checkpoint_dir)
    if explicit_tag:
        conv_path, lora_dir = strategy_a_checkpoint_paths(checkpoint_dir, checkpoint_tag=explicit_tag)
        if conv_path.exists() and lora_dir.exists():
            return explicit_tag
        missing = []
        if not conv_path.exists():
            missing.append(f"conv_in weights: {conv_path}")
        if not lora_dir.exists():
            missing.append(f"LoRA directory: {lora_dir}")
        raise FileNotFoundError(
            "Incomplete explicit Strategy A checkpoint tag.\n"
            + "\n".join(f"Missing {item}" for item in missing)
            + "\n"
            + summarize_strategy_a_checkpoints(checkpoint_dir)
        )

    lora_dirs = sorted(checkpoint_dir.glob("strategy_a_final_epoch_*_lora"))
    for lora_dir in reversed(lora_dirs):
        tag = lora_dir.name.removeprefix("strategy_a_").removesuffix("_lora")
        conv_path, _ = strategy_a_checkpoint_paths(checkpoint_dir, checkpoint_tag=tag)
        if conv_path.exists():
            return tag

    raise FileNotFoundError(
        "No complete final Strategy A checkpoint found. Strategy A needs both "
        "`strategy_a_<tag>_conv_in.pt` and `strategy_a_<tag>_lora`.\n"
        + summarize_strategy_a_checkpoints(checkpoint_dir)
    )


def release_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_strategy_a(args, source_batch, bbox_batch, dtype, ckpt_dir, tag):
    pipe = load_strategy_a_pipeline(
        args.model_name,
        Path(ckpt_dir),
        step=None,
        checkpoint_tag=tag,
        device=args.device,
        dtype=dtype,
    )
    output = generate_strategy_a(
        pipe,
        source_batch,
        bbox_batch,
        args.prompt,
        args.steps,
        args.guidance_scale,
        args.image_guidance_scale,
        args.seed,
        args.device,
        dtype,
    )
    del pipe
    release_cuda()
    return output


def run_strategy_b(args, source_image, source_batch, bbox, dtype, ckpt_dir, tag):
    pipe = load_strategy_b_pipeline(args.model_name, args.device, dtype)
    load_lora_checkpoint(pipe, ckpt_dir, tag)
    pipe.to(device=args.device, dtype=dtype)

    effective_bbox = expand_bbox(bbox, args.strategy_b_bbox_padding, source_image.size)
    bbox_mask = bbox_to_mask_tensor_a(effective_bbox, source_image.size)
    output = generate_strategy_b(
        pipe,
        source_batch,
        bbox_mask.unsqueeze(0),
        args.prompt,
        args.steps,
        args.guidance_scale,
        args.image_guidance_scale,
        args.strategy_b_latent_blend_strength,
        args.seed,
        args.device,
        dtype,
    )
    if not args.no_pixel_composite:
        output = composite_outside_bbox(source_image, output, bbox_mask)

    del pipe
    release_cuda()
    return output


def run_strategy_c(args, source_batch, bbox, dtype, ckpt_dir, tag):
    pipe = load_strategy_c_pipeline(args.model_name, args.device, dtype)
    controlnet = load_controlnet(
        pipe,
        ckpt_dir,
        tag,
        args.device,
        dtype,
        conditioning_channels=1,
    )
    bbox_mask = bbox_to_mask_tensor_c(bbox, (args.image_size, args.image_size)).unsqueeze(0)
    output = generate_strategy_c(
        pipe,
        controlnet,
        source_batch,
        bbox_mask,
        args.prompt,
        args.steps,
        args.guidance_scale,
        args.image_guidance_scale,
        args.controlnet_conditioning_scale,
        args.seed,
        args.device,
        dtype,
    )
    del controlnet
    del pipe
    release_cuda()
    return output


def run_strategy_cplus(args, source_batch, bbox, dtype, ckpt_dir, tag):
    pipe = load_strategy_c_pipeline(args.model_name, args.device, dtype)
    controlnet = load_controlnet(
        pipe,
        ckpt_dir,
        tag,
        args.device,
        dtype,
        conditioning_channels=2,
    )
    bbox_mask = bbox_to_inner_outer_mask_tensor(
        bbox,
        args.outer_bbox_padding,
        (args.image_size, args.image_size),
    ).unsqueeze(0)
    output = generate_strategy_c(
        pipe,
        controlnet,
        source_batch,
        bbox_mask,
        args.prompt,
        args.steps,
        args.guidance_scale,
        args.image_guidance_scale,
        args.controlnet_conditioning_scale,
        args.seed,
        args.device,
        dtype,
    )
    del controlnet
    del pipe
    release_cuda()
    return output


def show_image_with_tk(image, title):
    try:
        import tkinter as tk
        from PIL import ImageTk
    except Exception as exc:
        raise RuntimeError("Tk image viewer is unavailable.") from exc

    max_width = 1600
    max_height = 900
    display = image
    scale = min(max_width / image.width, max_height / image.height, 1.0)
    if scale < 1.0:
        display = image.resize(
            (int(image.width * scale), int(image.height * scale)),
            Image.BICUBIC,
        )

    root = tk.Tk()
    root.title(title)
    photo = ImageTk.PhotoImage(display)
    canvas = tk.Canvas(root, width=display.width, height=display.height)
    canvas.pack()
    canvas.create_image(0, 0, anchor="nw", image=photo)
    root.bind("<Escape>", lambda _event: root.destroy())
    root.bind("<Return>", lambda _event: root.destroy())
    root.mainloop()


def show_image(image, title):
    try:
        show_image_with_tk(image, title)
        return
    except Exception:
        pass

    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    plt.figure(figsize=(14, 4))
    plt.imshow(image)
    plt.title(title)
    plt.axis("off")
    plt.show()


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available; falling back to CPU.")
        args.device = "cpu"
    dtype = torch.float32 if args.fp32 or args.device == "cpu" else torch.float16

    image_path = Path(args.image).expanduser() if args.image else choose_image_path()
    source_image = load_demo_image(image_path, args.image_size)
    args.prompt = args.prompt or input("Edit prompt: ").strip()
    if not args.prompt:
        raise ValueError("Prompt cannot be empty.")

    bbox = normalize_bbox(args.bbox, source_image.size) if args.bbox else select_bbox_interactively(source_image)
    source_overlay = draw_bbox_overlay(source_image, bbox)
    source_batch = pil_to_batch(source_image)
    bbox_batch = bbox_to_mask_tensor_a(bbox, source_image.size).unsqueeze(0)

    checkpoint_root = Path(args.checkpoint_root)
    ckpt_a = Path(args.strategy_a_checkpoint_dir or checkpoint_root / "strategy_a")
    ckpt_b = Path(args.strategy_b_checkpoint_dir or checkpoint_root / "strategy_b")
    ckpt_c = Path(args.strategy_c_checkpoint_dir or checkpoint_root / "strategy_c")
    ckpt_cplus = Path(args.strategy_cplus_checkpoint_dir or checkpoint_root / "strategy_cplus")
    tag_a = find_strategy_a_tag(ckpt_a, args.strategy_a_tag)
    tag_b = find_tag(ckpt_b, "strategy_b_final_epoch_*_lora", "strategy_b_", "_lora", args.strategy_b_tag)
    tag_c = find_tag(ckpt_c, "strategy_c_final_epoch_*_controlnet", "strategy_c_", "_controlnet", args.strategy_c_tag)
    tag_cplus = find_tag(
        ckpt_cplus,
        "strategy_c_final_epoch_*_controlnet",
        "strategy_c_",
        "_controlnet",
        args.strategy_cplus_tag,
    )

    print(f"image: {image_path}")
    print(f"prompt: {args.prompt}")
    print(f"bbox_xyxy: {bbox}")
    print(f"strategy_a: dir={ckpt_a} tag={tag_a}")
    print(f"strategy_b: dir={ckpt_b} tag={tag_b}")
    print(f"strategy_c: dir={ckpt_c} tag={tag_c}")
    print(f"strategy_cplus: dir={ckpt_cplus} tag={tag_cplus}")

    outputs = {
        "Strategy A": run_strategy_a(args, source_batch, bbox_batch, dtype, ckpt_a, tag_a),
        "Strategy B": run_strategy_b(args, source_image, source_batch, bbox, dtype, ckpt_b, tag_b),
        "Strategy C": run_strategy_c(args, source_batch, bbox, dtype, ckpt_c, tag_c),
        "Strategy C+": run_strategy_cplus(args, source_batch, bbox, dtype, ckpt_cplus, tag_cplus),
    }

    grid = make_grid(
        [source_overlay, outputs["Strategy A"], outputs["Strategy B"], outputs["Strategy C"], outputs["Strategy C+"]],
        ["Input + bbox", "Strategy A", "Strategy B", "Strategy C", "Strategy C+"],
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_name or f"{image_path.stem}_bbox_demo_seed{args.seed}"
    grid_path = output_dir / f"{stem}_grid.png"
    overlay_path = output_dir / f"{stem}_input_bbox.png"
    info_path = output_dir / f"{stem}_info.txt"
    grid.save(grid_path)
    source_overlay.save(overlay_path)
    for label, image in outputs.items():
        image.save(output_dir / f"{stem}_{label.lower().replace(' ', '_').replace('+', 'plus')}.png")

    info = [
        f"image: {image_path}",
        f"prompt: {args.prompt}",
        f"bbox_xyxy: {bbox}",
        f"image_size: {args.image_size}",
        f"seed: {args.seed}",
        f"steps: {args.steps}",
        f"guidance_scale: {args.guidance_scale}",
        f"image_guidance_scale: {args.image_guidance_scale}",
        f"controlnet_conditioning_scale: {args.controlnet_conditioning_scale}",
        f"strategy_b_bbox_padding: {args.strategy_b_bbox_padding}",
        f"outer_bbox_padding: {args.outer_bbox_padding}",
        f"strategy_a_checkpoint: {ckpt_a} tag={tag_a}",
        f"strategy_b_checkpoint: {ckpt_b} tag={tag_b}",
        f"strategy_c_checkpoint: {ckpt_c} tag={tag_c}",
        f"strategy_cplus_checkpoint: {ckpt_cplus} tag={tag_cplus}",
        f"grid: {grid_path}",
    ]
    info_path.write_text("\n".join(info) + "\n", encoding="utf-8")

    print(f"grid: {grid_path}")
    print(f"info: {info_path}")
    if not args.no_show:
        show_image(grid, "Interactive bbox demo")


if __name__ == "__main__":
    main()

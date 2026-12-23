"""Outpaint Planner: size an outpaint canvas from a source image.

Pick a direction and either a pixel amount or a target aspect ratio. The node
caps the canvas at a megapixel budget, aligns it to the model's latent grid,
resizes the source to fit, and reports the per-side padding.

The source always spans the full edge it is not extended along (full height
for left/right, full width for up/down), so the outputs work both with
ImagePadForOutpaint-style workflows (image + pads) and with nodes that take a
canvas size and place the source themselves (canvas_width/height + direction).
"""

import comfy.utils

DIRECTIONS = [
    "extend_right",
    "extend_left",
    "extend_down",
    "extend_up",
    "extend_width_both",
    "extend_height_both",
]

ASPECTS = [
    "off",
    "1:1",
    "5:4", "4:3", "3:2", "16:10", "16:9", "2:1", "21:9", "32:9",
    "4:5", "3:4", "2:3", "10:16", "9:16", "1:2", "9:21",
]


class OutpaintPlanner:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "direction": (DIRECTIONS, {"default": "extend_right"}),
                "pixels": ("INT", {
                    "default": 512, "min": 8, "max": 8192, "step": 8,
                    "tooltip": "Pixels to add, measured on the original image (scaled down with it if "
                               "the canvas is over max_megapixels). For *_both, added to EACH side.",
                }),
                "target_aspect": (ASPECTS, {
                    "default": "off",
                    "tooltip": "Extend until the canvas has this aspect ratio (overrides pixels). "
                               "Must be wider than the image for right/left/width_both, "
                               "taller for down/up/height_both.",
                }),
                "max_megapixels": ("FLOAT", {
                    "default": 1.05, "min": 0.0, "max": 64.0, "step": 0.05,
                    "tooltip": "Canvas size limit; the image and added area shrink together to fit. "
                               "1.05 = 1024x1024, native for most current models. 0 = no limit. "
                               "Very small limits may be exceeded: the canvas never gets smaller "
                               "than one alignment step on the image's kept edge.",
                }),
                "alignment": ("INT", {
                    "default": 16, "min": 8, "max": 128, "step": 8,
                    "tooltip": "Canvas edges are multiples of this. 16 for most current models "
                               "(8x VAE + 2x2 patches); 8 is enough for SD1.5/SDXL.",
                }),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT", "INT", "INT", "INT", "INT", DIRECTIONS)
    RETURN_NAMES = ("image", "canvas_width", "canvas_height",
                    "pad_left", "pad_top", "pad_right", "pad_bottom", "direction")
    FUNCTION = "plan"
    CATEGORY = "ImageSaver/utils"
    DESCRIPTION = (
        "Plan an outpaint: extend the image by a pixel amount or to an aspect ratio, within a "
        "megapixel budget and aligned to the latent grid. Outputs the resized image, the canvas "
        "size and the padding per side (image + pads = canvas)."
    )

    def plan(self, image, direction, pixels, target_aspect, max_megapixels, alignment):
        a = alignment
        snap = lambda v: max(a, int(round(v / a)) * a)    # nearest multiple
        up = lambda v: -(-int(v) // a) * a                  # next multiple

        src_h, src_w = image.shape[1], image.shape[2]
        aspect = src_w / src_h
        horizontal = direction in ("extend_right", "extend_left", "extend_width_both")
        both = direction.endswith("_both")
        keep = src_h if horizontal else src_w   # edge the image spans fully
        added = pixels * (2 if both else 1)

        target = None
        if target_aspect != "off":
            n, d = (int(v) for v in target_aspect.split(":"))
            target = n / d
            if (target <= aspect) if horizontal else (target >= aspect):
                raise ValueError(
                    f"target_aspect {target_aspect} is not {'wider' if horizontal else 'taller'} "
                    f"than the image ({src_w}x{src_h}), so {direction} can't reach it. "
                    f"Pick a {'wider' if horizontal else 'taller'} ratio or the other axis."
                )

        def layout(edge):
            """(canvas_w, canvas_h, image_w, image_h) with the kept edge = `edge`."""
            if horizontal:
                img_w = max(1, int(round(edge * aspect)))
                w = snap(edge * target) if target else up(img_w + added * edge / keep)
                return max(w, up(img_w + a)), edge, img_w, edge
            img_h = max(1, int(round(edge / aspect)))
            h = snap(edge / target) if target else up(img_h + added * edge / keep)
            return edge, max(h, up(img_h + a)), edge, img_h

        # Round the kept edge up, not to nearest: when the budget allows, the
        # image is never shrunk, only stretched by < alignment px to fit the grid.
        edge = up(keep)
        cw, ch, iw, ih = layout(edge)
        limit = max_megapixels * 1e6
        if limit > 0 and cw * ch > limit:
            edge = max(a, int(edge * (limit / (cw * ch)) ** 0.5) // a * a)
            cw, ch, iw, ih = layout(edge)
            # Best effort: if even the smallest aligned canvas (kept edge = alignment)
            # is over the budget, use it anyway rather than distort the requested
            # extension or fail the run.
            while edge > a and cw * ch > limit:
                edge -= a
                cw, ch, iw, ih = layout(edge)

        extra = (cw - iw) if horizontal else (ch - ih)
        first = {"extend_right": 0, "extend_down": 0,
                 "extend_left": extra, "extend_up": extra}.get(direction, extra // 2)
        if horizontal:
            pads = (first, 0, extra - first, 0)
        else:
            pads = (0, first, 0, extra - first)

        out = image
        if (iw, ih) != (src_w, src_h):
            out = comfy.utils.common_upscale(image.movedim(-1, 1), iw, ih, "lanczos", "disabled").movedim(1, -1)
        return (out, cw, ch, *pads, direction)

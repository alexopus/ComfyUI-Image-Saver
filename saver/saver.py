from typing import Any, cast
from PIL.PngImagePlugin import PngInfo
from PIL.Image import Image
from PIL import features

import json
import piexif
import piexif.helper

EXTENSIONS = ['png', 'jpeg', 'jpg', 'webp', 'avif']
try:
    import pillow_jxl  # Registers the JPEG XL codec with Pillow.
except (ImportError, OSError):
    pass
else:
    EXTENSIONS.append('jxl')


def save_image(image: Image, filepath: str, extension: str, quality_jpeg_or_webp: int, lossless_webp: bool, optimize_png: bool, a111_params: str, prompt: dict[str, Any] | None, extra_pnginfo: dict[str, Any] | None, embed_workflow: bool) -> None:
    if extension == 'png':
        metadata = PngInfo()
        if a111_params:
            metadata.add_text("parameters", a111_params)

        if embed_workflow:
            if extra_pnginfo is not None:
                for k, v in extra_pnginfo.items():
                    metadata.add_text(k, json.dumps(v, separators=(',', ':')))
            if prompt is not None:
                metadata.add_text("prompt", json.dumps(prompt, separators=(',', ':')))

        image.save(filepath, pnginfo=metadata, optimize=optimize_png)
    else: # webp, jpeg, avif & jxl
        if extension == 'avif' and not features.check('avif'):
            raise RuntimeError("ComfyUI-Image-Saver: AVIF is not supported by the installed Pillow. Upgrade Pillow (>= 11.2, built with libavif) to save AVIF files.")

        if extension == 'jxl' and 'jxl' not in EXTENSIONS:
            raise RuntimeError("ComfyUI-Image-Saver: Install pillow-jxl-plugin and restart ComfyUI to save JPEG XL files.")

        if extension not in ('avif', 'jxl'):
            image.save(filepath, optimize=True, quality=quality_jpeg_or_webp, lossless=lossless_webp)

        # Native example adding workflow to exif:
        # https://github.com/comfyanonymous/ComfyUI/blob/095610717000bffd477a7e72988d1fb2299afacb/comfy_extras/nodes_images.py#L113
        pnginfo_json = {}
        prompt_json = {}
        if embed_workflow:
            if extra_pnginfo is not None:
                pnginfo_json = {piexif.ImageIFD.Make - i: f"{k}:{json.dumps(v, separators=(',', ':'))}" for i, (k, v) in enumerate(extra_pnginfo.items())}
            if prompt is not None:
                prompt_json = {piexif.ImageIFD.Model: f"prompt:{json.dumps(prompt, separators=(',', ':'))}"}

        def get_exif_bytes() -> bytes:
            exif_dict = ({
                "0th": pnginfo_json | prompt_json
                } if pnginfo_json or prompt_json else {}) | ({
                "Exif": {
                    piexif.ExifIFD.UserComment: cast(bytes, piexif.helper.UserComment.dump(a111_params, encoding="unicode"))
                },
            } if a111_params else {})
            return cast(bytes, piexif.dump(exif_dict))

        exif_bytes = get_exif_bytes()

        # piexif.insert only handles JPEG/WebP containers; for AVIF, Pillow (libavif) writes the EXIF item itself.
        # Same Make/Model layout as ComfyUI's native AVIF saver, so the frontend can load the workflow on drop.
        if extension == 'avif':
            image.save(filepath, format='AVIF', quality=quality_jpeg_or_webp, exif=exif_bytes)
            return

        if extension == 'jxl':
            # The JXL Exif box starts with a 4-byte TIFF offset instead of the JPEG Exif\0\0 prefix.
            jxl_exif = bytes(4) + exif_bytes[6:] if a111_params or pnginfo_json or prompt_json else b''
            image.save(filepath, format='JXL', lossless=True, lossless_jpeg=False, effort=7, use_container=True,
                       exif=jxl_exif, compress_metadata=False)
            return

        # JPEG format limits the EXIF bytes to a maximum of 65535 bytes
        if extension == "jpg" or extension == "jpeg":
            MAX_EXIF_SIZE = 65535
            if len(exif_bytes) > MAX_EXIF_SIZE and embed_workflow:
                print("ComfyUI-Image-Saver: Error: Workflow is too large, removing client request prompt.")
                prompt_json = {}
                exif_bytes = get_exif_bytes()
                if len(exif_bytes) > MAX_EXIF_SIZE:
                    print("ComfyUI-Image-Saver: Error: Workflow is still too large, cannot embed workflow!")
                    pnginfo_json = {}
                    exif_bytes = get_exif_bytes()
            if len(exif_bytes) > MAX_EXIF_SIZE:
                print("ComfyUI-Image-Saver: Error: Metadata exceeds maximum size for JPEG. Cannot save metadata.")
                return

        piexif.insert(exif_bytes, filepath)

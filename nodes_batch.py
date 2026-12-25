from comfy_api.latest import io
from comfy_extras.nodes_post_processing import batch_images


class BatchImagesOptional(io.ComfyNode):
    """Core's Batch Images, but every slot is optional: unconnected (or bypassed) inputs are skipped."""
    NODE_ID = "Batch Images Optional (Image Saver)"

    @classmethod
    def define_schema(cls) -> io.Schema:
        # optional=True on the template makes every generated imageN slot optional
        autogrow_template = io.Autogrow.TemplatePrefix(
            io.Image.Input("image", optional=True), prefix="image", min=1, max=50)
        return io.Schema(
            node_id=cls.NODE_ID,
            display_name="Batch Images Optional (Image Saver)",
            category="ImageSaver/utils",
            description="Combines the connected images into one batch, skipping unconnected inputs. "
                        "Like core's Batch Images, images are resized to the first image's size. "
                        "With nothing connected it outputs None, so a switch node can fall back to another input.",
            search_aliases=["batch images", "image batch", "combine images", "stack images", "optional"],
            inputs=[
                io.Autogrow.Input("images", template=autogrow_template, optional=True),
            ],
            outputs=[
                io.Image.Output(),
            ],
        )

    @classmethod
    def execute(cls, images: io.Autogrow.Type = None) -> io.NodeOutput:
        connected = [image for image in (images or {}).values() if image is not None]
        if not connected:
            # output None so a downstream switch (e.g. rgthree Any Switch) can fall through to its next input
            return io.NodeOutput(None)
        return io.NodeOutput(batch_images(connected))

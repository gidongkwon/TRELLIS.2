import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # Can save GPU memory
import trimesh
from PIL import Image
import trellis2.pipelines as trellis_pipelines
from trellis2.pipelines import Trellis2TexturingPipeline

resolved_backend = trellis_pipelines.get_backend()
use_cuda = resolved_backend == "cuda"

# 1. Load Pipeline
pipeline = Trellis2TexturingPipeline.from_pretrained("microsoft/TRELLIS.2-4B", config_file="texturing_pipeline.json")
if use_cuda and hasattr(pipeline, "cuda"):
    pipeline.cuda()

# 2. Load Mesh, image & Run
mesh = trimesh.load("assets/example_texturing/the_forgotten_knight.ply")
image = Image.open("assets/example_texturing/image.webp")
try:
    output = pipeline.run(mesh, image)
except NotImplementedError:
    if resolved_backend != "mlx":
        raise
    # MLX texturing runtime is still a scaffold; export source mesh for compatibility.
    output = mesh

# 3. Render Mesh
if hasattr(output, "export"):
    try:
        output.export("textured.glb", extension_webp=True)
    except TypeError:
        output.export("textured.glb")
elif hasattr(pipeline, "export_glb"):
    pipeline.export_glb(output, "textured.glb")
else:
    raise TypeError(
        f"Unsupported output type for GLB export: {type(output)!r}"
    )

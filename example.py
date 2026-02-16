import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # Can save GPU memory
from PIL import Image
import torch
import trellis2.pipelines as trellis_pipelines
from trellis2.pipelines import Trellis2ImageTo3DPipeline

try:
    import o_voxel
except Exception:
    o_voxel = None

resolved_backend = trellis_pipelines.get_backend()
use_cuda = resolved_backend == "cuda"
glb_backend = "cuda" if use_cuda else "cpu"

envmap = None
if use_cuda:
    import cv2
    import imageio
    from trellis2.utils import render_utils
    from trellis2.renderers import EnvMap

    device = torch.device("cuda")
    # 1. Setup Environment Map
    envmap = EnvMap(torch.tensor(
        cv2.cvtColor(cv2.imread('assets/hdri/forest.exr', cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB),
        dtype=torch.float32, device=device
    ))

# 2. Load Pipeline
pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
if use_cuda and hasattr(pipeline, "cuda"):
    pipeline.cuda()

# 3. Load Image & Run
image = Image.open("assets/example_image/T.png")
result = pipeline.run(image)
mesh = result[0] if isinstance(result, (list, tuple)) else result
if use_cuda and hasattr(mesh, "simplify"):
    mesh.simplify(16777216) # nvdiffrast limit

# 4. Render Video (CUDA-only path)
if use_cuda and envmap is not None:
    video = render_utils.make_pbr_vis_frames(render_utils.render_video(mesh, envmap=envmap))
    imageio.mimsave("sample.mp4", video, fps=15)

# 5. Export to GLB
if (
    o_voxel is not None and
    all(hasattr(mesh, k) for k in ("vertices", "faces", "attrs", "coords", "layout", "voxel_size"))
):
    glb = o_voxel.postprocess.to_glb(
        vertices            =   mesh.vertices,
        faces               =   mesh.faces,
        attr_volume         =   mesh.attrs,
        coords              =   mesh.coords,
        attr_layout         =   mesh.layout,
        voxel_size          =   mesh.voxel_size,
        aabb                =   [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target   =   1000000,
        texture_size        =   4096,
        remesh              =   True,
        remesh_band         =   1,
        remesh_project      =   0,
        verbose             =   True,
        backend             =   glb_backend,
    )
    glb.export("sample.glb", extension_webp=True)
elif hasattr(mesh, "export"):
    try:
        mesh.export("sample.glb", extension_webp=True)
    except TypeError:
        mesh.export("sample.glb")
elif hasattr(pipeline, "export_glb"):
    pipeline.export_glb(mesh, "sample.glb")
else:
    raise TypeError(
        f"Unsupported mesh result type for GLB export: {type(mesh)!r}"
    )

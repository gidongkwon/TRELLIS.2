from typing import *
from tqdm import tqdm
import numpy as np
import torch
import cv2
from PIL import Image
import trimesh
import trimesh.visual


def _planar_uv(vertices: np.ndarray) -> np.ndarray:
    if vertices.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    vmin = vertices.min(axis=0)
    vmax = vertices.max(axis=0)
    extent = np.maximum(vmax - vmin, 1e-8)
    axes = np.argsort(extent)[::-1][:2]
    uvs = np.empty((vertices.shape[0], 2), dtype=np.float32)
    uvs[:, 0] = (vertices[:, axes[0]] - vmin[axes[0]]) / extent[axes[0]]
    uvs[:, 1] = (vertices[:, axes[1]] - vmin[axes[1]]) / extent[axes[1]]
    return np.clip(uvs, 0.0, 1.0)


def _build_sparse_lookup(
    coords: np.ndarray,
    attrs: np.ndarray,
    grid_size: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords_i64 = np.asarray(coords, dtype=np.int64).reshape(-1, 3)
    attrs_f32 = np.asarray(attrs, dtype=np.float32)
    if attrs_f32.ndim == 1:
        attrs_f32 = attrs_f32[:, None]
    grid_i64 = np.asarray(grid_size, dtype=np.int64)
    multipliers = np.array([1, grid_i64[0], grid_i64[0] * grid_i64[1]], dtype=np.int64)
    keys = (coords_i64 * multipliers[None, :]).sum(axis=1)
    order = np.argsort(keys)
    return keys[order], attrs_f32[order], multipliers


def _sample_sparse_nearest(
    points: np.ndarray,
    aabb_min: np.ndarray,
    voxel_size: np.ndarray,
    grid_size: np.ndarray,
    sparse_keys: np.ndarray,
    sparse_attrs: np.ndarray,
    key_multipliers: np.ndarray,
) -> np.ndarray:
    if sparse_attrs.ndim != 2:
        return np.zeros((points.shape[0], 0), dtype=np.float32)
    if points.shape[0] == 0:
        return np.zeros((0, sparse_attrs.shape[1]), dtype=np.float32)
    if sparse_keys.shape[0] == 0:
        return np.zeros((points.shape[0], sparse_attrs.shape[1]), dtype=np.float32)

    safe_voxel = np.where(np.abs(voxel_size) > 1e-8, voxel_size, 1.0)
    grid = np.rint((points - aabb_min[None, :]) / safe_voxel[None, :]).astype(np.int64)
    grid = np.clip(grid, 0, grid_size[None, :] - 1)
    query_keys = (grid * key_multipliers[None, :]).sum(axis=1)
    idx = np.searchsorted(sparse_keys, query_keys)

    valid = idx < sparse_keys.shape[0]
    matched = np.zeros_like(valid, dtype=bool)
    matched[valid] = sparse_keys[idx[valid]] == query_keys[valid]
    out = np.zeros((points.shape[0], sparse_attrs.shape[1]), dtype=np.float32)
    out[matched] = sparse_attrs[idx[matched]]
    return out


def _cpu_rasterize_and_sample(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    texture_size: int,
    aabb_min: np.ndarray,
    voxel_size: np.ndarray,
    grid_size: np.ndarray,
    sparse_keys: np.ndarray,
    sparse_attrs: np.ndarray,
    key_multipliers: np.ndarray,
    use_tqdm: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    attr_dim = sparse_attrs.shape[1] if sparse_attrs.ndim == 2 else 0
    attrs = np.zeros((texture_size, texture_size, attr_dim), dtype=np.float32)
    mask = np.zeros((texture_size, texture_size), dtype=bool)
    if vertices.shape[0] == 0 or faces.shape[0] == 0 or attr_dim == 0:
        return attrs, mask

    depth = np.full((texture_size, texture_size), np.inf, dtype=np.float32)
    uv_pixels = np.empty((uvs.shape[0], 2), dtype=np.float32)
    uv_pixels[:, 0] = np.clip(uvs[:, 0], 0.0, 1.0) * float(texture_size - 1)
    uv_pixels[:, 1] = np.clip(uvs[:, 1], 0.0, 1.0) * float(texture_size - 1)

    face_indices = range(faces.shape[0])
    if use_tqdm:
        face_indices = tqdm(face_indices, desc="CPU texture baking", leave=False)

    for face_idx in face_indices:
        tri_idx = faces[face_idx]
        tri_uv = uv_pixels[tri_idx]
        tri_pos = vertices[tri_idx]

        min_x = max(int(np.floor(tri_uv[:, 0].min())), 0)
        max_x = min(int(np.ceil(tri_uv[:, 0].max())), texture_size - 1)
        min_y = max(int(np.floor(tri_uv[:, 1].min())), 0)
        max_y = min(int(np.ceil(tri_uv[:, 1].max())), texture_size - 1)
        if min_x > max_x or min_y > max_y:
            continue

        x0, y0 = tri_uv[0]
        x1, y1 = tri_uv[1]
        x2, y2 = tri_uv[2]
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if np.abs(denom) < 1e-8:
            continue

        xs = np.arange(min_x, max_x + 1, dtype=np.float32)
        ys = np.arange(min_y, max_y + 1, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        pos = (
            w0[..., None] * tri_pos[0][None, None, :]
            + w1[..., None] * tri_pos[1][None, None, :]
            + w2[..., None] * tri_pos[2][None, None, :]
        ).astype(np.float32)
        tri_depth = pos[..., 2]

        depth_view = depth[min_y : max_y + 1, min_x : max_x + 1]
        update = inside & (tri_depth < depth_view)
        if not np.any(update):
            continue

        sampled = _sample_sparse_nearest(
            points=pos[update],
            aabb_min=aabb_min,
            voxel_size=voxel_size,
            grid_size=grid_size,
            sparse_keys=sparse_keys,
            sparse_attrs=sparse_attrs,
            key_multipliers=key_multipliers,
        )
        attrs_view = attrs[min_y : max_y + 1, min_x : max_x + 1]
        attrs_view[update] = sampled
        depth_view[update] = tri_depth[update]
        mask_view = mask[min_y : max_y + 1, min_x : max_x + 1]
        mask_view[update] = True

    return attrs, mask


def _extract_attr(
    attrs: np.ndarray,
    attr_layout: Dict[str, slice],
    key: str,
    channels: int,
    default: float,
) -> np.ndarray:
    if key in attr_layout:
        out = attrs[..., attr_layout[key]]
        if out.ndim == 2:
            out = out[..., None]
    else:
        out = np.full((*attrs.shape[:2], channels), default, dtype=np.float32)

    if channels == 1:
        if out.ndim == 2:
            out = out[..., None]
        out = out[..., :1]
    elif channels == 3:
        if out.shape[-1] >= 3:
            out = out[..., :3]
        elif out.shape[-1] == 2:
            out = np.concatenate([out, out[..., :1]], axis=-1)
        elif out.shape[-1] == 1:
            out = np.repeat(out, 3, axis=-1)
        else:
            out = np.full((*attrs.shape[:2], 3), default, dtype=np.float32)
    else:
        out = out[..., :channels]
    return out.astype(np.float32)


def to_glb(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    attr_volume: torch.Tensor,
    coords: torch.Tensor,
    attr_layout: Dict[str, slice],
    aabb: Union[list, tuple, np.ndarray, torch.Tensor],
    voxel_size: Union[float, list, tuple, np.ndarray, torch.Tensor] = None,
    grid_size: Union[int, list, tuple, np.ndarray, torch.Tensor] = None,
    decimation_target: int = 1000000,
    texture_size: int = 2048,
    remesh: bool = False,
    remesh_band: float = 1,
    remesh_project: float = 0.9,
    mesh_cluster_threshold_cone_half_angle_rad=np.radians(90.0),
    mesh_cluster_refine_iterations=0,
    mesh_cluster_global_iterations=1,
    mesh_cluster_smooth_strength=1,
    verbose: bool = False,
    use_tqdm: bool = False,
    backend: str = 'cuda',
):
    """
    Convert an extracted mesh to a GLB file.
    Performs cleaning, optional remeshing, UV unwrapping, and texture baking from a volume.
    
    Args:
        vertices: (N, 3) tensor of vertex positions
        faces: (M, 3) tensor of vertex indices
        attr_volume: (L, C) features of a sprase tensor for attribute interpolation
        coords: (L, 3) tensor of coordinates for each voxel
        attr_layout: dictionary of slice objects for each attribute
        aabb: (2, 3) tensor of minimum and maximum coordinates of the volume
        voxel_size: (3,) tensor of size of each voxel
        grid_size: (3,) tensor of number of voxels in each dimension
        decimation_target: target number of vertices for mesh simplification
        texture_size: size of the texture for baking
        remesh: whether to perform remeshing
        remesh_band: size of the remeshing band
        remesh_project: projection factor for remeshing
        mesh_cluster_threshold_cone_half_angle_rad: threshold for cone-based clustering in uv unwrapping
        mesh_cluster_refine_iterations: number of iterations for refining clusters in uv unwrapping
        mesh_cluster_global_iterations: number of global iterations for clustering in uv unwrapping
        mesh_cluster_smooth_strength: strength of smoothing for clustering in uv unwrapping
        verbose: whether to print verbose messages
        use_tqdm: whether to use tqdm to display progress bar
        backend: execution backend, one of {'cuda', 'cpu'}
    """
    if backend not in {'cuda', 'cpu'}:
        raise ValueError(f"Unsupported backend '{backend}'. Expected one of {{'cuda', 'cpu'}}.")

    # --- Input Normalization (AABB, Voxel Size, Grid Size) ---
    if isinstance(aabb, (list, tuple)):
        aabb = np.array(aabb)
    if isinstance(aabb, np.ndarray):
        aabb = torch.tensor(aabb, dtype=torch.float32, device=coords.device)
    assert isinstance(aabb, torch.Tensor), f"aabb must be a list, tuple, np.ndarray, or torch.Tensor, but got {type(aabb)}"
    assert aabb.dim() == 2, f"aabb must be a 2D tensor, but got {aabb.shape}"
    assert aabb.size(0) == 2, f"aabb must have 2 rows, but got {aabb.size(0)}"
    assert aabb.size(1) == 3, f"aabb must have 3 columns, but got {aabb.size(1)}"

    # Calculate grid dimensions based on AABB and voxel size
    if voxel_size is not None:
        if isinstance(voxel_size, float):
            voxel_size = [voxel_size, voxel_size, voxel_size]
        if isinstance(voxel_size, (list, tuple)):
            voxel_size = np.array(voxel_size)
        if isinstance(voxel_size, np.ndarray):
            voxel_size = torch.tensor(voxel_size, dtype=torch.float32, device=coords.device)
        grid_size = ((aabb[1] - aabb[0]) / voxel_size).round().int()
    else:
        assert grid_size is not None, "Either voxel_size or grid_size must be provided"
        if isinstance(grid_size, int):
            grid_size = [grid_size, grid_size, grid_size]
        if isinstance(grid_size, (list, tuple)):
            grid_size = np.array(grid_size)
        if isinstance(grid_size, np.ndarray):
            grid_size = torch.tensor(grid_size, dtype=torch.int32, device=coords.device)
        voxel_size = (aabb[1] - aabb[0]) / grid_size
    
    # Assertions for dimensions
    assert isinstance(voxel_size, torch.Tensor)
    assert voxel_size.dim() == 1 and voxel_size.size(0) == 3
    assert isinstance(grid_size, torch.Tensor)
    assert grid_size.dim() == 1 and grid_size.size(0) == 3
    
    if use_tqdm:
        pbar = tqdm(total=6, desc="Extracting GLB")
    if verbose:
        print(f"Original mesh: {vertices.shape[0]} vertices, {faces.shape[0]} faces")

    if backend == 'cuda':
        try:
            from flex_gemm.ops.grid_sample import grid_sample_3d
            import nvdiffrast.torch as dr
            import cumesh
        except Exception as exc:
            raise ImportError(
                "CUDA backend requires 'cumesh', 'nvdiffrast', and 'flex_gemm'. "
                "Install CUDA extras to use backend='cuda'."
            ) from exc

        aabb_cuda = aabb.to(device='cuda')
        voxel_size_cuda = voxel_size.to(device='cuda')
        grid_size_cuda = grid_size.to(device='cuda')
        coords_cuda = coords.to(device='cuda')
        attr_volume_cuda = attr_volume.to(device='cuda')

        # Move data to GPU
        vertices = vertices.cuda()
        faces = faces.cuda()

        # Initialize CUDA mesh handler
        mesh = cumesh.CuMesh()
        mesh.init(vertices, faces)

        # --- Initial Mesh Cleaning ---
        # Fills holes as much as we can before processing
        mesh.fill_holes(max_hole_perimeter=3e-2)
        if verbose:
            print(f"After filling holes: {mesh.num_vertices} vertices, {mesh.num_faces} faces")
        vertices, faces = mesh.read()
        if use_tqdm:
            pbar.update(1)

        # Build BVH for the current mesh to guide remeshing
        if use_tqdm:
            pbar.set_description("Building BVH")
        if verbose:
            print(f"Building BVH for current mesh...", end='', flush=True)
        bvh = cumesh.cuBVH(vertices, faces)
        if use_tqdm:
            pbar.update(1)
        if verbose:
            print("Done")

        if use_tqdm:
            pbar.set_description("Cleaning mesh")
        if verbose:
            print("Cleaning mesh...")

        # --- Branch 1: Standard Pipeline (Simplification & Cleaning) ---
        if not remesh:
            # Step 1: Aggressive simplification (3x target)
            mesh.simplify(decimation_target * 3, verbose=verbose)
            if verbose:
                print(f"After inital simplification: {mesh.num_vertices} vertices, {mesh.num_faces} faces")

            # Step 2: Clean up topology (duplicates, non-manifolds, isolated parts)
            mesh.remove_duplicate_faces()
            mesh.repair_non_manifold_edges()
            mesh.remove_small_connected_components(1e-5)
            mesh.fill_holes(max_hole_perimeter=3e-2)
            if verbose:
                print(f"After initial cleanup: {mesh.num_vertices} vertices, {mesh.num_faces} faces")

            # Step 3: Final simplification to target count
            mesh.simplify(decimation_target, verbose=verbose)
            if verbose:
                print(f"After final simplification: {mesh.num_vertices} vertices, {mesh.num_faces} faces")

            # Step 4: Final Cleanup loop
            mesh.remove_duplicate_faces()
            mesh.repair_non_manifold_edges()
            mesh.remove_small_connected_components(1e-5)
            mesh.fill_holes(max_hole_perimeter=3e-2)
            if verbose:
                print(f"After final cleanup: {mesh.num_vertices} vertices, {mesh.num_faces} faces")

            # Step 5: Unify face orientations
            mesh.unify_face_orientations()

        # --- Branch 2: Remeshing Pipeline ---
        else:
            center = aabb_cuda.mean(dim=0)
            scale = (aabb_cuda[1] - aabb_cuda[0]).max().item()
            resolution = grid_size_cuda.max().item()

            # Perform Dual Contouring remeshing (rebuilds topology)
            mesh.init(*cumesh.remeshing.remesh_narrow_band_dc(
                vertices, faces,
                center=center,
                scale=(resolution + 3 * remesh_band) / resolution * scale,
                resolution=resolution,
                band=remesh_band,
                project_back=remesh_project,  # Snaps vertices back to original surface
                verbose=verbose,
                bvh=bvh,
            ))
            if verbose:
                print(f"After remeshing: {mesh.num_vertices} vertices, {mesh.num_faces} faces")

            # Simplify and clean the remeshed result (similar logic to above)
            mesh.simplify(decimation_target, verbose=verbose)
            if verbose:
                print(f"After simplifying: {mesh.num_vertices} vertices, {mesh.num_faces} faces")

        if use_tqdm:
            pbar.update(1)
        if verbose:
            print("Done")

        # --- UV Parameterization ---
        if use_tqdm:
            pbar.set_description("Parameterizing new mesh")
        if verbose:
            print("Parameterizing new mesh...")

        out_vertices, out_faces, out_uvs, out_vmaps = mesh.uv_unwrap(
            compute_charts_kwargs={
                "threshold_cone_half_angle_rad": mesh_cluster_threshold_cone_half_angle_rad,
                "refine_iterations": mesh_cluster_refine_iterations,
                "global_iterations": mesh_cluster_global_iterations,
                "smooth_strength": mesh_cluster_smooth_strength,
            },
            return_vmaps=True,
            verbose=verbose,
        )
        out_vertices = out_vertices.cuda()
        out_faces = out_faces.cuda()
        out_uvs = out_uvs.cuda()
        out_vmaps = out_vmaps.cuda()
        mesh.compute_vertex_normals()
        out_normals = mesh.read_vertex_normals()[out_vmaps]

        if use_tqdm:
            pbar.update(1)
        if verbose:
            print("Done")

        # --- Texture Baking (Attribute Sampling) ---
        if use_tqdm:
            pbar.set_description("Sampling attributes")
        if verbose:
            print("Sampling attributes...", end='', flush=True)

        # Setup differentiable rasterizer context
        ctx = dr.RasterizeCudaContext()
        # Prepare UV coordinates for rasterization (rendering in UV space)
        uvs_rast = torch.cat(
            [out_uvs * 2 - 1, torch.zeros_like(out_uvs[:, :1]), torch.ones_like(out_uvs[:, :1])],
            dim=-1
        ).unsqueeze(0)
        rast = torch.zeros((1, texture_size, texture_size, 4), device='cuda', dtype=torch.float32)

        # Rasterize in chunks to save memory
        for i in range(0, out_faces.shape[0], 100000):
            rast_chunk, _ = dr.rasterize(
                ctx, uvs_rast, out_faces[i:i+100000],
                resolution=[texture_size, texture_size],
            )
            mask_chunk = rast_chunk[..., 3:4] > 0
            rast_chunk[..., 3:4] += i  # Store face ID in alpha channel
            rast = torch.where(mask_chunk, rast_chunk, rast)

        # Mask of valid pixels in texture
        mask = rast[0, ..., 3] > 0

        # Interpolate 3D positions in UV space (finding 3D coord for every texel)
        pos = dr.interpolate(out_vertices.unsqueeze(0), rast, out_faces)[0][0]
        valid_pos = pos[mask]

        # Map these positions back to the *original* high-res mesh to get accurate attributes
        # This corrects geometric errors introduced by simplification/remeshing
        _, face_id, uvw = bvh.unsigned_distance(valid_pos, return_uvw=True)
        orig_tri_verts = vertices[faces[face_id.long()]]  # (N_new, 3, 3)
        valid_pos = (orig_tri_verts * uvw.unsqueeze(-1)).sum(dim=1)

        # Trilinear sampling from the attribute volume (Color, Material props)
        attrs = torch.zeros(texture_size, texture_size, attr_volume_cuda.shape[1], device='cuda')
        attrs[mask] = grid_sample_3d(
            attr_volume_cuda,
            torch.cat([torch.zeros_like(coords_cuda[:, :1]), coords_cuda], dim=-1),
            shape=torch.Size([1, attr_volume_cuda.shape[1], *grid_size_cuda.tolist()]),
            grid=((valid_pos - aabb_cuda[0]) / voxel_size_cuda).reshape(1, -1, 3),
            mode='trilinear',
        )
        if use_tqdm:
            pbar.update(1)
        if verbose:
            print("Done")

        # --- Texture Post-Processing & Material Construction ---
        if use_tqdm:
            pbar.set_description("Finalizing mesh")
        if verbose:
            print("Finalizing mesh...", end='', flush=True)

        mask = mask.cpu().numpy()

        # Extract channels based on layout (BaseColor, Metallic, Roughness, Alpha)
        base_color = np.clip(attrs[..., attr_layout['base_color']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
        metallic = np.clip(attrs[..., attr_layout['metallic']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
        roughness = np.clip(attrs[..., attr_layout['roughness']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
        alpha = np.clip(attrs[..., attr_layout['alpha']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
        alpha_mode = 'OPAQUE'

        # Inpainting: fill gaps (dilation) to prevent black seams at UV boundaries
        mask_inv = (~mask).astype(np.uint8)
        base_color = cv2.inpaint(base_color, mask_inv, 3, cv2.INPAINT_TELEA)
        metallic = cv2.inpaint(metallic, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
        roughness = cv2.inpaint(roughness, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
        alpha = cv2.inpaint(alpha, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]

        # Create PBR material
        # Standard PBR packs Metallic and Roughness into Blue and Green channels
        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(np.concatenate([base_color, alpha], axis=-1)),
            baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
            metallicRoughnessTexture=Image.fromarray(np.concatenate([np.zeros_like(metallic), roughness, metallic], axis=-1)),
            metallicFactor=1.0,
            roughnessFactor=1.0,
            alphaMode=alpha_mode,
            doubleSided=True if not remesh else False,
        )

        # --- Coordinate System Conversion & Final Object ---
        vertices_np = out_vertices.cpu().numpy()
        faces_np = out_faces.cpu().numpy()
        uvs_np = out_uvs.cpu().numpy()
        normals_np = out_normals.cpu().numpy()

        # Swap Y and Z axes, invert Y (common conversion for GLB compatibility)
        vertices_np[:, 1], vertices_np[:, 2] = vertices_np[:, 2], -vertices_np[:, 1]
        normals_np[:, 1], normals_np[:, 2] = normals_np[:, 2], -normals_np[:, 1]
        uvs_np[:, 1] = 1 - uvs_np[:, 1]  # Flip UV V-coordinate

        textured_mesh = trimesh.Trimesh(
            vertices=vertices_np,
            faces=faces_np,
            vertex_normals=normals_np,
            process=False,
            visual=trimesh.visual.TextureVisuals(uv=uvs_np, material=material)
        )

        if use_tqdm:
            pbar.update(1)
            pbar.close()
        if verbose:
            print("Done")

        return textured_mesh

    # --- CPU backend ---
    if use_tqdm:
        pbar.set_description("Cleaning mesh (CPU)")
    if verbose:
        print("Using CPU backend")

    mesh = trimesh.Trimesh(
        vertices=vertices.detach().cpu().numpy().astype(np.float32, copy=False),
        faces=faces.detach().cpu().numpy().astype(np.int64, copy=False),
        process=False,
    )
    mesh.remove_unreferenced_vertices()
    if hasattr(mesh, 'merge_vertices'):
        try:
            mesh.merge_vertices()
        except Exception:
            if verbose:
                print("merge_vertices failed; continuing without merge.")
    mesh.remove_unreferenced_vertices()

    if decimation_target is not None and decimation_target > 0 and mesh.faces.shape[0] > int(decimation_target * 2):
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=int(decimation_target * 2))
        except Exception:
            if verbose:
                print("CPU decimation unavailable; continuing without simplification.")

    if remesh and verbose:
        print("CPU backend does not support remesh; using cleaned mesh without remeshing.")

    if use_tqdm:
        pbar.update(1)

    if use_tqdm:
        pbar.set_description("Parameterizing mesh (CPU)")

    uvs_np = None
    if getattr(mesh.visual, 'uv', None) is not None:
        uv_candidate = np.asarray(mesh.visual.uv)
        if uv_candidate.shape[0] == mesh.vertices.shape[0]:
            uvs_np = uv_candidate.astype(np.float32)
    if uvs_np is None:
        try:
            unwrapped = mesh.unwrap()
            uv_candidate = getattr(unwrapped.visual, 'uv', None)
            if uv_candidate is not None:
                mesh = unwrapped
                uvs_np = np.asarray(uv_candidate, dtype=np.float32)
        except Exception:
            uvs_np = None
    if uvs_np is None or uvs_np.shape[0] != mesh.vertices.shape[0]:
        uvs_np = _planar_uv(np.asarray(mesh.vertices, dtype=np.float32))

    if use_tqdm:
        pbar.update(1)

    if use_tqdm:
        pbar.set_description("Sampling attributes (CPU)")

    attr_volume_np = attr_volume.detach().cpu().numpy().astype(np.float32, copy=False)
    coords_np = coords.detach().cpu().numpy().astype(np.int64, copy=False)
    aabb_np = aabb.detach().cpu().numpy().astype(np.float32, copy=False)
    voxel_size_np = voxel_size.detach().cpu().numpy().astype(np.float32, copy=False)
    grid_size_np = grid_size.detach().cpu().numpy().astype(np.int64, copy=False)

    sparse_keys, sparse_attrs, key_multipliers = _build_sparse_lookup(
        coords=coords_np,
        attrs=attr_volume_np,
        grid_size=grid_size_np,
    )
    attrs, mask = _cpu_rasterize_and_sample(
        vertices=np.asarray(mesh.vertices, dtype=np.float32),
        faces=np.asarray(mesh.faces, dtype=np.int64),
        uvs=uvs_np,
        texture_size=texture_size,
        aabb_min=aabb_np[0],
        voxel_size=voxel_size_np,
        grid_size=grid_size_np,
        sparse_keys=sparse_keys,
        sparse_attrs=sparse_attrs,
        key_multipliers=key_multipliers,
        use_tqdm=use_tqdm,
    )

    if use_tqdm:
        pbar.update(1)

    if use_tqdm:
        pbar.set_description("Finalizing mesh (CPU)")

    base_color = _extract_attr(attrs, attr_layout, 'base_color', channels=3, default=1.0)
    metallic = _extract_attr(attrs, attr_layout, 'metallic', channels=1, default=0.0)
    roughness = _extract_attr(attrs, attr_layout, 'roughness', channels=1, default=1.0)
    alpha = _extract_attr(attrs, attr_layout, 'alpha', channels=1, default=1.0)
    alpha_mode = 'OPAQUE'

    base_color = np.clip(base_color * 255.0, 0, 255).astype(np.uint8)
    metallic = np.clip(metallic * 255.0, 0, 255).astype(np.uint8)
    roughness = np.clip(roughness * 255.0, 0, 255).astype(np.uint8)
    alpha = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)

    mask_inv = (~mask).astype(np.uint8)
    if np.any(mask_inv):
        base_color = cv2.inpaint(base_color, mask_inv, 3, cv2.INPAINT_TELEA)
        metallic = cv2.inpaint(metallic[..., 0], mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
        roughness = cv2.inpaint(roughness[..., 0], mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
        alpha = cv2.inpaint(alpha[..., 0], mask_inv, 1, cv2.INPAINT_TELEA)[..., None]

    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(np.concatenate([base_color, alpha], axis=-1)),
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicRoughnessTexture=Image.fromarray(
            np.concatenate([np.zeros_like(metallic), roughness, metallic], axis=-1)
        ),
        metallicFactor=1.0,
        roughnessFactor=1.0,
        alphaMode=alpha_mode,
        doubleSided=True,
    )

    if use_tqdm:
        pbar.update(1)

    vertices_np = np.asarray(mesh.vertices, dtype=np.float32).copy()
    faces_np = np.asarray(mesh.faces, dtype=np.int64)
    normals_np = np.asarray(mesh.vertex_normals, dtype=np.float32)
    if normals_np.shape[0] != vertices_np.shape[0]:
        normals_np = np.zeros_like(vertices_np, dtype=np.float32)
    uvs_np = np.asarray(uvs_np, dtype=np.float32).copy()

    y = vertices_np[:, 1].copy()
    z = vertices_np[:, 2].copy()
    vertices_np[:, 1] = z
    vertices_np[:, 2] = -y

    ny = normals_np[:, 1].copy()
    nz = normals_np[:, 2].copy()
    normals_np[:, 1] = nz
    normals_np[:, 2] = -ny
    uvs_np[:, 1] = 1.0 - uvs_np[:, 1]

    if use_tqdm:
        pbar.update(1)

    textured_mesh = trimesh.Trimesh(
        vertices=vertices_np,
        faces=faces_np,
        vertex_normals=normals_np,
        process=False,
        visual=trimesh.visual.TextureVisuals(uv=uvs_np, material=material),
    )

    if use_tqdm:
        pbar.update(1)
        pbar.close()
    if verbose:
        print("Done")
    return textured_mesh

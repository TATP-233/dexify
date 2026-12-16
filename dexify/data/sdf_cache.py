"""Packed/lazy fine+coarse object SDF grids and compile-friendly batched trilinear lookup."""

from __future__ import annotations

import fcntl
import glob
import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from ..core.constants import const
from ..core.rotations import mv3

SDF_EXTENT = 0.30
SDF_N = 128
SDF_CROP_MARGIN = 0.10
SDF_NC = 33
SDF_CHUNK = ".sdf_chunk"


def _sdf_cache_path(mesh_path: str, extent: float, N: int, mesh_scale: float) -> Path:
    mesh_path_p = Path(mesh_path)
    key = hashlib.md5(
        f"{mesh_path_p.name}|method=v2_analytic|e={extent}|n={N}|s={mesh_scale}".encode()
    ).hexdigest()[:12]
    return mesh_path_p.parent / ".sdf_cache" / f"sdf_v2_e{extent}_n{N}_s{mesh_scale}_{key}.pt"


def _bake_object_sdf_grid(mesh_path: str, mesh_scale: float, extent: float, N: int, device: str = "cpu") -> torch.Tensor:
    """Compute or load cached (4, N, N, N) signed distance + gradient grid over [-extent, extent]^3."""
    cache_file = _sdf_cache_path(mesh_path, extent, N, mesh_scale)
    if cache_file.exists():
        return torch.load(cache_file, map_location=device, weights_only=True).to(device=device, dtype=torch.float32)

    import trimesh
    import warp as wp

    @wp.kernel
    def _closest_point(
        mesh: wp.uint64,
        pts: wp.array(dtype=wp.vec3),
        max_dist: float,
        closest: wp.array(dtype=wp.vec3),
        sign: wp.array(dtype=float),
    ):
        i = wp.tid()
        q = wp.mesh_query_point_sign_winding_number(mesh, pts[i], max_dist)
        closest[i] = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        sign[i] = q.sign

    mesh = trimesh.load(Path(mesh_path), process=False, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"SDF bake expected a single trimesh.Trimesh, got {type(mesh)} from {mesh_path!r}")
    if mesh_scale != 1.0:
        mesh.apply_scale(mesh_scale)
    if len(mesh.faces) > 16000:
        decim = mesh.simplify_quadric_decimation(face_count=16000)
        if isinstance(decim, trimesh.Trimesh) and len(decim.faces) > 0:
            mesh = decim

    xs = np.linspace(-extent, extent, N, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float32)

    wp.init()
    wmesh = wp.Mesh(
        points=wp.array(mesh.vertices.astype(np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(mesh.faces.astype(np.int32).reshape(-1), dtype=wp.int32, device=device),
        support_winding_number=True,
    )
    closest_wp = wp.empty(len(pts), dtype=wp.vec3, device=device)
    sign_wp = wp.empty(len(pts), dtype=float, device=device)
    wp.launch(
        _closest_point,
        dim=len(pts),
        device=device,
        inputs=[wmesh.id, wp.array(pts, dtype=wp.vec3, device=device), 1.0e6, closest_wp, sign_wp],
    )
    closest, sign = closest_wp.numpy(), sign_wp.numpy().astype(np.float32)
    disp = (pts - closest).astype(np.float32)
    dist = np.linalg.norm(disp, axis=-1)
    sdf = (sign * dist).astype(np.float32).reshape(N, N, N)
    unit = disp / np.maximum(dist[:, None], 1e-8)
    grad = (sign[:, None] * unit).astype(np.float32).reshape(N, N, N, 3).transpose(3, 0, 1, 2)
    grid = torch.from_numpy(np.concatenate([sdf[None], grad], axis=0))
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(grid, cache_file)
    return grid.to(device=device, dtype=torch.float32)


def object_sdf(obj_dir: str) -> torch.Tensor:
    """Load or bake (4, SDF_N, SDF_N, SDF_N) SDF + gradient grid for an object mesh."""
    return _bake_object_sdf_grid(os.path.join(obj_dir, "visual.obj"), 1.0, SDF_EXTENT, SDF_N, device="cpu")


def _interp_axis(g: torch.Tensor, dim: int, n_out: int) -> torch.Tensor:
    n = g.shape[dim]
    pos = torch.arange(n_out, dtype=torch.float64) * ((n - 1) / (n_out - 1))
    i0 = pos.floor().clamp(0, n - 2).long()
    t = (pos - i0).float()
    shape = [1] * g.dim()
    shape[dim] = n_out
    t = t.view(shape)
    return g.index_select(dim, i0) * (1 - t) + g.index_select(dim, i0 + 1) * t


def _object_sdf_block(d: str, margin: float | None):
    n = SDF_N
    g = object_sdf(d).half().float()
    if margin is None:
        a = torch.zeros(3, dtype=torch.long)
        b = torch.full((3,), n - 1, dtype=torch.long)
    else:
        near = (g[0] <= margin).nonzero()
        if len(near) == 0:
            raise RuntimeError(f"{d}: no SDF voxel within {margin} m")
        a = (near.amin(0) - 1).clamp(min=0)
        b = (near.amax(0) + 1).clamp(max=n - 1)
        b = torch.maximum(b, a + 1)
    blk = g[:, a[0] : b[0] + 1, a[1] : b[1] + 1, a[2] : b[2] + 1]
    c = None
    if margin is not None:
        c = g
        for ax in (1, 2, 3):
            c = _interp_axis(c, ax, SDF_NC)
        c = c.reshape(4, -1)
    return blk.reshape(4, -1), c, a, b - a + 1


def sdf_chunk_path(d: str, margin: float | None) -> str:
    return os.path.join(d, SDF_CHUNK, f"m{margin}_n{SDF_N}_nc{SDF_NC}.pt")


def _object_sdf_block_cached(d: str, margin: float | None):
    c_p = sdf_chunk_path(d, margin)
    if os.path.exists(c_p):
        z = torch.load(c_p, map_location="cpu", weights_only=False)
        return z["blk"].float(), None if z["c"] is None else z["c"].float(), z["lo"], z["dim"]
    return _object_sdf_block(d, margin)


def pack_object_sdfs(obj_dirs: list[str], margin: float | None = None) -> dict:
    fine, coarse, lo, dim, off = [], [], [], [], []
    o = 0
    for d in obj_dirs:
        blk, c, a, dm = _object_sdf_block_cached(d, margin)
        fine.append(blk)
        lo.append(a)
        dim.append(dm)
        off.append(o)
        o += blk.shape[1]
        if c is not None:
            coarse.append(c)
    S = len(obj_dirs)
    coff = (o + torch.arange(S, dtype=torch.long) * SDF_NC**3) if margin is not None else torch.zeros(S, dtype=torch.long)
    flat = torch.cat(fine + coarse, 1).half().contiguous()
    return {
        "flat": flat,
        "lo": torch.stack(lo),
        "dim": torch.stack(dim),
        "off": torch.tensor(off, dtype=torch.long),
        "coff": coff,
    }


def sdf_pack_key(obj_dirs: list[str], margin: float | None) -> tuple[str, str]:
    stamp = json.dumps(
        {
            "v": 3,
            "ids": [os.path.basename(os.path.normpath(d)) for d in obj_dirs],
            "mesh_bytes": [os.path.getsize(os.path.join(d, "visual.obj")) for d in obj_dirs],
            "margin": margin,
            "nc": SDF_NC,
        }
    )
    return hashlib.sha1(stamp.encode()).hexdigest()[:16], stamp


def sdf_pack_find(obj_dirs: list[str], margin: float | None, out_dir: str) -> dict | None:
    key, _ = sdf_pack_key(obj_dirs, margin)
    bin_p = os.path.join(out_dir, f"sdf_{key}.bin")
    idx_p = os.path.join(out_dir, f"sdf_{key}.pt")
    if not (os.path.exists(bin_p) and os.path.exists(idx_p)):
        return None
    idx = torch.load(idx_p, map_location="cpu", weights_only=False)
    idx["flat"] = np.memmap(bin_p, dtype=np.float16, mode="r")
    return idx


def sdf_pack_from_pool(obj_dirs: list[str], margin: float | None, pool_dirs: list[str]) -> dict | None:
    _, stamp = sdf_pack_key(obj_dirs, margin)
    want = json.loads(stamp)
    for pd in pool_dirs:
        for idx_p in sorted(glob.glob(os.path.join(pd, "sdf_*.pt"))):
            idx = torch.load(idx_p, map_location="cpu", weights_only=False)
            st = json.loads(idx["stamp"])
            if (st.get("v"), st.get("margin"), st.get("nc")) != (want["v"], want["margin"], want["nc"]):
                continue
            row = {i: k for k, i in enumerate(st["ids"])}
            if not all(i in row and st["mesh_bytes"][row[i]] == mb for i, mb in zip(want["ids"], want["mesh_bytes"])):
                continue
            r = torch.tensor([row[i] for i in want["ids"]], dtype=torch.long)
            sub = {k: idx[k][r] for k in ("lo", "dim", "pos", "nf", "nc")}
            sub["stamp"] = stamp
            sub["flat"] = np.memmap(idx_p[:-3] + ".bin", dtype=np.float16, mode="r")
            return sub
    return None


def sdf_pack_file(obj_dirs: list[str], margin: float | None, out_dir: str, workers: int = 16) -> dict:
    key, stamp = sdf_pack_key(obj_dirs, margin)
    os.makedirs(out_dir, exist_ok=True)
    bin_p = os.path.join(out_dir, f"sdf_{key}.bin")
    idx_p = os.path.join(out_dir, f"sdf_{key}.pt")
    with open(os.path.join(out_dir, ".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not (os.path.exists(bin_p) and os.path.exists(idx_p)):
            S = len(obj_dirs)
            lo = torch.zeros(S, 3, dtype=torch.long)
            dim = torch.zeros(S, 3, dtype=torch.long)
            pos = torch.zeros(S, dtype=torch.long)
            nf = torch.zeros(S, dtype=torch.long)
            nc = torch.zeros(S, dtype=torch.long)
            o = 0
            with open(bin_p + ".tmp", "wb") as fh, ThreadPoolExecutor(workers) as ex:
                for s, (blk, c, a, dm) in enumerate(ex.map(lambda d: _object_sdf_block_cached(d, margin), obj_dirs)):
                    chunk = blk if c is None else torch.cat((blk, c), 1)
                    fh.write(chunk.half().contiguous().numpy().tobytes())
                    lo[s], dim[s], pos[s], nf[s], nc[s] = a, dm, o, blk.shape[1], 0 if c is None else c.shape[1]
                    o += 4 * chunk.shape[1]
            torch.save({"lo": lo, "dim": dim, "pos": pos, "nf": nf, "nc": nc, "stamp": stamp}, idx_p + ".tmp")
            os.replace(bin_p + ".tmp", bin_p)
            os.replace(idx_p + ".tmp", idx_p)
    out = sdf_pack_find(obj_dirs, margin, out_dir)
    assert out is not None
    return out


def pack_from_sdf_pack(idx: dict, margin: float | None) -> dict:
    mm = idx["flat"]
    pos, nf, nc = idx["pos"].tolist(), idx["nf"].tolist(), idx["nc"].tolist()
    S = len(pos)
    fine = [np.asarray(mm[p : p + 4 * (f + c)]).reshape(4, f + c)[:, :f] for p, f, c in zip(pos, nf, nc)]
    coarse = (
        [np.asarray(mm[p : p + 4 * (f + c)]).reshape(4, f + c)[:, f:] for p, f, c in zip(pos, nf, nc)]
        if margin is not None
        else []
    )
    flat = torch.from_numpy(np.concatenate(fine + coarse, axis=1))
    off = torch.tensor([0] + nf[:-1], dtype=torch.long).cumsum(0)
    o = int(sum(nf))
    coff = (o + torch.arange(S, dtype=torch.long) * SDF_NC**3) if margin is not None else torch.zeros(S, dtype=torch.long)
    return {"flat": flat, "lo": idx["lo"].clone(), "dim": idx["dim"].clone(), "off": off, "coff": coff}


def query_object_sdf(
    pts: torch.Tensor,
    obj_p: torch.Tensor,
    obj_R: torch.Tensor,
    slot: torch.Tensor,
    sdf_flat: torch.Tensor,
    sdf_lo: torch.Tensor,
    sdf_dim: torch.Tensor,
    sdf_off: torch.Tensor,
    sdf_coff: torch.Tensor,
    channels: int = 1,
    mirror_obj: bool = False,
) -> torch.Tensor:
    """Differentiable batched trilinear SDF lookup with border-clamped grid sampling."""
    local = mv3(obj_R.transpose(-1, -2).unsqueeze(-3), pts - obj_p.unsqueeze(-2))
    if mirror_obj:
        local = local * const((1.0, -1.0, 1.0), local)
    u = (local / SDF_EXTENT).clamp(-1.0, 1.0) + 1.0
    idx = u * (0.5 * (SDF_N - 1))

    s = slot.unsqueeze(-1)
    lo, dim = sdf_lo[s], sdf_dim[s]
    lo_f, hi_f = lo.float(), (lo + dim - 1).float()
    inside = ((idx >= lo_f) & (idx <= hi_f)).all(-1)

    i0f = torch.minimum(torch.maximum(idx.detach().floor(), lo_f), hi_f - 1)
    tf = idx - i0f
    rf = i0f.long() - lo
    base_f = sdf_off[s] + (rf[..., 0] * dim[..., 1] + rf[..., 1]) * dim[..., 2] + rf[..., 2]

    ic = u * (0.5 * (SDF_NC - 1))
    i0c = ic.detach().floor().clamp(0, SDF_NC - 2)
    tc = ic - i0c
    rc = i0c.long()
    base_c = sdf_coff[s] + (rc[..., 0] * SDF_NC + rc[..., 1]) * SDF_NC + rc[..., 2]

    t = torch.where(inside.unsqueeze(-1), tf, tc)
    base = torch.where(inside, base_f, base_c)
    sy = torch.where(inside, dim[..., 2], SDF_NC)
    sx = torch.where(inside, dim[..., 1] * dim[..., 2], SDF_NC * SDF_NC)

    flat = sdf_flat[:channels]
    out: torch.Tensor | float = 0.0
    for dx in (0, 1):
        wx = t[..., 0] if dx else 1.0 - t[..., 0]
        for dy in (0, 1):
            wy = t[..., 1] if dy else 1.0 - t[..., 1]
            for dz in (0, 1):
                wz = t[..., 2] if dz else 1.0 - t[..., 2]
                v = flat[:, (base + dx * sx + dy * sy + dz).reshape(-1)].view(channels, *base.shape).float()
                out = out + v * (wx * wy * wz)
    assert torch.is_tensor(out)
    if mirror_obj and channels > 1:
        sign_v = const((1.0, -1.0, 1.0), out).view(3, *[1] * (out.dim() - 1))
        out = torch.cat((out[:1], out[1:4] * sign_v, out[4:]), 0)
    return out[0] if channels == 1 else out.movedim(0, -1)

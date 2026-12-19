"""Multi-Scale Eq.(6)-(14) Local Bridging + Step-150 Margin-Calibrated Selective Recovery.

Zero hardcoded similarity/normal/margin thresholds:
- Multi-scale superpoint representation: fine superpoints + 0.5 * medium-scale region average (0% hard-merge bleed).
- Within-class covariance whitening and 3D physical adjacency probability P(same | sim, ncos) calibrated strictly on legal 40% D_base.
- Hop 1: Eq.(6)-(14) over cross-scene Mutual k-NN (k=10) U same-scene D_base-calibrated 3D edges (P_edge >= 0.50).
- Step-150 Selective Recovery: competing-class log-odds margin penalty eta_c(B) = [max_{k!=c} log P_150(k|B) - log P_150(c|B)]_+.
- Hop 2: Eq.(6)-(14) from SR-cleaned Hop-1 bridges over cross-scene Mutual k-NN only (preventing 3D boundary overflow).
- Per-class 95th-percentile weight normalization + parameter-free inverse-sqrt class volume damping.
"""

import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.paths import setup_sys_path
setup_sys_path()
from pointcept.datasets.transform import GridSample, CenterShift, NormalizeColor
from ws_ss_fs3d.core.ptv3_extractor import build_ptv3_model
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels
from ws_ss_fs3d.engine.models import FullBackbonePTv3
from ws_ss_fs3d.data.datasets import load_raw_scene, load_adapt_scene
from ws_ss_fs3d.methods.prototypes import project_voxels, pool_superpoints_eq1
from ws_ss_fs3d.methods.bridging import compute_dbase_within_metric, _fit_anchored_bn_discriminator


def _merge_med_regions(zs_np: np.ndarray, es: np.ndarray, ed: np.ndarray, enc: np.ndarray, target_ratio: float = 0.30) -> np.ndarray:
    """Computes medium-scale region average features without hard-merging fine superpoint boundaries."""
    nsp = zs_np.shape[0]
    if nsp <= 1 or es.size == 0:
        return zs_np.copy()
    target = max(1, int(nsp * target_ratio))
    valid_e = enc > 0.0
    if not valid_e.any():
        return zs_np.copy()
    ei = np.nonzero(valid_e)[0]
    sim = (zs_np[es[ei]] * zs_np[ed[ei]]).sum(axis=1)
    score = sim + 0.5 * enc[ei]
    ord_e = ei[np.argsort(-score)]
    parent = np.arange(nsp, dtype=np.int32)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    n_cur = nsp
    for idx in ord_e:
        if n_cur <= target:
            break
        a, b = _find(int(es[idx])), _find(int(ed[idx]))
        if a != b:
            parent[b] = a
            n_cur -= 1

    roots = np.array([_find(i) for i in range(nsp)], dtype=np.int32)
    _, inv = np.unique(roots, return_inverse=True)
    n_reg = int(inv.max()) + 1
    reg_sum = np.zeros((n_reg, zs_np.shape[1]), dtype=np.float32)
    np.add.at(reg_sum, inv, zs_np)
    reg_n = np.linalg.norm(reg_sum, axis=1, keepdims=True).clip(min=1e-6)
    return (reg_sum / reg_n)[inv]


def _load_edges(edge_dir: str, sc: str, nsp: int):
    ep = os.path.join(edge_dir, f"{sc}.npz") if edge_dir else ""
    if not ep or not os.path.isfile(ep):
        return np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)
    ed = np.load(ep)
    es = ed["edge_src"].astype(np.int32)
    edt = ed["edge_dst"].astype(np.int32)
    enc = ed["edge_normal_cos"].astype(np.float32)
    m = (es >= 0) & (es < nsp) & (edt >= 0) & (edt < nsp) & (es != edt)
    return es[m], edt[m], enc[m]


def _sp_majority_base(sp_ids: np.ndarray, lbl_b: np.ndarray, nsp: int) -> np.ndarray:
    out = np.full(nsp, -1, dtype=np.int16)
    valid = (sp_ids >= 0) & (sp_ids < nsp)
    sp_v = sp_ids[valid]
    lb_v = lbl_b[valid]
    lb_s = np.where((lb_v >= 0) & (lb_v < 10), lb_v, 10).astype(np.int32)
    keys = sp_v.astype(np.int64) * 11 + lb_s
    uk, uc = np.unique(keys, return_counts=True)
    usp = (uk // 11).astype(np.int32)
    ulb = (uk % 11).astype(np.int16)
    best_cnt = np.zeros(nsp, dtype=np.int64)
    for s, l, c in zip(usp, ulb, uc):
        if c > best_cnt[s]:
            best_cnt[s] = c
            out[s] = -1 if l == 10 else l
    return out


def _fuse_ms(zf: torch.Tensor, zm: torch.Tensor, gamma: float = 0.5) -> torch.Tensor:
    return F.normalize(
        torch.cat([F.normalize(zf.float(), dim=-1), gamma * F.normalize(zm.float(), dim=-1)], dim=-1),
        dim=-1,
    )


@torch.no_grad()
def _extract_scene_sp(model: FullBackbonePTv3, sc: str, full_sp_dir: str, tfms: tuple, device: torch.device, n_sp_hint: int = None):
    cs1, gs, cs2, nc = tfms
    coord, color, normal, raw_seg, raw_inst = load_raw_scene("train", sc)
    d = nc(cs2(gs(cs1(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy())))))
    inv = d["inverse"].astype(np.int32)
    fidx = np.zeros(d["coord"].shape[0], dtype=np.int32)
    fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
    feat = np.concatenate([d["color"], d["normal"]], axis=1).astype(np.float32)
    inp = dict(
        coord=torch.from_numpy(d["coord"].astype(np.float32)).to(device),
        grid_coord=torch.from_numpy(d["grid_coord"].astype(np.int32)).to(device),
        feat=torch.from_numpy(feat).to(device),
        offset=torch.tensor([d["coord"].shape[0]], dtype=torch.long, device=device),
    )
    h_v = F.normalize(model.extract_feat(inp).float(), dim=-1)
    sp_full = np.load(os.path.join(full_sp_dir, "train", f"{sc}.npz"))["sp_ids"].astype(np.int32)
    n_sp = max(n_sp_hint or 0, int(sp_full.max()) + 1)
    v_sp = sp_full[fidx]
    h_sp, vok, _ = pool_superpoints_eq1(h_v, torch.from_numpy(v_sp).long().to(device), n_sp)
    lg_sp = model.head(h_sp) if hasattr(model, "head") and model.head is not None else None
    if n_sp_hint is not None:
        h_sp, vok = h_sp[:n_sp_hint], vok[:n_sp_hint]
        if lg_sp is not None:
            lg_sp = lg_sp[:n_sp_hint]
    return h_v, h_sp, vok, lg_sp, sp_full, v_sp, raw_seg, raw_inst, fidx


@torch.no_grad()
def _build_mutual_knn_cross_scene(zu: torch.Tensor, sc_id: torch.Tensor, k: int = 10, chunk: int = 2048):
    N = zu.shape[0]
    dev = zu.device
    zf16 = zu.half()
    tk_idx = torch.empty((N, k), dtype=torch.int32, device=dev)
    tk_sim = torch.empty((N, k), dtype=torch.float16, device=dev)
    for st in range(0, N, chunk):
        ed = min(st + chunk, N)
        sim = zf16[st:ed] @ zf16.T
        sim.masked_fill_(sc_id[st:ed].unsqueeze(1) == sc_id.unsqueeze(0), -1e4)
        vs, ix = torch.topk(sim, k=k, dim=1)
        tk_idx[st:ed] = ix.int()
        tk_sim[st:ed] = vs
        del sim
    src = torch.arange(N, device=dev, dtype=torch.int32).unsqueeze(1).expand(N, k).reshape(-1)
    dst = tk_idx.reshape(-1)
    w = tk_sim.reshape(-1).float()
    mut = torch.empty(src.shape[0], dtype=torch.bool, device=dev)
    for st in range(0, src.shape[0], 500000):
        ed = min(st + 500000, src.shape[0])
        mut[st:ed] = (tk_idx[dst[st:ed].long()] == src[st:ed].unsqueeze(1)).any(dim=1)
    out = (src[mut].long().cpu(), dst[mut].long().cpu(), w[mut].half().cpu())
    del zf16, tk_idx, tk_sim, src, dst, w, mut
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def _eq614_step(
    s0: torch.Tensor,
    q_br: torch.Tensor,
    c_br: torch.Tensor,
    src_all: torch.Tensor,
    dst_all: torch.Tensor,
    k_all: torch.Tensor,
    eta_mat: torch.Tensor = None,
    kappa: float = 1.0,
    tau_inv: float = 12.0,
    topk_agg: int = 3,
):
    """Exact Eq.(6)-(14) sparse-graph operator."""
    N, C1 = s0.shape
    dev = s0.device
    is_br = (c_br > 0) & (q_br > 1e-6)
    e_ok = is_br[src_all]
    es = src_all[e_ok]
    ed = dst_all[e_ok]
    ek = k_all[e_ok].float()
    ec = c_br[es]
    eq = q_br[es].clamp_min(1e-6)
    s0_dst = s0[ed, ec]
    sB = torch.logaddexp(s0_dst, torch.log(eq) + tau_inv * ek) - torch.log1p(eq)
    delta = F.relu(sB - s0_dst)
    if eta_mat is not None:
        V = F.relu(delta - eta_mat[es, ec - 1])
    else:
        V = delta

    pos = V > 0
    ed, ec, delta, V = ed[pos], ec[pos], delta[pos], V[pos]

    s_bar = s0.clone()
    sumV = torch.zeros((N, C1), device=dev)
    sumVD = torch.zeros((N, C1), device=dev)
    if ed.numel() > 0:
        key = ed * C1 + ec
        ord_v = torch.argsort(V, descending=True)
        key, ed, ec, delta, V = key[ord_v], ed[ord_v], ec[ord_v], delta[ord_v], V[ord_v]
        ord_k = torch.argsort(key, stable=True)
        key, ed, ec, delta, V = key[ord_k], ed[ord_k], ec[ord_k], delta[ord_k], V[ord_k]
        is_new = torch.ones_like(key, dtype=torch.bool)
        is_new[1:] = key[1:] != key[:-1]
        grp_starts = torch.nonzero(is_new, as_tuple=False).squeeze(-1)
        grp_id = torch.cumsum(is_new.long(), dim=0) - 1
        pos_in_grp = torch.arange(key.numel(), device=dev) - grp_starts[grp_id]
        keep_tk = pos_in_grp < topk_agg
        ed, ec, delta, V = ed[keep_tk], ec[keep_tk], delta[keep_tk], V[keep_tk]

        flat_idx = ed * C1 + ec
        sumV.view(-1).index_add_(0, flat_idx, V)
        sumVD.view(-1).index_add_(0, flat_idx, V * delta)
        s_bar = s0 + sumVD / (kappa + sumV)

    q_bar = F.softmax(s_bar, dim=1)
    pred = s_bar.argmax(dim=1)

    w_mem = torch.zeros(N, device=dev)
    if is_br.any():
        b_idx = torch.nonzero(is_br, as_tuple=False).squeeze(-1)
        bc = c_br[b_idx]
        pen = torch.exp(-eta_mat[b_idx, bc - 1]) if eta_mat is not None else torch.ones(b_idx.numel(), device=dev)
        w_mem[b_idx] = q_br[b_idx] * pen

    is_rec = (~is_br) & (pred > 0)
    if is_rec.any():
        r_idx = torch.nonzero(is_rec, as_tuple=False).squeeze(-1)
        rc = pred[r_idx]
        sv = sumV[r_idx, rc]
        w_r = q_bar[r_idx, rc] * (sv / (kappa + sv))
        if eta_mat is not None:
            w_r = w_r * torch.exp(-eta_mat[r_idx, rc - 1])
        w_mem[r_idx] = w_r

    final_p = torch.where(is_br, c_br, pred)
    final_p = torch.where(w_mem > 1e-6, final_p, torch.zeros_like(final_p))
    return final_p, w_mem, s_bar, q_bar


def build_ms_eq614_bank(
    sp_obj: dict,
    base_ids: list,
    novel_ids: list,
    layer: str,
    ckpt: str,
    prep_cache: str,
    full_sp_dir: str,
    cache_dir: str,
    edge_dir: str,
    all_base_scans: list,
    device: torch.device,
    n_db_cal: int = 60,
    seed: int = 42,
) -> dict:
    """Precomputes Step-0 frozen multi-scale features, W0 scores, and zero-threshold sparse graph (stored on CPU)."""
    t0 = time.time()
    num_base, num_novel = len(base_ids), len(novel_ids)
    u_scenes = sp_obj["unlabeled_all_scans"]
    sup_set = set(it["scene_id"] for it in sp_obj["support"])
    assert len(set(all_base_scans) & (set(u_scenes) | sup_set)) == 0, "PROTOCOL VIOLATION: D_base overlaps S or U!"

    ck = torch.load(prep_cache, map_location="cpu", weights_only=False)
    u_map, sp_cache = ck["u_light_map"], ck["sp_cache"]
    tfms = (
        CenterShift(apply_z=True),
        GridSample(grid_size=0.02, hash_type="fnv", mode="train", keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True),
        CenterShift(apply_z=False),
        NormalizeColor(),
    )

    seg_frz = build_ptv3_model(ckpt, num_classes=num_base, device=device)
    frz = FullBackbonePTv3(seg_frz.backbone, num_novel, layer=layer, num_base=num_base).to(device).eval()

    # 1. Legal 40% D_base multi-scale features & zero-threshold 3D physical adjacency logistic model
    base_id_lut = {int(b): i for i, b in enumerate(base_ids)}
    db_idx = np.linspace(0, len(all_base_scans) - 1, min(n_db_cal, len(all_base_scans))).astype(int)
    db_cal_scans = [all_base_scans[i] for i in db_idx]

    z_db_f_l, z_db_m_l, y_db_l = [], [], []
    e_sim_l, e_nc_l, e_same_l = [], [], []
    for sc in db_cal_scans:
        _, h_sp, vok, _, sp_full, _, raw_seg, _, _ = _extract_scene_sp(frz, sc, full_sp_dir, tfms, device)
        nsp = h_sp.shape[0]
        zs_np = F.normalize(h_sp.cpu().float(), dim=-1).numpy()
        es, edt, enc = _load_edges(edge_dir, sc, nsp)
        zm_np = _merge_med_regions(zs_np, es, edt, enc, target_ratio=0.30)

        lbl_b = np.full(raw_seg.shape[0], -1, dtype=np.int16)
        for oid, bi in base_id_lut.items():
            lbl_b[raw_seg == oid] = bi
        sp_yb = _sp_majority_base(sp_full, lbl_b, nsp)
        vok_np = vok.cpu().numpy().astype(bool)
        keep = vok_np & (sp_yb >= 0)
        if keep.any():
            z_db_f_l.append(torch.from_numpy(zs_np[keep]))
            z_db_m_l.append(torch.from_numpy(zm_np[keep]))
            y_db_l.append(torch.from_numpy(sp_yb[keep]).long())
        if es.size > 0:
            me = vok_np[es] & vok_np[edt] & (sp_yb[es] >= 0) & (sp_yb[edt] >= 0)
            if me.any():
                es_m, ed_m, enc_m = es[me], edt[me], enc[me]
                z_ms = np.concatenate([zs_np, 0.5 * zm_np], axis=1)
                z_ms = z_ms / np.linalg.norm(z_ms, axis=1, keepdims=True).clip(min=1e-6)
                e_sim_l.append((z_ms[es_m] * z_ms[ed_m]).sum(axis=1))
                e_nc_l.append(enc_m)
                e_same_l.append((sp_yb[es_m] == sp_yb[ed_m]).astype(np.float32))

    X_e = torch.tensor(np.stack([np.concatenate(e_sim_l), np.concatenate(e_nc_l)], axis=1), dtype=torch.float32, device=device)
    Y_e = torch.tensor(np.concatenate(e_same_l), dtype=torch.float32, device=device)
    pos_w = (Y_e == 0).float().sum() / (Y_e == 1).float().sum().clamp_min(1.0)
    w_lr = torch.zeros(2, device=device, requires_grad=True)
    b_lr = torch.zeros(1, device=device, requires_grad=True)
    opt_lr = torch.optim.LBFGS([w_lr, b_lr], lr=0.5, max_iter=50)

    def _closure():
        opt_lr.zero_grad()
        loss = F.binary_cross_entropy_with_logits(X_e @ w_lr + b_lr, Y_e, pos_weight=pos_w)
        loss.backward()
        return loss

    opt_lr.step(_closure)
    with torch.no_grad():
        pred_e = (X_e @ w_lr + b_lr) >= 0
        bal_acc = 0.5 * (pred_e[Y_e == 1].float().mean().item() + (~pred_e[Y_e == 0]).float().mean().item())
    w_s, w_n, b_e = float(w_lr[0].item()), float(w_lr[1].item()), float(b_lr[0].item())

    # 2. Support S multi-scale features
    by_sc = {}
    for it in sp_obj["support"]:
        by_sc.setdefault(it["scene_id"], []).append(it)
    sfg_f, sfg_m, sfg_y = [], [], []
    for sc in sorted(by_sc.keys()):
        hv, h_sp, _, _, _, v_sp, raw_seg, raw_inst, fidx = _extract_scene_sp(frz, sc, full_sp_dir, tfms, device)
        nsp = h_sp.shape[0]
        zs_np = F.normalize(h_sp.cpu().float(), dim=-1).numpy()
        es, edt, enc = _load_edges(edge_dir, sc, nsp)
        zm_np = _merge_med_regions(zs_np, es, edt, enc, target_ratio=0.30)
        vr, vi = raw_seg[fidx], raw_inst[fidx]
        hv_np = hv.cpu().numpy()
        for sit in by_sc[sc]:
            cid, iid, nix = sit["orig_class_id"], sit["instance_id"], sit["novel_idx"]
            m = ((vr == cid) & (vi == iid)) if iid >= 0 else (vr == cid)
            if m.any():
                im = np.nonzero(m)[0]
                si = im[np.linspace(0, im.size - 1, min(512, im.size)).astype(int)]
                sfg_f.append(torch.from_numpy(hv_np[si]))
                sfg_m.append(torch.from_numpy(zm_np[v_sp[si]]))
                sfg_y.append(torch.full((si.size,), nix, dtype=torch.long))

    # 3. Unlabeled U multi-scale features & calibrated 3D edges
    z_u_f_l, z_u_m_l, val_u_l, u_l, offs = [], [], [], [], [0]
    e3_src_l, e3_dst_l, e3_p_l = [], [], []
    for sc in u_scenes:
        if sc in sp_cache and sc in u_map:
            zs_t, vs_t = sp_cache[sc]
            zs_np = F.normalize(zs_t.float(), dim=-1).numpy()
            vs_np = vs_t.numpy().astype(bool)
            it = u_map[sc]
            n_sp = int(it["n_sp"])
            v_sp_save, v_gt_save = it["v_sp"], it["v_gt"]
        else:
            _, h_sp, vok, _, sp_full, v_sp, raw_seg, _, fidx = _extract_scene_sp(frz, sc, full_sp_dir, tfms, device)
            zs_np = F.normalize(h_sp.cpu().float(), dim=-1).numpy()
            vs_np = vok.cpu().numpy().astype(bool)
            n_sp = zs_np.shape[0]
            full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
            inv_c_path = os.path.join(cache_dir, "train", f"{sc}.npz")
            if os.path.isfile(inv_c_path):
                inv_c = np.load(inv_c_path)["inverse_idx"]
                n_vc = int(inv_c.max()) + 1
                v_sp_save = np.zeros(n_vc, dtype=np.int32); v_sp_save[inv_c] = sp_full
                v_gt_save = np.zeros(n_vc, dtype=np.int16); v_gt_save[inv_c] = full_gt
            else:
                v_sp_save, v_gt_save = v_sp, full_gt[fidx].astype(np.int16)

        st = offs[-1]
        es, edt, enc = _load_edges(edge_dir, sc, n_sp)
        zm_np = _merge_med_regions(zs_np, es, edt, enc, target_ratio=0.30)
        z_u_f_l.append(torch.from_numpy(zs_np).half())
        z_u_m_l.append(torch.from_numpy(zm_np).half())
        val_u_l.append(torch.from_numpy(vs_np))
        u_l.append(dict(n_sp=n_sp, v_sp=v_sp_save, v_gt=v_gt_save))
        if es.size > 0:
            z_ms = np.concatenate([zs_np, 0.5 * zm_np], axis=1)
            z_ms = z_ms / np.linalg.norm(z_ms, axis=1, keepdims=True).clip(min=1e-6)
            sim_e = (z_ms[es] * z_ms[edt]).sum(axis=1)
            p_e = 1.0 / (1.0 + np.exp(-(w_s * sim_e + w_n * enc + b_e)))
            me = p_e >= 0.50
            if me.any():
                # Undirected symmetric edges
                u0, v0, p0 = st + es[me], st + edt[me], p_e[me].astype(np.float16)
                e3_src_l.append(np.concatenate([u0, v0]))
                e3_dst_l.append(np.concatenate([v0, u0]))
                e3_p_l.append(np.concatenate([p0, p0]))
        offs.append(st + n_sp)

    del frz, seg_frz
    torch.cuda.empty_cache()

    sp_vox = np.concatenate([np.bincount(it["v_sp"], minlength=int(it["n_sp"])) for it in u_l], axis=0)

    # 4. Whiten on D_base, fit W0, compute s0/q0/c0 and Mutual k-NN graph
    zdb_in = _fuse_ms(torch.cat(z_db_f_l, 0), torch.cat(z_db_m_l, 0), 0.5).to(device)
    zsfg_in = _fuse_ms(torch.cat(sfg_f, 0), torch.cat(sfg_m, 0), 0.5).to(device)
    y_db = torch.cat(y_db_l, 0).long().to(device)
    y_sfg = torch.cat(sfg_y, 0).long().to(device)

    A = compute_dbase_within_metric(zdb_in, y_db, num_base)
    zdb = F.normalize(zdb_in @ A, dim=-1)
    zsfg = F.normalize(zsfg_in @ A, dim=-1)
    base_pools = [zdb[y_db == b] for b in range(num_base)]
    sup_pools = [zsfg[y_sfg == c] for c in range(1, num_novel + 1)]
    torch.manual_seed(seed)
    W0, b0 = _fit_anchored_bn_discriminator(base_pools, sup_pools, None, None, num_base, num_novel, device, br_frac=0.0, steps=180)
    del zdb_in, zsfg_in, zdb, zsfg, y_db, y_sfg, base_pools, sup_pools

    zu_in = _fuse_ms(torch.cat(z_u_f_l, 0), torch.cat(z_u_m_l, 0), 0.5).to(device)
    zu = F.normalize(zu_in @ A, dim=-1)
    del zu_in, A, z_u_f_l, z_u_m_l

    with torch.no_grad():
        lg20_0 = 12.0 * (zu @ W0.T) + b0
        s0 = torch.cat([torch.logsumexp(lg20_0[:, :num_base], dim=1, keepdim=True), lg20_0[:, num_base:]], dim=1)
        q0 = F.softmax(s0, dim=1)
        c0 = q0.argmax(dim=1)
        q0_top = q0.gather(1, c0.unsqueeze(1)).squeeze(1)

    sc_id = torch.empty(zu.shape[0], dtype=torch.int32, device=device)
    for i in range(len(offs) - 1):
        sc_id[offs[i]:offs[i + 1]] = i
    m_src, m_dst, m_sim = _build_mutual_knn_cross_scene(zu, sc_id, k=10, chunk=2048)

    if e3_src_l:
        e_src = torch.from_numpy(np.concatenate(e3_src_l)).long()
        e_dst = torch.from_numpy(np.concatenate(e3_dst_l)).long()
        e_p = torch.from_numpy(np.concatenate(e3_p_l)).float()
        # Kernel = max(cos_sim, p_edge) computed in chunks on GPU
        e_k_l = []
        with torch.no_grad():
            for st_e in range(0, e_src.shape[0], 500000):
                ed_e = min(st_e + 500000, e_src.shape[0])
                cs = (zu[e_src[st_e:ed_e].to(device)] * zu[e_dst[st_e:ed_e].to(device)]).sum(dim=1).cpu()
                e_k_l.append(torch.maximum(cs, e_p[st_e:ed_e]).half())
        e_k = torch.cat(e_k_l, 0)
    else:
        e_src = torch.zeros(0, dtype=torch.long)
        e_dst = torch.zeros(0, dtype=torch.long)
        e_k = torch.zeros(0, dtype=torch.float16)

    s0_cpu, c0_cpu, q0_cpu = s0.cpu(), c0.cpu(), q0_top.cpu()
    del zu, sc_id, lg20_0, s0, q0, c0, q0_top, W0, b0
    torch.cuda.empty_cache()

    print(
        f"  [MS_EQ614_BANK] U={len(u_scenes)} scenes ({offs[-1]} sp) | D_base edge bal_acc={bal_acc:.3f} | "
        f"MutKNN={m_src.numel()} 3DEdge={e_src.numel()} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return dict(
        u_scenes=u_scenes, u_l=u_l, offs=offs, sp_vox=sp_vox,
        val_u=torch.cat(val_u_l, 0),
        s0=s0_cpu, c0=c0_cpu, q0_top=q0_cpu,
        m_src=m_src, m_dst=m_dst, m_sim=m_sim,
        e_src=e_src, e_dst=e_dst, e_k=e_k,
        full_sp_dir=full_sp_dir, num_base=num_base, num_novel=num_novel, tfms=tfms,
    )


@torch.no_grad()
def run_ms_eq614_refresh(
    model: FullBackbonePTv3,
    bank: dict,
    device: torch.device,
    use_sr: bool = True,
    fg_damp: bool = True,
    step_tag: int = 150,
) -> tuple:
    """Runs Hop1 (MutKNN + 3D) -> optional Step-150 Margin Penalty -> Hop2 (MutKNN only) -> P95Norm -> fg_damp."""
    t0 = time.time()
    was_train = model.training
    num_base, num_novel = bank["num_base"], bank["num_novel"]

    eta_mat = None
    t_inf = 0.0
    if use_sr:
        model.eval()
        p20_l = []
        for i, sc in enumerate(bank["u_scenes"]):
            n_s = int(bank["u_l"][i]["n_sp"])
            _, _, _, lg_sp, _, _, _, _, _ = _extract_scene_sp(model, sc, bank["full_sp_dir"], bank["tfms"], device, n_sp_hint=n_s)
            p20_l.append(F.softmax(lg_sp.float(), dim=1).cpu().half())
        t_inf = time.time() - t0
        p20 = torch.cat(p20_l, dim=0).float().to(device)
        p11 = torch.cat([p20[:, :num_base].sum(dim=1, keepdim=True), p20[:, num_base:]], dim=1).clamp_min(1e-7)
        logp11 = torch.log(p11)
        eta_mat = torch.zeros((p20.shape[0], num_novel), device=device)
        for c in range(1, num_novel + 1):
            mo = torch.ones(num_novel + 1, dtype=torch.bool, device=device)
            mo[c] = False
            eta_mat[:, c - 1] = F.relu(logp11[:, mo].max(dim=1).values - logp11[:, c])
        del p20_l, p20, p11, logp11

    s0 = bank["s0"].to(device)
    c0 = bank["c0"].to(device)
    q0_top = bank["q0_top"].to(device)
    m_src, m_dst, m_sim = bank["m_src"].to(device), bank["m_dst"].to(device), bank["m_sim"].to(device)
    e_src, e_dst, e_k = bank["e_src"].to(device), bank["e_dst"].to(device), bank["e_k"].to(device)
    g1_src = torch.cat([m_src, e_src])
    g1_dst = torch.cat([m_dst, e_dst])
    g1_k = torch.cat([m_sim, e_k])

    # Hop 1: Mutual k-NN + calibrated 3D edges
    p1, w1, _, _ = _eq614_step(s0, q0_top, c0, g1_src, g1_dst, g1_k, eta_mat=eta_mat)
    # Hop 2: Cross-scene Mutual k-NN only from Hop-1 bridges (SR-cleaned if use_sr)
    p2, w2, _, _ = _eq614_step(s0, w1, p1, m_src, m_dst, m_sim, eta_mat=eta_mat)

    # Zero-clipping per-class 95th-percentile weight normalization
    w_norm = w2.clone()
    for c in range(1, num_novel + 1):
        mc = (p2 == c) & (w2 > 1e-6)
        if mc.any():
            s_c = torch.quantile(w2[mc], 0.95).clamp_min(1e-6)
            w_norm[mc] = (w2[mc] / s_c).clamp_max(1.0)

    val_np = bank["val_u"].numpy().astype(bool)
    p_raw = p2.cpu().numpy()
    w_raw = w_norm.cpu().numpy().astype(np.float32)
    p_sp = np.where(val_np & (p_raw > 0) & (w_raw > 1e-6), p_raw, -1).astype(np.int8)
    w_sp = np.where(p_sp > 0, w_raw, 0.0).astype(np.float32)

    if fg_damp:
        sp_vox = bank["sp_vox"]
        cls_vols = [int(sp_vox[p_sp == c].sum()) for c in range(1, num_novel + 1)]
        pos_vols = [v for v in cls_vols if v > 0]
        med_v = float(np.median(pos_vols)) if pos_vols else 0.0
        if med_v > 0:
            for c, v in enumerate(cls_vols, start=1):
                if v > med_v:
                    w_sp[p_sp == c] *= float(np.sqrt(med_v / float(v)))

    tp = fp = gt_nv = 0
    wtp = wfp = 0.0
    act_c = set()
    pseudo_dict = {}
    for i, sc in enumerate(bank["u_scenes"]):
        st, ed = bank["offs"][i], bank["offs"][i + 1]
        it = bank["u_l"][i]
        vsp = it["v_sp"]
        vp = p_sp[st:ed][vsp]
        vw = w_sp[st:ed][vsp]
        vgt = it["v_gt"]
        kn = vgt >= 0
        gt_nv += int((vgt > 0).sum())
        m_tp = (vp > 0) & (vp == vgt)
        m_fp = (vp > 0) & kn & (vp != vgt)
        tp += int(m_tp.sum())
        fp += int(m_fp.sum())
        wtp += float(vw[m_tp].sum())
        wfp += float(vw[m_fp].sum())
        if (vp > 0).any():
            act_c.update(np.unique(vp[vp > 0]).tolist())
        pseudo_dict[f"{sc}__p"] = vp.astype(np.int8)
        pseudo_dict[f"{sc}__w"] = np.clip(vw, 0.0, 1.0).astype(np.float16)

    P = 100.0 * tp / max(tp + fp, 1)
    R = 100.0 * tp / max(gt_nv, 1)
    F1 = 2.0 * P * R / max(P + R, 1e-6)
    wP = 100.0 * wtp / max(wtp + wfp, 1e-6)
    mode_tag = "eq614_marg" if use_sr else "eq614_nosr"
    diag = dict(step=step_tag, mode=mode_tag, P=round(P, 2), R=round(R, 2), F1=round(F1, 2), wP=round(wP, 2), active_nv=len(act_c), sec=round(time.time() - t0, 1))
    print(
        f"  [MS_EQ614 step {step_tag}] mode={mode_tag} | P={P:.1f}% R={R:.1f}% F1={F1:.1f}% wP={wP:.1f}% active={len(act_c)}/{num_novel} (inf={t_inf:.1f}s tot={time.time()-t0:.1f}s)",
        flush=True,
    )

    del s0, c0, q0_top, m_src, m_dst, m_sim, e_src, e_dst, e_k, g1_src, g1_dst, g1_k, p1, w1, p2, w2, w_norm
    if eta_mat is not None:
        del eta_mat
    torch.cuda.empty_cache()
    if was_train:
        model.train()
    return pseudo_dict, diag

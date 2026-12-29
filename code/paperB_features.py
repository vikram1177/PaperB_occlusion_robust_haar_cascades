# Paper B - How Haar-like features behave under occlusion   (v3: adds PART 3, pool controls; v2 mask fix kept)
# (Inderjeet Singh Gill, Vikram Mutneja)
#
# Research question: which of the 63,960 Haar-like features (19x19 window) keep separating
# faces from non-faces when part of the face is covered, and why? Can a cascade whose feature
# pool holds only occlusion-robust features, trained on PURE faces only, tolerate occlusion?
#
# Data: the same cached images as Paper A (PaperA_ThreeClass_Cascades_PRL/04_Cache/pa_data.npz):
#   P  pure MIT-CBCL faces (2429), N non-faces (4547), O1 one occluded copy per face (training),
#   O9 nine occluded copies per face (testing), labels: file, source, type, level.
# Paper A describes the data in full; Paper B only summarises it and cites Paper A.
#
# PART 1 (PB_PART contains 1) - descriptive analysis of every feature, all data:
#   For feature j a decision stump is fitted on pure faces vs non-faces (balanced weights).
#   Measured per feature:
#     DR_pure, FPR, J_pure = DR_pure - FPR                (Youden index, pure faces)
#     DR_g, J_g = DR_g - FPR for every occlusion type/level g (same threshold, occluded faces)
#     retention_g = J_g / J_pure                           (share of separating power kept)
#     threshold window of each class = central 95% of its values (FFRBC / PhD-notes rule):
#       BW_pure = PosMax - PosMin, BW_occ, overlap ratio (intersection / union) of the windows,
#       share of non-faces inside each window, mean shift of occluded values in pure-std units
#     "good classifier" margin (PhD notes): 5th percentile of face scores minus 95th percentile
#       of non-face scores (face side = stump polarity), in pooled-std units; good if > 0
#     coverage_g = mean share of the feature rectangle hidden by the occluder in group g.
#       The occluder mask is estimated per image by a robust affine fit of the occluded copy to
#       its source face (pixels that do not follow the fit are counted as occluded).
#   Outputs (03_Results, prefix pb1_): feature table, summaries by type / size / region,
#   coverage-retention correlation, pixel heat maps (npz + png), mask sanity check.
#
# PART 2 (PB_PART contains 2) - robust-pool cascades, 5 random splits by source face
#   (identical split code and seeds to Paper A). All models are trained on PURE faces vs
#   non-faces with the same discrete AdaBoost + decision stumps + cascade rule as Paper A.
#   Only the pool of K candidate features differs (K = PB_K, default 2000 = Paper A KSEL):
#     Normal       : K lowest initial stump errors (pure vs non-face)  - Paper A baseline rule
#     Robust-mean  : K highest J on occluded TRAINING copies (O1, training sources only),
#                    stump threshold fitted on training pure faces vs training non-faces
#     Robust-worst : K highest worst-type J (minimum over occlusion types), same data
#     Random       : K random features (control)
#   Unseen-type check: for each occlusion type T the robust pool is ranked WITHOUT type T and
#   the model is tested on type T only (Robust-mean-unseen vs Normal on the same faces).
#   Outputs (prefix pb2_): per split, equal-FPR, by occlusion, unseen, paired tests, pools.
#
# Every number in the paper must come from these output files.
import os, time, json, numpy as np, pandas as pd
from scipy import stats
if not os.path.isdir('/content/drive/MyDrive'):
    try:
        from google.colab import drive
        drive.mount('/content/drive')
    except Exception:
        pass

# ---------------- Settings ----------------
ROOT  = os.environ.get('PB_ROOT', '/content/drive/MyDrive')
DATA  = os.environ.get('PB_DATA', os.path.join(ROOT, 'PaperA_ThreeClass_Cascades_PRL', '04_Cache', 'pa_data.npz'))
PROJ  = os.path.join(ROOT, 'PaperB_Haar_Occlusion_Robustness')
RES   = os.path.join(PROJ, '03_Results'); os.makedirs(RES, exist_ok=True)
PART  = os.environ.get('PB_PART', '12')
SEEDS = [int(s) for s in os.environ.get('PB_SEEDS', '1,2,3,4,5').split(',')]
ROUNDS = int(os.environ.get('PB_ROUNDS', 200))
STEP  = int(os.environ.get('PB_STEP', 1))          # 1 = all 63,960 features (use 1 for the paper)
K     = int(os.environ.get('PB_K', 2000))
CHUNK = int(os.environ.get('PB_CHUNK', 3000))
JMIN  = float(os.environ.get('PB_JMIN', 0.2))     # retention reported only where J_pure >= JMIN
STAGE_DR, STAGE_FPR = 0.995, 0.50
FPRS  = [0.01, 0.05, 0.10]
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.0f}s]', *a, flush=True)

# ---------------- 1. Data ----------------
z = np.load(DATA, allow_pickle=True)
P, N, O1, O9 = z['P'], z['N'], z['O1'], z['O9']; pfiles = list(z['pfiles'])
lab1 = pd.DataFrame(z['lab1'], columns=z['labcols']); lab9 = pd.DataFrame(z['lab9'], columns=z['labcols'])
for L in (lab1, lab9):
    L['level'] = L['level'].astype(float); L['type'] = L['type'].astype(str); L['source'] = L['source'].astype(str)
S = P.shape[1]
TYPES = sorted(lab9.type.unique()); GROUPS = sorted(set(zip(lab9.type, lab9.level)))
gname = lambda t, lv: f'{t}_{int(round(lv*100))}'
log('pure', len(P), '| non-faces', len(N), '| occluded train', len(O1), '| occluded test', len(O9))
log('occlusion groups:', [gname(*g) for g in GROUPS])

# ---------------- 2. Haar features (same code as Paper A) ----------------
def gen_features(S=19, step=STEP):
    F = []
    for t, (bw, bh) in {'2h': (2, 1), '2v': (1, 2), '3h': (3, 1), '3v': (1, 3), '4': (2, 2)}.items():
        for w in range(bw, S + 1, bw * step):
            for h in range(bh, S + 1, bh * step):
                for y in range(0, S - h + 1, step):
                    for x in range(0, S - w + 1, step):
                        F.append((t, x, y, w, h))
    return F
def integral(X):
    ii = np.zeros((len(X), S + 1, S + 1), np.float32); ii[:, 1:, 1:] = X.cumsum(1).cumsum(2); return ii
def R(ii, x, y, w, h): return ii[:, y+h, x+w] - ii[:, y, x+w] - ii[:, y+h, x] + ii[:, y, x]
def fval(ii, f):
    t, x, y, w, h = f
    if t == '2h': a = w // 2; return R(ii, x, y, a, h) - R(ii, x+a, y, a, h)
    if t == '2v': a = h // 2; return R(ii, x, y, w, a) - R(ii, x, y+a, w, a)
    if t == '3h': a = w // 3; return R(ii, x, y, a, h) - R(ii, x+a, y, a, h) + R(ii, x+2*a, y, a, h)
    if t == '3v': a = h // 3; return R(ii, x, y, w, a) - R(ii, x, y+a, w, a) + R(ii, x, y+2*a, w, a)
    a, b = w // 2, h // 2
    return R(ii, x, y, a, b) - R(ii, x+a, y, a, b) - R(ii, x, y+b, a, b) + R(ii, x+a, y+b, a, b)
F = gen_features(); NF = len(F)
FT = pd.DataFrame(F, columns=['cType', 'x', 'y', 'w', 'h']); FT['area'] = FT.w * FT.h
FT['cx'] = FT.x + FT.w / 2; FT['cy'] = FT.y + FT.h / 2
def fcols(ii, cols): return np.stack([fval(ii, F[j]) for j in cols], 1)
def fmatrix(X):
    ii = integral(X); return fcols(ii, range(NF))
MP, MN, MO = fmatrix(P), fmatrix(N), fmatrix(O1)
II9 = integral(O9)
log('features', NF, '| feature matrices ready')

# ---------------- 3. Stumps (same as Paper A) ----------------
def stump_prep(Xs):
    order = np.argsort(Xs, 0, kind='stable').astype(np.int32)
    xs = np.take_along_axis(Xs, order, 0)
    tie = np.vstack([xs[1:] == xs[:-1], np.ones((1, xs.shape[1]), bool)])
    return order, xs, tie
def stump_errors(prep, w, ispos):
    order, xs, tie = prep
    ws = w.astype(np.float32)[order]; ps = ispos[order]
    Sc = np.cumsum(ws, 0); Sp = np.cumsum(np.where(ps, ws, 0), 0); Sn = Sc - Sp
    Tp, Tn = Sp[-1], Sn[-1]
    eA = Sp + (Tn - Sn); eB = Sn + (Tp - Sp)
    eA[tie] = np.inf; eB[tie] = np.inf
    iA, iB = eA.argmin(0), eB.argmin(0); c = np.arange(xs.shape[1])
    errA, errB = eA[iA, c], eB[iB, c]
    pol = np.where(errA <= errB, 1, -1); i = np.where(pol == 1, iA, iB)
    nxt = np.minimum(i + 1, len(xs) - 1)
    return np.minimum(errA, errB), (xs[i, c] + xs[nxt, c]) / 2, pol
def balanced_stumps(Mp, Mn):
    """Balanced-weight stump (pure vs non-face) for every column, in chunks."""
    nP, nN = len(Mp), len(Mn); ispos = np.r_[np.ones(nP, bool), np.zeros(nN, bool)]
    w = np.where(ispos, 0.5 / nP, 0.5 / nN)
    err = np.empty(Mp.shape[1]); th = np.empty(Mp.shape[1], np.float32); pol = np.empty(Mp.shape[1], int)
    for a in range(0, Mp.shape[1], CHUNK):
        b = min(a + CHUNK, Mp.shape[1])
        e, t, p = stump_errors(stump_prep(np.concatenate([Mp[:, a:b], Mn[:, a:b]])), w, ispos)
        err[a:b], th[a:b], pol[a:b] = e, t, p
    return err, th, pol
def accept(V, th, pol): return (V * pol) > (th * pol)

# ============================== PART 1 ==============================
def estimate_masks(O, lab):
    """Occluder mask per occluded image: robust affine fit O ~ a*P_src + b on the visible pixels;
    pixels that do not follow the fit are counted as occluded.
    v2: multi-start least-trimmed fit (whole image, top, bottom, left and right strips) with the
    constraint a > 0.3. v1 used one start and, at 50% occlusion, could lock onto the occluder
    itself (a ~ 0), which inverted the mask for part of the images."""
    idx = {f: i for i, f in enumerate(pfiles)}; src = lab.source.map(idx).values
    Ps = P[src].reshape(len(O), -1); Ov = O.reshape(len(O), -1)
    def fit(keep):
        n = keep.sum(1) + 1e-6; mx = (Ps * keep).sum(1) / n; my = (Ov * keep).sum(1) / n
        cov = (((Ps - mx[:, None]) * (Ov - my[:, None])) * keep).sum(1)
        var = (((Ps - mx[:, None]) ** 2) * keep).sum(1) + 1e-6
        a = cov / var; b = my - a * mx
        return np.abs(Ov - (a[:, None] * Ps + b[:, None])), a
    g = np.zeros((S, S), bool)
    starts = [np.ones((S, S), bool)]
    for sl in [(slice(0, 5), slice(None)), (slice(S - 5, S), slice(None)),
               (slice(None), slice(0, 5)), (slice(None), slice(S - 5, S))]:
        m = g.copy(); m[sl] = True; starts.append(m)
    best_vis = np.zeros_like(Ov, bool); best_n = np.full(len(Ov), -1); best_a = np.zeros(len(Ov))
    for st in starts:
        r, a = fit(np.broadcast_to(st.ravel(), Ov.shape).copy())
        for _ in range(6):
            r, a = fit(r <= np.quantile(r, 0.30, axis=1, keepdims=True))
        core = r <= np.quantile(r, 0.30, axis=1, keepdims=True)
        scale = np.array([np.median(r[i][core[i]]) for i in range(len(r))]) + 1e-6
        vis = r < np.maximum(6 * scale, 0.25)[:, None]; n = vis.sum(1)
        better = (a > 0.3) & (n > best_n)
        best_vis[better] = vis[better]; best_n[better] = n[better]; best_a[better] = a[better]
    failed = best_n < 0
    log(f'   mask fit: {failed.mean()*100:.2f}% images without a valid fit (a>0.3); median a = {np.median(best_a[~failed]):.2f}')
    best_vis[failed] = True                      # no valid fit: count nothing as hidden
    return (~best_vis).reshape(O.shape)

if '1' in PART:
    log('PART 1: balanced stumps on all pure faces vs all non-faces')
    err, th, pol = balanced_stumps(MP, MN)
    out = FT.copy(); out['stump_err'] = err; out['th'] = th; out['pol'] = pol
    DRp = accept(MP, th, pol).mean(0); FPR = accept(MN, th, pol).mean(0)
    out['DR_pure'], out['FPR'], out['J_pure'] = DRp, FPR, DRp - FPR
    q = lambda M, p: np.quantile(M, p, axis=0)
    lo_p, hi_p = q(MP, 0.025), q(MP, 0.975); sd_p = MP.std(0) + 1e-6; mu_p = MP.mean(0)
    out['BW_pure'] = hi_p - lo_p
    out['neg_in_pure_window'] = ((MN >= lo_p) & (MN <= hi_p)).mean(0)
    sP = MP * pol; sN = MN * pol; sd_pool = np.sqrt((MP.var(0) + MN.var(0)) / 2) + 1e-6
    out['margin_pure'] = (np.quantile(sP, 0.05, 0) - np.quantile(sN, 0.95, 0)) / sd_pool
    neg_hi = np.quantile(sN, 0.95, 0)

    # occluded test copies, feature chunks (all 9 copies of every face)
    gidx = {g: np.where((lab9.type == g[0]) & (lab9.level == g[1]))[0] for g in GROUPS}
    tidx = {t: np.where(lab9.type == t)[0] for t in TYPES}
    cols = {}
    for nm in ['DR_occ_all', 'BW_occ', 'overlap_ratio', 'neg_in_occ_window', 'shift_occ', 'margin_occ']:
        cols[nm] = np.empty(NF)
    for g in GROUPS: cols['DR_' + gname(*g)] = np.empty(NF)
    for t in TYPES: cols['DR_' + t] = np.empty(NF); cols['margin_' + t] = np.empty(NF)
    for a in range(0, NF, CHUNK):
        b = min(a + CHUNK, NF); Mo = fcols(II9, range(a, b))
        Acc = accept(Mo, th[a:b], pol[a:b]); cols['DR_occ_all'][a:b] = Acc.mean(0)
        for g, ix in gidx.items(): cols['DR_' + gname(*g)][a:b] = Acc[ix].mean(0)
        lo_o, hi_o = np.quantile(Mo, 0.025, 0), np.quantile(Mo, 0.975, 0)
        cols['BW_occ'][a:b] = hi_o - lo_o
        inter = np.clip(np.minimum(hi_o, hi_p[a:b]) - np.maximum(lo_o, lo_p[a:b]), 0, None)
        cols['overlap_ratio'][a:b] = inter / (np.maximum(hi_o, hi_p[a:b]) - np.minimum(lo_o, lo_p[a:b]) + 1e-6)
        cols['neg_in_occ_window'][a:b] = ((MN[:, a:b] >= lo_o) & (MN[:, a:b] <= hi_o)).mean(0)
        cols['shift_occ'][a:b] = (Mo.mean(0) - mu_p[a:b]) / sd_p[a:b]
        sO = Mo * pol[a:b]
        cols['margin_occ'][a:b] = (np.quantile(sO, 0.05, 0) - neg_hi[a:b]) / sd_pool[a:b]
        for t, ix in tidx.items():
            cols['DR_' + t][a:b] = Acc[ix].mean(0)
            cols['margin_' + t][a:b] = (np.quantile(sO[ix], 0.05, 0) - neg_hi[a:b]) / sd_pool[a:b]
        log(f'   occluded chunk {b}/{NF}')
    for k, v in cols.items(): out[k] = v
    out['J_occ_all'] = out.DR_occ_all - out.FPR
    for g in GROUPS: out['J_' + gname(*g)] = out['DR_' + gname(*g)] - out.FPR
    for t in TYPES: out['J_' + t] = out['DR_' + t] - out.FPR
    ok = out.J_pure >= JMIN
    out['retention_all'] = np.where(ok, out.J_occ_all / out.J_pure.clip(1e-6), np.nan)
    for g in GROUPS:
        out['ret_' + gname(*g)] = np.where(ok, out['J_' + gname(*g)] / out.J_pure.clip(1e-6), np.nan)
    for t in TYPES:
        out['ret_' + t] = np.where(ok, out['J_' + t] / out.J_pure.clip(1e-6), np.nan)

    # occluder coverage of every feature rectangle, per group (mean mask -> integral image)
    log('estimating occluder masks')
    M9 = estimate_masks(O9, lab9)
    chk = []
    for g, ix in gidx.items():
        chk.append(dict(group=gname(*g), nominal_level=g[1], estimated_hidden_share=M9[ix].mean(), n=len(ix)))
        iim = integral(M9[ix].mean(0, keepdims=True).astype(np.float32))
        out['cov_' + gname(*g)] = [float(R(iim, f[1], f[2], f[3], f[4])[0]) / (f[3] * f[4]) for f in F]
    pd.DataFrame(chk).to_csv(os.path.join(RES, 'pb1_mask_check.csv'), index=False)
    np.save(os.path.join(RES, 'pb1_mean_masks.npy'),
            np.stack([M9[gidx[g]].mean(0) for g in GROUPS]))
    out['good_pure'] = out.margin_pure > 0; out['good_occ'] = out.margin_occ > 0
    out.to_csv(os.path.join(RES, 'pb1_feature_table.csv.gz'), index=False)
    log('feature table saved', out.shape)

    # ---- summaries ----
    out['size'] = pd.qcut(out.area, 3, labels=['small', 'medium', 'large'])
    out['region'] = pd.cut(out.cy, [0, S / 3, 2 * S / 3, S + 1], labels=['upper', 'middle', 'lower'])
    rcols = ['retention_all'] + ['ret_' + t for t in TYPES]
    agg = dict(n_features=('J_pure', 'size'), n_used=('retention_all', 'count'),
               J_pure_median=('J_pure', 'median'), J_occ_median=('J_occ_all', 'median'),
               overlap_median=('overlap_ratio', 'median'), good_pure_share=('good_pure', 'mean'),
               good_occ_share=('good_occ', 'mean'))
    agg.update({c + '_median': (c, 'median') for c in rcols})
    for by, nm in [(['cType'], 'type'), (['size'], 'size'), (['region'], 'region'),
                   (['cType', 'size'], 'type_size'), (['region', 'size'], 'region_size')]:
        out.groupby(by, observed=True).agg(**agg).round(4).to_csv(os.path.join(RES, f'pb1_by_{nm}.csv'))
    # top-K robust features: composition compared with top-K by pure-face J
    top = []
    for nm, col in [('top_by_J_pure', 'J_pure'), ('top_by_J_occ', 'J_occ_all')] + \
                   [(f'top_by_J_{t}', 'J_' + t) for t in TYPES]:
        sel = out.nlargest(K, col)
        r = dict(ranking=nm, K=K, mean_area=sel.area.mean(), median_area=sel.area.median(),
                 J_pure_mean=sel.J_pure.mean(), J_occ_mean=sel.J_occ_all.mean())
        for t in ['2h', '2v', '3h', '3v', '4']: r['share_' + t] = (sel.cType == t).mean()
        for rg in ['upper', 'middle', 'lower']: r['share_' + rg] = (sel.region == rg).mean()
        top.append(r)
    pd.DataFrame(top).round(4).to_csv(os.path.join(RES, 'pb1_topK_composition.csv'), index=False)
    # does hidden area explain lost separating power?
    cr = []
    for g in GROUPS:
        m = ok & np.isfinite(out['ret_' + gname(*g)])
        rho, p = stats.spearmanr(out.loc[m, 'cov_' + gname(*g)], out.loc[m, 'ret_' + gname(*g)])
        cr.append(dict(group=gname(*g), n=int(m.sum()), spearman_rho=rho, p=p,
                       ret_median_cov0=out.loc[m & (out['cov_' + gname(*g)] < 0.05), 'ret_' + gname(*g)].median(),
                       ret_median_cov_half=out.loc[m & out['cov_' + gname(*g)].between(0.25, 0.75), 'ret_' + gname(*g)].median(),
                       ret_median_cov_full=out.loc[m & (out['cov_' + gname(*g)] > 0.95), 'ret_' + gname(*g)].median()))
    pd.DataFrame(cr).to_csv(os.path.join(RES, 'pb1_coverage_vs_retention.csv'), index=False)
    # pixel heat maps: mean retention of features that cover each pixel (features with J_pure >= JMIN)
    maps = {}
    use = np.where(ok)[0]
    for key in ['retention_all'] + ['ret_' + t for t in TYPES]:
        num = np.zeros((S + 1, S + 1)); den = np.zeros((S + 1, S + 1)); v = out[key].values
        for j in use:
            if not np.isfinite(v[j]): continue
            _, x, y, w, h = F[j]
            for arr, val in ((num, v[j]), (den, 1.0)):
                arr[y, x] += val; arr[y, x + w] -= val; arr[y + h, x] -= val; arr[y + h, x + w] += val
        maps[key] = num.cumsum(0).cumsum(1)[:S, :S] / np.maximum(den.cumsum(0).cumsum(1)[:S, :S], 1)
    np.savez(os.path.join(RES, 'pb1_heatmaps.npz'), **maps)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, len(maps), figsize=(3 * len(maps), 3.2))
        for a_, (k, m) in zip(np.atleast_1d(ax), maps.items()):
            im = a_.imshow(m, cmap='viridis', vmin=0, vmax=1); a_.set_title(k.replace('ret_', ''), fontsize=9)
            a_.axis('off')
        fig.colorbar(im, ax=ax, shrink=0.8, label='mean retention of J'); fig.savefig(os.path.join(RES, 'pb1_heatmaps.png'), dpi=200)
    except Exception as e:
        log('heat-map figure skipped:', e)
    pd.set_option('display.width', 220)
    print('\n1A. By feature type:\n', pd.read_csv(os.path.join(RES, 'pb1_by_type.csv')).to_string(index=False))
    print('\n1B. By size:\n', pd.read_csv(os.path.join(RES, 'pb1_by_size.csv')).to_string(index=False))
    print('\n1C. By region:\n', pd.read_csv(os.path.join(RES, 'pb1_by_region.csv')).to_string(index=False))
    print('\n1D. Top-K composition:\n', pd.read_csv(os.path.join(RES, 'pb1_topK_composition.csv')).to_string(index=False))
    print('\n1E. Coverage vs retention:\n', pd.DataFrame(cr).round(4).to_string(index=False))
    print('\n1F. Mask check (estimated hidden share vs nominal level):\n', pd.DataFrame(chk).round(3).to_string(index=False))
    del cols

# ============================== PART 2 ==============================
def train(Fp, Fn, sel, rounds=ROUNDS):
    X = np.ascontiguousarray(np.concatenate([Fp[:, sel], Fn[:, sel]])); nP, nN = len(Fp), len(Fn)
    ispos = np.r_[np.ones(nP, bool), np.zeros(nN, bool)]
    w = np.where(ispos, 0.5 / nP, 0.5 / nN); prep = stump_prep(X); rows = []
    for r in range(rounds):
        w /= w.sum(); err, th, pol = stump_errors(prep, w, ispos)
        k = int(np.argmin(err)); e = max(float(err[k]), 1e-10)
        if e >= 0.5: break
        beta = e / (1 - e); h = (pol[k] * X[:, k]) > (pol[k] * th[k]); w[h == ispos] *= beta
        j = int(sel[k]); t, x, y, ww, hh = F[j]
        rows.append(dict(j=j, cType=t, x=x, y=y, w=ww, l=hh, area=ww * hh, th=float(th[k]),
                         pol=int(pol[k]), err=e, alpha=np.log(1 / beta)))
    return pd.DataFrame(rows)
def H_from_M(M, wc): p = wc.pol.values; return (M[:, wc.j.values] * p) > (wc.th.values * p)
def H_from_II(ii, wc):
    p = wc.pol.values; return (fcols(ii, wc.j.values) * p) > (wc.th.values * p)
def build(wc, Hp, Hn):
    alpha = wc.alpha.values.astype(float)
    alive_p = np.ones(len(Hp), bool); alive_n = np.ones(len(Hn), bool); pool = list(range(len(wc))); stages = []
    while pool and alive_n.any():
        used = []; hp, hn = Hp[alive_p], Hn[alive_n]
        while pool:
            used.append(pool.pop(0))
            sp = hp[:, used] @ alpha[used]; sn = hn[:, used] @ alpha[used]
            th = np.quantile(sp, 1 - STAGE_DR)
            if (sn >= th).mean() <= STAGE_FPR: break
        stages.append((used, th))
        alive_p &= (Hp[:, used] @ alpha[used]) >= th; alive_n &= (Hn[:, used] @ alpha[used]) >= th
    return stages, alpha
def run(stages, alpha, H):
    alive = np.ones(len(H), bool); cost = np.zeros(len(H))
    for used, th in stages:
        cost[alive] += len(used); alive &= (H[:, used] @ alpha[used]) >= th
    return alive, cost
def score(wc, H): a = wc.alpha.values.astype(float); return (H @ a) / a.sum()
def dr_at(pos, neg, f): return (pos > np.quantile(neg, 1 - f)).mean()
def auc(pos, neg): return stats.mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg))

if '2' in PART:
    log('PART 2: robust-pool cascades')
    per, roc, byocc, unseen, pools = [], [], [], [], []
    for seed in SEEDS:
        ts = time.time(); rng = np.random.default_rng(seed)             # same splits as Paper A
        pp = rng.permutation(len(P)); pn = rng.permutation(len(N))
        cP, cN = int(0.8 * len(P)), int(0.8 * len(N))
        trP, vaP, trN, vaN = pp[:cP], pp[cP:], pn[:cN], pn[cN:]
        tr_src = set(np.array(pfiles)[trP]); va_src = set(np.array(pfiles)[vaP])
        trO = np.where(lab1.source.isin(tr_src))[0]; vaO9 = np.where(lab9.source.isin(va_src))[0]
        # --- rankings, training data only ---
        e_tr, th_tr, pol_tr = balanced_stumps(MP[trP], MN[trN])
        FPR_tr = accept(MN[trN], th_tr, pol_tr).mean(0)
        AccO = accept(MO[trO], th_tr, pol_tr); typ1 = lab1.type.values[trO]
        J_mean = AccO.mean(0) - FPR_tr
        J_type = {t: AccO[typ1 == t].mean(0) - FPR_tr for t in TYPES}
        J_worst = np.min(np.stack(list(J_type.values())), 0)
        r2 = np.random.default_rng(1000 + seed)
        POOLS = {'Normal': np.argsort(e_tr)[:K],
                 'Robust-mean': np.argsort(-J_mean)[:K],
                 'Robust-worst': np.argsort(-J_worst)[:K],
                 'Random': r2.choice(NF, K, replace=False)}
        for nm, sel in POOLS.items():
            pools.append(dict(seed=seed, pool=nm, mean_area=FT.area.values[sel].mean(),
                              overlap_with_normal=len(set(sel) & set(POOLS['Normal'])) / K,
                              **{'share_' + t: (FT.cType.values[sel] == t).mean() for t in ['2h', '2v', '3h', '3v', '4']},
                              upper_share=(FT.cy.values[sel] < S / 3).mean(), lower_share=(FT.cy.values[sel] >= 2 * S / 3).mean()))
        ii_occ = II9[vaO9]; labv = lab9.iloc[vaO9].reset_index(drop=True)
        models = {}
        for nm, sel in POOLS.items():
            wc = train(MP[trP], MN[trN], sel); st, al = build(wc, H_from_M(MP[trP], wc), H_from_M(MN[trN], wc))
            models[nm] = (wc, st, al)
            if seed == SEEDS[0]: wc.to_csv(os.path.join(RES, f'pb2_wc_{nm}_seed{seed}.csv'), index=False)
        for nm, (wc, st, al) in models.items():
            Hp, Hn, Ho = H_from_M(MP[vaP], wc), H_from_M(MN[vaN], wc), H_from_II(ii_occ, wc)
            aP, _ = run(st, al, Hp); aN, cN_ = run(st, al, Hn); aO, _ = run(st, al, Ho)
            per.append(dict(seed=seed, model=nm, weak=len(wc), stages=len(st), DR_pure=aP.mean(),
                            DR_occluded=aO.mean(), FPR=aN.mean(), features_per_nonface=cN_.mean()))
            sP, sN, sO = score(wc, Hp), score(wc, Hn), score(wc, Ho)
            r = dict(seed=seed, model=nm, AUC_pure=auc(sP, sN), AUC_occluded=auc(sO, sN))
            for f in FPRS:
                r[f'DRpure@{int(f*100)}%'] = dr_at(sP, sN, f); r[f'DRocc@{int(f*100)}%'] = dr_at(sO, sN, f)
            roc.append(r)
            th5 = np.quantile(sN, 0.95)
            for (t, lv), g in labv.groupby(['type', 'level']):
                byocc.append(dict(seed=seed, model=nm, type=t, level=lv, cascade_DR=aO[g.index].mean(),
                                  DR_at_5pct_FPR=(sO[g.index] > th5).mean(), n=len(g)))
        # --- unseen occlusion type: rank without type T, test on type T only ---
        wcN = models['Normal'][0]; sN_norm = score(wcN, H_from_M(MN[vaN], wcN))
        for T in TYPES:
            keepO = typ1 != T
            Jm = AccO[keepO].mean(0) - FPR_tr; sel = np.argsort(-Jm)[:K]
            wc = train(MP[trP], MN[trN], sel); st, al = build(wc, H_from_M(MP[trP], wc), H_from_M(MN[trN], wc))
            ixT = np.where(labv.type.values == T)[0]; iiT = ii_occ[ixT]
            for nm, w_, st_, al_ in [('Normal', wcN, models['Normal'][1], models['Normal'][2]),
                                     ('Robust-mean-unseen', wc, st, al)]:
                Hn = H_from_M(MN[vaN], w_); Ho = H_from_II(iiT, w_)
                aO, _ = run(st_, al_, Ho); aN, _ = run(st_, al_, Hn)
                sO, sNv = score(w_, Ho), score(w_, Hn)
                unseen.append(dict(seed=seed, unseen_type=T, model=nm, cascade_DR=aO.mean(), cascade_FPR=aN.mean(),
                                   **{f'DRocc@{int(f*100)}%': dr_at(sO, sNv, f) for f in FPRS},
                                   AUC=auc(sO, sNv)))
        log(f'seed {seed} done ({time.time()-ts:.0f}s)')
        # save after every split so a disconnect does not lose finished splits
        for nm, d in [('per_split', per), ('equal_fpr', roc), ('by_occlusion', byocc), ('unseen', unseen), ('pools', pools)]:
            pd.DataFrame(d).to_csv(os.path.join(RES, f'pb2_{nm}.csv'), index=False)

    per, roc, unseen = pd.DataFrame(per), pd.DataFrame(roc), pd.DataFrame(unseen)
    def paired(df, metrics, base, other, key=None):
        out = []
        groups = [(None, df)] if key is None else list(df.groupby(key))
        for gk, d in groups:
            for m in metrics:
                pv = d.pivot(index='seed', columns='model', values=m); b, o = pv[base], pv[other]
                out.append(dict(group=gk, model=other, metric=m, base=b.mean(), other=o.mean(),
                                difference=(o - b).mean(), other_higher=int((o > b).sum()), splits=len(b),
                                paired_t_p=stats.ttest_rel(o, b).pvalue if len(b) > 1 else np.nan))
        return out
    m1 = ['DR_pure', 'DR_occluded', 'FPR', 'features_per_nonface']
    m2 = [c for c in roc.columns if c not in ('seed', 'model')]
    tests = []
    for o in ['Robust-mean', 'Robust-worst', 'Random']:
        tests += paired(per, m1, 'Normal', o) + paired(roc, m2, 'Normal', o)
    m3 = ['cascade_DR', 'cascade_FPR', 'DRocc@1%', 'DRocc@5%', 'AUC']
    tests += paired(unseen, m3, 'Normal', 'Robust-mean-unseen', key='unseen_type')
    tests = pd.DataFrame(tests); tests.to_csv(os.path.join(RES, 'pb2_tests.csv'), index=False)
    pd.set_option('display.width', 220)
    print('\n2A. Cascade operating point, mean (std):\n', per.groupby('model')[['weak', 'stages'] + m1].agg(['mean', 'std']).round(3).to_string())
    print('\n2B. Equal-FPR (monolithic score), mean:\n', roc.groupby('model')[m2].mean().round(3).T.to_string())
    print('\n2C. Unseen occlusion type, mean:\n', unseen.groupby(['unseen_type', 'model'])[m3].mean().round(3).to_string())
    print('\n2D. Paired tests vs Normal:\n', tests.round(4).to_string(index=False))
    print('\n2E. Feature pools:\n', pd.DataFrame(pools).groupby('pool').mean(numeric_only=True).drop(columns='seed').round(3).to_string())

# ============================== PART 3 ==============================
# Why did the Normal pool fail? PART 2 showed that a RANDOM pool of K features gives about the same
# occluded-face detection at equal FPR as the robustness-ranked pools, both far above the Normal pool
# (K lowest initial stump errors). PART 3 tests whether the cause is the pre-selection itself:
#   Full         : no pre-selection, AdaBoost searches all features every round (classical Viola-Jones)
#   Stratified   : K lowest-error features, but K/3 from each face region (upper/middle/lower third,
#                  by feature centre) - informed AND spatially spread
#   Random-a/b/c : three different random pools (variance of the random control)
#   Normal, Robust-worst : repeated from PART 2 as references (same code and seeds, same numbers)
# All trained on pure faces vs non-faces only; same splits as Paper A and PART 2.
def train_full(Mp, Mn, rounds=ROUNDS, chunk=8000):
    nP, nN = len(Mp), len(Mn); ispos = np.r_[np.ones(nP, bool), np.zeros(nN, bool)]
    w = np.where(ispos, 0.5 / nP, 0.5 / nN); preps = []
    for a in range(0, NF, chunk):
        b = min(a + chunk, NF); preps.append((a, stump_prep(np.concatenate([Mp[:, a:b], Mn[:, a:b]]))))
    rows = []
    for r in range(rounds):
        w /= w.sum(); best = (np.inf, None, None, None)
        for a, pr in preps:
            err, th, pol = stump_errors(pr, w, ispos); k = int(np.argmin(err))
            if err[k] < best[0]: best = (float(err[k]), a + k, th[k], pol[k])
        e, j, th, pol = best; e = max(e, 1e-10)
        if e >= 0.5: break
        x = np.concatenate([Mp[:, j], Mn[:, j]]); beta = e / (1 - e)
        h = (pol * x) > (pol * th); w[h == ispos] *= beta
        t, xx, y, ww, hh = F[j]
        rows.append(dict(j=j, cType=t, x=xx, y=y, w=ww, l=hh, area=ww * hh, th=float(th),
                         pol=int(pol), err=e, alpha=np.log(1 / beta)))
    del preps
    return pd.DataFrame(rows)

if '3' in PART:
    log('PART 3: pool controls (Full, Stratified, three Random pools)')
    per3, roc3, occ3, pools3 = [], [], [], []
    region = np.digitize(FT.cy.values, [S / 3, 2 * S / 3])          # 0 upper, 1 middle, 2 lower
    for seed in SEEDS:
        ts = time.time(); rng = np.random.default_rng(seed)
        pp = rng.permutation(len(P)); pn = rng.permutation(len(N))
        cP, cN = int(0.8 * len(P)), int(0.8 * len(N))
        trP, vaP, trN, vaN = pp[:cP], pp[cP:], pn[:cN], pn[cN:]
        tr_src = set(np.array(pfiles)[trP]); va_src = set(np.array(pfiles)[vaP])
        trO = np.where(lab1.source.isin(tr_src))[0]; vaO9 = np.where(lab9.source.isin(va_src))[0]
        e_tr, th_tr, pol_tr = balanced_stumps(MP[trP], MN[trN])
        FPR_tr = accept(MN[trN], th_tr, pol_tr).mean(0)
        AccO = accept(MO[trO], th_tr, pol_tr); typ1 = lab1.type.values[trO]
        J_worst = np.min(np.stack([AccO[typ1 == t].mean(0) - FPR_tr for t in TYPES]), 0)
        order = np.argsort(e_tr)
        strat = np.concatenate([order[region[order] == g][:K // 3 + (1 if g < K % 3 else 0)] for g in range(3)])
        POOLS = {'Normal': order[:K], 'Robust-worst': np.argsort(-J_worst)[:K], 'Stratified': strat}
        for i, tag in enumerate('abc'):
            POOLS[f'Random-{tag}'] = np.random.default_rng((i + 1) * 1000 + seed).choice(NF, K, replace=False)
        for nm, sel in POOLS.items():
            pools3.append(dict(seed=seed, pool=nm, size=len(sel), mean_area=FT.area.values[sel].mean(),
                               upper_share=(region[sel] == 0).mean(), middle_share=(region[sel] == 1).mean(),
                               lower_share=(region[sel] == 2).mean()))
        models = {nm: train(MP[trP], MN[trN], sel) for nm, sel in POOLS.items()}
        tf = time.time(); models['Full'] = train_full(MP[trP], MN[trN]); log(f'   full-pool training {time.time()-tf:.0f}s')
        ii_occ = II9[vaO9]; labv = lab9.iloc[vaO9].reset_index(drop=True)
        for nm, wc in models.items():
            st, al = build(wc, H_from_M(MP[trP], wc), H_from_M(MN[trN], wc))
            if seed == SEEDS[0]: wc.to_csv(os.path.join(RES, f'pb3_wc_{nm}_seed{seed}.csv'), index=False)
            Hp, Hn, Ho = H_from_M(MP[vaP], wc), H_from_M(MN[vaN], wc), H_from_II(ii_occ, wc)
            aP, _ = run(st, al, Hp); aN, cN_ = run(st, al, Hn); aO, _ = run(st, al, Ho)
            rgw = np.digitize((wc.y + wc.l / 2).values, [S / 3, 2 * S / 3])
            per3.append(dict(seed=seed, model=nm, weak=len(wc), stages=len(st), DR_pure=aP.mean(),
                             DR_occluded=aO.mean(), FPR=aN.mean(), features_per_nonface=cN_.mean(),
                             chosen_upper=(rgw == 0).mean(), chosen_middle=(rgw == 1).mean(), chosen_lower=(rgw == 2).mean()))
            sP, sN, sO = score(wc, Hp), score(wc, Hn), score(wc, Ho)
            r = dict(seed=seed, model=nm, AUC_pure=auc(sP, sN), AUC_occluded=auc(sO, sN))
            for f in FPRS:
                r[f'DRpure@{int(f*100)}%'] = dr_at(sP, sN, f); r[f'DRocc@{int(f*100)}%'] = dr_at(sO, sN, f)
            roc3.append(r)
            th5 = np.quantile(sN, 0.95)
            for (t, lv), g in labv.groupby(['type', 'level']):
                occ3.append(dict(seed=seed, model=nm, type=t, level=lv, cascade_DR=aO[g.index].mean(),
                                 DR_at_5pct_FPR=(sO[g.index] > th5).mean(), n=len(g)))
        log(f'seed {seed} done ({time.time()-ts:.0f}s)')
        for nm, d in [('per_split', per3), ('equal_fpr', roc3), ('by_occlusion', occ3), ('pools', pools3)]:
            pd.DataFrame(d).to_csv(os.path.join(RES, f'pb3_{nm}.csv'), index=False)
    per3, roc3 = pd.DataFrame(per3), pd.DataFrame(roc3)
    def paired3(df, metrics, base, other):
        out = []
        for m in metrics:
            pv = df.pivot(index='seed', columns='model', values=m); b, o = pv[base], pv[other]
            out.append(dict(base_model=base, model=other, metric=m, base=b.mean(), other=o.mean(),
                            difference=(o - b).mean(), other_higher=int((o > b).sum()), splits=len(b),
                            paired_t_p=stats.ttest_rel(o, b).pvalue if len(b) > 1 else np.nan))
        return out
    m1 = ['DR_pure', 'DR_occluded', 'FPR', 'features_per_nonface']
    m2 = [c for c in roc3.columns if c not in ('seed', 'model')]
    tests = []
    for o in ['Full', 'Stratified', 'Random-a', 'Random-b', 'Random-c', 'Robust-worst']:
        tests += paired3(per3, m1, 'Normal', o) + paired3(roc3, m2, 'Normal', o)
    for o in ['Full', 'Stratified', 'Robust-worst']:
        tests += paired3(roc3, m2, 'Random-a', o)
    tests = pd.DataFrame(tests); tests.to_csv(os.path.join(RES, 'pb3_tests.csv'), index=False)
    pd.set_option('display.width', 220)
    print('\n3A. Cascade operating point, mean:\n', per3.groupby('model')[['weak', 'stages'] + m1 + ['chosen_upper', 'chosen_middle', 'chosen_lower']].mean().round(3).to_string())
    print('\n3B. Equal-FPR (monolithic score), mean:\n', roc3.groupby('model')[m2].mean().round(3).T.to_string())
    print('\n3C. DR at 5% FPR by occlusion, mean:\n', pd.DataFrame(occ3).groupby(['type', 'level', 'model']).DR_at_5pct_FPR.mean().unstack().round(3).to_string())
    print('\n3D. Paired tests:\n', tests[tests.metric.isin(['DR_occluded', 'FPR', 'DRocc@1%', 'DRocc@5%', 'AUC_occluded', 'DRpure@1%'])].round(4).to_string(index=False))
    print('\n3E. Pools:\n', pd.DataFrame(pools3).groupby('pool').mean(numeric_only=True).drop(columns='seed').round(3).to_string())

log('finished; results in', RES)

#!/usr/bin/env python3
"""
v6.3 optimization experiments: improve inference time & model size while
preserving effectiveness. Core v6.3 code is NOT modified; everything here is
an experimental variant measured on the identical protocol:
  stratified 700 train / 300 test, seed 42, tighten=0.70, continuity_boost=1.50.

Experiments:
  A) Extraction speed: FFT autocorrelation (vs direct O(N^2) np.correlate),
     removal of dead resampling, optional envelope decimation, optional
     linear-interpolation resampling. Equivalence checked on a subset, then
     full-pipeline accuracy re-measured.
  B) Scoring speed: cache feature(cycle) once per cycle (original recomputes
     it for every prototype: up to 45x per record) + precomputed prototype
     constants. Verified numerically identical to region_scores.
  C) Prototype compression: float32/float16 storage, temporal downsampling
     (x2, x4), channel subsets. Each variant re-scores, recalibrates and
     retrains a FIXED classifier (ExtraTrees 200) to isolate its effect;
     5-fold train CV + held-out test accuracy.
  D) Classifier size/latency grid on the baseline 135 features:
     ExtraTrees (trees/depth/min_samples_leaf/ccp_alpha), HistGradientBoosting,
     RandomForest, LogisticRegression, MLP, RBF-SVM. Test accuracy, 5-fold CV,
     serialized size, single-sample latency (n_jobs=1).
  E) Compact tree export: ExtraTrees trees exported to concatenated
     int32/float32 arrays with a small NumPy predictor (no sklearn overhead).
     Agreement with sklearn, size (npz / compressed npz), single latency.
  F) ONNX export if onnxruntime is available (optional, skipped gracefully).
  G) Final recommended combination: fast extraction + best prototype variant
     (by CV) + best classifier (by CV) + compact export, measured end-to-end
     single-thread against the approved baseline (138.9ms, 14.62MB, 97.00%).

Usage:
  python benchmarks/v63_optimization/run_optimization.py [--quick]
"""
import argparse, copy, io, json, os, pickle, sys, time, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, hilbert, find_peaks, resample
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

ROOT = Path(__file__).resolve().parents[2]
BENCH = Path(__file__).resolve().parent
OUT = BENCH / 'results'; OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(os.environ.get('HEART_SOUND_DATA_ROOT', ROOT / 'data/extracted'))
CLASSES = ['AS', 'MR', 'MS', 'MVP', 'N']; C2I = {c: i for i, c in enumerate(CLASSES)}
SEED = 42; TIGHT, BOOST = 0.70, 1.50
N_PTS = 512; TARGET_CYCLES = 3
CACHE_ORIG = Path('/tmp/v63_cycles_orig.pkl')
CACHE_FAST = Path('/tmp/v63_cycles_fast.pkl')
CACHE_INTERP = Path('/tmp/v63_cycles_interp.pkl')

sys.path.insert(0, str(ROOT / 'scripts'))
from run_v6_1_aligned_prototypes import label, extract, build_models, feature
from run_v6_3_regionwise_corrector import region_scores, make_features, tighten_models, calibrate, region_slices

RESULTS = {'protocol': {'split': 'stratified 700/300 seed42', 'tighten': TIGHT, 'boost': BOOST}}

def save_results():
    with open(OUT / 'optimization_summary.json', 'w') as f:
        json.dump(RESULTS, f, indent=2, ensure_ascii=False)

def accs(y, p):
    return {'accuracy': float(accuracy_score(y, p)),
            'balanced_accuracy': float(balanced_accuracy_score(y, p)),
            'macro_f1': float(f1_score(y, p, average='macro'))}

def joblib_bytes(obj):
    b = io.BytesIO(); joblib.dump(obj, b); return b.tell()

def single_latency_ms(predict_fn, X, n=60):
    ts = []
    for i in range(min(n, len(X))):
        t0 = time.perf_counter(); predict_fn(X[i:i+1]); ts.append((time.perf_counter()-t0)*1000)
    return float(np.median(ts))

def cv_accuracy(make_clf, X, y, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    a = []
    for ia, ib in skf.split(X, y):
        m = make_clf(); m.fit(X[ia], y[ia]); a.append(accuracy_score(y[ib], m.predict(X[ib])))
    return float(np.mean(a)), float(np.std(a))

# ---------------------------------------------------------------- extraction
def read_wav(p):
    fs, x = wavfile.read(p); x = np.asarray(x)
    if x.ndim == 2: x = x.mean(1)
    x = x.astype(float); scale = float(max(abs(x.min()), abs(x.max()), 1.0)); x = x/scale; x = x-np.median(x)
    return int(fs), x

def fft_autocorr(z):
    n = len(z); nfft = 1 << int(np.ceil(np.log2(max(2*n, 2))))
    F = np.fft.rfft(z, nfft); return np.fft.irfft(F*np.conj(F), nfft)[:n]

def extract_fast(p, decimate=1, interp=False):
    """Same logic as run_v6_1.extract except: FFT autocorrelation (optional
    envelope decimation), dead per-region resampling removed, optional
    linear-interpolation piecewise resampling instead of FFT resample."""
    fs, raw = read_wav(p); hi = min(1000, fs*.45); lo = max(20, min(25, hi*.2))
    sos = butter(4, [lo/(fs/2), hi/(fs/2)], btype='bandpass', output='sos')
    filt = sosfiltfilt(sos, raw) if len(raw) > 50 else raw
    env = np.abs(hilbert(filt)); win = max(3, int(.025*fs)); smooth = np.convolve(env, np.ones(win)/win, mode='same')
    active = smooth > max(np.percentile(smooth, 30)*.5, smooth.max()*.05)
    ids = np.where(active)[0]; onset = int(ids[0]) if len(ids) else 0; end = int(ids[-1]+1) if len(ids) else len(raw)
    end = max(end, onset+fs//2); x = filt[onset:end]; e = smooth[onset:end]
    # FFT autocorrelation of the (optionally decimated) envelope
    e_ac = e[::decimate] if decimate > 1 else e
    z = e_ac - e_ac.mean(); ac = fft_autocorr(z)
    lo_lag = max(1, int(.30*fs/decimate)); hi_lag = min(len(ac)-1, int(1.50*fs/decimate))
    lag = (lo_lag + int(np.argmax(ac[lo_lag:hi_lag+1])))*decimate if hi_lag > lo_lag else max(1, len(x)//3)
    period = lag/fs
    peaks, _ = find_peaks(e, distance=max(1, int(.20*fs)), prominence=max(e.std()*.20, e.max()*.02))
    starts = []
    for q in peaks:
        if q+lag <= len(x) and (not starts or q-starts[-1] >= .55*lag): starts.append(int(q))
    if not starts and len(x) >= lag: starts = list(range(0, max(1, len(x)-lag+1), lag))
    cycles = []; qualities = []; anchors = []
    alloc = [round(N_PTS*.25), round(N_PTS*.35), round(N_PTS*.20), N_PTS-round(N_PTS*.25)-round(N_PTS*.35)-round(N_PTS*.20)]
    for s in starts[:max(TARGET_CYCLES, len(starts))]:
        b = min(len(x), s+lag); seg = x[s:b]; en = e[s:b]
        if len(seg) < .65*lag: continue
        seg = seg-np.median(seg); q = np.percentile(np.abs(seg), 95); seg = seg/(q+1e-9)
        pp, _ = find_peaks(en, distance=max(1, int(.12*fs)))
        pp = pp[(pp > 0) & (pp < len(en)-1)]
        if len(pp) >= 2:
            pp = pp[np.argsort(en[pp])[-2:]]; pp = np.sort(pp)
            a, b2 = int(pp[0]), int(pp[1])
            if not (0.12*len(seg) < a < b2 < .88*len(seg)): a, b2 = int(.25*len(seg)), int(.60*len(seg))
        else:
            a, b2 = int(.25*len(seg)), int(.60*len(seg))
        cuts = [0, a, b2, len(seg)]
        if interp:
            pieces = []
            for (u, v), nn in zip(zip(cuts[:-1], cuts[1:]), alloc):
                piece = seg[u:v]
                pieces.append(np.interp(np.linspace(0, len(piece)-1, nn), np.arange(len(piece)), piece) if len(piece) > 3 else np.zeros(nn))
            y = np.concatenate(pieces)
        else:
            y = np.concatenate([resample(seg[u:v], nn) if len(seg[u:v]) > 3 else np.zeros(nn) for (u, v), nn in zip(zip(cuts[:-1], cuts[1:]), alloc)])
        if len(y) != N_PTS: y = resample(y, N_PTS)
        y = y[:N_PTS]; der = np.gradient(y); envelope = np.abs(hilbert(y))
        snr = float(np.mean(en)/(np.std(y)+1e-9)); complete = float(len(seg)/lag); anchor_conf = float(min(1, len(pp)/2))
        quality = float(np.clip(.45*min(1, complete)+.30*anchor_conf+.25*np.clip(snr/2, 0, 1), 0, 1))
        cycles.append((y, envelope, der)); qualities.append(quality); anchors.append((s/fs, a/len(seg), b2/len(seg)))
    if not cycles:
        return {'cycles': [], 'quality': [], 'period_s': period, 'bpm': 60/period, 'method': 'failed', 'onset_s': onset/fs, 'n_peaks': len(peaks)}
    order = np.argsort(qualities)[::-1][:TARGET_CYCLES]; order = np.sort(order)
    return {'cycles': [cycles[i] for i in order], 'quality': [qualities[i] for i in order], 'period_s': period, 'bpm': 60/period,
            'method': 'autocorr_landmark_piecewise', 'onset_s': onset/fs, 'n_peaks': len(peaks), 'anchors': [anchors[i] for i in order]}

def load_or_extract(cache_path, fn, paths, tag):
    if cache_path.exists():
        with open(cache_path, 'rb') as f: return pickle.load(f)
    t0 = time.perf_counter(); cache = {}
    for i, p in enumerate(paths):
        cache[str(p)] = fn(p)
        if (i+1) % 200 == 0: print(f'  [{tag}] {i+1}/{len(paths)} {time.perf_counter()-t0:.1f}s', flush=True)
    with open(cache_path, 'wb') as f: pickle.dump(cache, f)
    print(f'  [{tag}] extracted {len(paths)} in {time.perf_counter()-t0:.1f}s', flush=True)
    return cache

# ---------------------------------------------------------------- fast scoring
def ds_mean(a, f):
    if f == 1: return a
    T = (a.shape[-1]//f)*f
    return a[..., :T].reshape(*a.shape[:-1], T//f, f).mean(-1)

def slices_for(T):
    return [(0, round(T*.25)), (round(T*.25), round(T*.60)), (round(T*.60), round(T*.80)), (round(T*.80), T)]

class Prep:
    pass

def prepare_proto(m, channels, ds, dtype):
    dt = np.dtype(dtype)
    def conv(a):
        a = ds_mean(np.asarray(a)[list(channels)], ds)
        store = a.astype(dt)
        return store, store.astype(np.float64)  # compute in float64 from stored precision
    p = Prep()
    _, p.med = conv(m['med']); _, p.mad = conv(m['mad']); _, p.q05 = conv(m['q05']); _, p.q95 = conv(m['q95'])
    p.mad_inv = 1.0/(1.4826*p.mad + 1e-6)
    width = np.maximum(p.q95 - p.q05, .05); p.width_inv = 1.0/(width + .02)
    p.slices = slices_for(p.med.shape[1])
    p.med0_diff = []; p.med0_diff_std = []
    for a, b in p.slices:
        d = np.diff(p.med[0, a:b]); p.med0_diff.append(d); p.med0_diff_std.append(float(np.std(d)))
    p.spectral_med = float(m['med'][5, 0])
    p.storage_bytes = int(sum(np.asarray(m[k])[list(channels)].size for k in ('med', 'mad', 'q05', 'q95')) // ds * dt.itemsize)
    return p

def sim_regions(zs, spectral_z, p):
    out = np.empty((4, 5))
    for ri, (a, b) in enumerate(p.slices):
        zz = zs[:, a:b]; mm = p.med[:, a:b]
        rz = np.abs(zz-mm)*p.mad_inv[:, a:b]
        robust = float(np.mean(np.exp(-np.clip(rz, 0, 20))))
        outside = np.maximum(p.q05[:, a:b]-zz, 0) + np.maximum(zz-p.q95[:, a:b], 0)
        inside = float(np.mean(np.exp(-outside*p.width_inv[:, a:b])))
        shape = float(np.exp(-np.sqrt(np.mean((zz[0]-mm[0])**2))))
        cont = float(np.mean(np.exp(-np.abs(np.diff(zz[0])-p.med0_diff[ri])/(p.med0_diff_std[ri]+.03))))
        spec = float(np.exp(-abs(spectral_z-p.spectral_med)*20))
        out[ri] = [robust, inside, shape, cont, spec]
    return out

def region_scores_fast(records, models, channels=(0, 1, 2, 3, 4, 5), ds=1, dtype=np.float64):
    preps = {c: [prepare_proto(m, channels, ds, dtype) for m in models[c]] for c in CLASSES}
    rows = []
    for rec in records:
        zs_list = []; specs = []
        for cy in rec['cycles']:
            z = feature(cy); specs.append(float(z[5, 0]))
            zs_list.append(ds_mean(z[list(channels)], ds).astype(np.float64))
        class_rows = []
        for c in CLASSES:
            proto = []
            for p in preps[c]:
                ss = [sim_regions(zs, sp, p) for zs, sp in zip(zs_list, specs)]
                proto.append(np.average(ss, axis=0, weights=rec['quality']) if ss else np.zeros((4, 5)))
            class_rows.append(np.max(proto, axis=0) if proto else np.zeros((4, 5)))
        rows.append(class_rows)
    return np.asarray(rows, float)

# ---------------------------------------------------------------- compact trees
def export_trees(clf):
    cl_all, cr_all, feat_all, thr_all, val_all, starts, ends = [], [], [], [], [], [], []
    off = 0
    for est in clf.estimators_:
        t = est.tree_; n = t.node_count
        cl_all.append(t.children_left.astype(np.int32)); cr_all.append(t.children_right.astype(np.int32))
        feat_all.append(t.feature.astype(np.int32)); thr_all.append(t.threshold.astype(np.float32))
        v = t.value[:, 0, :].astype(np.float32); s = v.sum(axis=1, keepdims=True); s[s == 0] = 1; val_all.append(v/s)
        starts.append(off); ends.append(off+n); off += n
    return {'cl': np.concatenate(cl_all), 'cr': np.concatenate(cr_all), 'feat': np.concatenate(feat_all),
            'thr': np.concatenate(thr_all), 'val': np.concatenate(val_all),
            'starts': np.array(starts, np.int64), 'ends': np.array(ends, np.int64), 'n_classes': clf.n_classes_}

def compact_predict_proba(exp, X):
    X = np.atleast_2d(X); cl, cr, feat, thr, val = exp['cl'], exp['cr'], exp['feat'], exp['thr'], exp['val']
    out = np.zeros((len(X), exp['n_classes']))
    for s, e in zip(exp['starts'], exp['ends']):
        for i in range(len(X)):
            node = 0
            while cl[s+node] != -1:
                node = cl[s+node] if X[i, feat[s+node]] <= thr[s+node] else cr[s+node]
            out[i] += val[s+node]
    return out/max(len(exp['starts']), 1)

def npz_bytes(exp, compressed):
    b = io.BytesIO()
    if compressed: np.savez_compressed(b, **exp)
    else: np.savez(b, **exp)
    return b.tell()

# ---------------------------------------------------------------- classifiers
def et(n=200, depth=None, leaf=2, ccp=0.0):
    return ExtraTreesClassifier(n_estimators=n, max_features='sqrt', min_samples_leaf=leaf, max_depth=depth,
                                ccp_alpha=ccp, class_weight='balanced', random_state=SEED, n_jobs=-1)

def classifier_grid():
    return [
        ('ET500_base', lambda: et(500, None, 2)),
        ('ET300', lambda: et(300, None, 2)),
        ('ET200', lambda: et(200, None, 2)),
        ('ET150', lambda: et(150, None, 2)),
        ('ET100', lambda: et(100, None, 2)),
        ('ET50', lambda: et(50, None, 2)),
        ('ET200_d12l2', lambda: et(200, 12, 2)),
        ('ET200_d10l3', lambda: et(200, 10, 3)),
        ('ET200_d8l5', lambda: et(200, 8, 5)),
        ('ET200_d10l5', lambda: et(200, 10, 5)),
        ('ET200_d12l5', lambda: et(200, 12, 5)),
        ('ET150_d10l5', lambda: et(150, 10, 5)),
        ('ET100_d10l5', lambda: et(100, 10, 5)),
        ('ET200_ccp001', lambda: et(200, None, 2, 0.001)),
        ('ET200_ccp005', lambda: et(200, None, 2, 0.005)),
        ('RF200_d12', lambda: RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=2, max_features='sqrt', class_weight='balanced', random_state=SEED, n_jobs=-1)),
        ('HistGB_base', lambda: HistGradientBoostingClassifier(max_iter=250, learning_rate=.06, max_leaf_nodes=15, l2_regularization=1.0, random_state=SEED)),
        ('HistGB_small', lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=.08, max_leaf_nodes=15, l2_regularization=1.0, random_state=SEED)),
        ('HistGB_tiny', lambda: HistGradientBoostingClassifier(max_iter=100, learning_rate=.08, max_leaf_nodes=7, l2_regularization=1.0, random_state=SEED)),
        ('LogReg', lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced', random_state=SEED))),
        ('MLP64', lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), alpha=1.0, max_iter=500, random_state=SEED))),
        ('SVM_RBF', lambda: make_pipeline(StandardScaler(), SVC(C=2.0, gamma='scale', class_weight='balanced', random_state=SEED))),
    ]

def eval_classifier(name, make, Xtr, ytr, Xte, yte, quick=False):
    t0 = time.perf_counter(); m = make(); m.fit(Xtr, ytr); fit_s = time.perf_counter()-t0
    met = accs(yte, m.predict(Xte))
    size = joblib_bytes(m)
    m1 = copy.deepcopy(m)
    if hasattr(m1, 'set_params'):
        try: m1.set_params(n_jobs=1)
        except Exception: pass
    lat1 = single_latency_ms(lambda x: m1.predict(x), Xte, n=30 if quick else 60)
    row = {'name': name, **met, 'size_MB': round(size/1e6, 4), 'single_ms': round(lat1, 3), 'fit_s': round(fit_s, 2)}
    if not quick:
        cvm, cvs = cv_accuracy(make, Xtr, ytr); row['cv_accuracy'] = round(cvm, 4); row['cv_std'] = round(cvs, 4)
    print(f"  {name:16s} acc={met['accuracy']:.4f} macroF1={met['macro_f1']:.4f} size={size/1e6:.3f}MB single={lat1:.2f}ms cv={row.get('cv_accuracy','-')}", flush=True)
    return row, m

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--quick', action='store_true'); args = ap.parse_args()
    quick = args.quick
    t_all = time.perf_counter()

    print('[0] split + original extraction cache...', flush=True)
    paths = sorted(DATA.rglob('*.wav'))
    manifest = pd.DataFrame({'path': [str(p) for p in paths], 'label': [label(p) for p in paths]})
    tr_df, te_df = train_test_split(manifest, train_size=.70, stratify=manifest.label, random_state=SEED)
    tr_df = tr_df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    te_df = te_df.sample(frac=1, random_state=SEED+1).reset_index(drop=True)
    ytr = np.array([C2I[x] for x in tr_df.label]); yte = np.array([C2I[x] for x in te_df.label])
    cache = load_or_extract(CACHE_ORIG, extract, paths, 'orig')
    def recs(df, cache): return [dict(path=str(p), label=lab, **cache[str(p)]) for p, lab in zip(df.path, df.label)]
    train_recs, test_recs = recs(tr_df, cache), recs(te_df, cache)
    test_paths = [Path(p) for p in te_df.path]

    print('[1] baseline v6.3 (original scoring, ET500)...', flush=True)
    t0 = time.perf_counter()
    models = tighten_models(build_models(train_recs), TIGHT)
    ra = region_scores(train_recs, models); rte = region_scores(test_recs, models)
    ra_c, rte_c, mu, sd = calibrate(ra, rte)
    Xtr, Xte = make_features(ra_c, BOOST), make_features(rte_c, BOOST)
    base_clf = et(500, None, 2); base_clf.fit(Xtr, ytr)
    base_met = accs(yte, base_clf.predict(Xte))
    proto_bytes = sum(prepare_proto(m, (0, 1, 2, 3, 4, 5), 1, np.float64).storage_bytes for c in CLASSES for m in models[c])
    RESULTS['baseline'] = {**base_met, 'size_MB': round((proto_bytes + joblib_bytes(base_clf))/1e6, 3),
                           'proto_MB': round(proto_bytes/1e6, 3), 'clf_joblib_MB': round(joblib_bytes(base_clf)/1e6, 3),
                           'score_s': round(time.perf_counter()-t0, 1)}
    print('  baseline:', RESULTS['baseline'], flush=True)
    np.savez('/tmp/v63_baseline_feats.npz', Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte)

    print('[2] fast scoring equivalence + timing...', flush=True)
    sub_tr, sub_te = train_recs[:25], test_recs[:25]
    t0 = time.perf_counter(); orig_sub = region_scores(sub_tr+sub_te, models); t_orig = time.perf_counter()-t0
    t0 = time.perf_counter(); fast_sub = region_scores_fast(sub_tr+sub_te, models); t_fast = time.perf_counter()-t0
    maxdiff = float(np.max(np.abs(orig_sub-fast_sub)))
    RESULTS['fast_scoring'] = {'max_abs_diff_vs_original': maxdiff, 'orig_s_50rec': round(t_orig, 3), 'fast_s_50rec': round(t_fast, 3),
                               'speedup_x': round(t_orig/max(t_fast, 1e-9), 2)}
    print(' ', RESULTS['fast_scoring'], flush=True)

    print('[3] prototype compression variants (fixed ET200)...', flush=True)
    variants = [
        ('base_f64_ds1_ch6', dict(channels=(0, 1, 2, 3, 4, 5), ds=1, dtype=np.float64)),
        ('f32_ds1_ch6', dict(channels=(0, 1, 2, 3, 4, 5), ds=1, dtype=np.float32)),
        ('f16_ds1_ch6', dict(channels=(0, 1, 2, 3, 4, 5), ds=1, dtype=np.float16)),
        ('f32_ds2_ch6', dict(channels=(0, 1, 2, 3, 4, 5), ds=2, dtype=np.float32)),
        ('f32_ds4_ch6', dict(channels=(0, 1, 2, 3, 4, 5), ds=4, dtype=np.float32)),
        ('f32_ds1_ch015', dict(channels=(0, 1, 5), ds=1, dtype=np.float32)),
        ('f32_ds1_ch0125', dict(channels=(0, 1, 2, 5), ds=1, dtype=np.float32)),
        ('f32_ds1_ch05', dict(channels=(0, 5), ds=1, dtype=np.float32)),
        ('f32_ds2_ch015', dict(channels=(0, 1, 5), ds=2, dtype=np.float32)),
        ('f32_ds2_ch0125', dict(channels=(0, 1, 2, 5), ds=2, dtype=np.float32)),
        ('f32_ds4_ch015', dict(channels=(0, 1, 5), ds=4, dtype=np.float32)),
    ]
    if quick: variants = variants[:4]
    vrows = []
    for name, kw in variants:
        t0 = time.perf_counter()
        va = region_scores_fast(train_recs, models, **kw); vb = region_scores_fast(test_recs, models, **kw)
        score_s = time.perf_counter()-t0
        va_c, vb_c, _, _ = calibrate(va, vb)
        Xa, Xb = make_features(va_c, BOOST), make_features(vb_c, BOOST)
        m = et(200, None, 2); m.fit(Xa, ytr); met = accs(yte, m.predict(Xb))
        pbytes = sum(prepare_proto(mm, kw['channels'], kw['ds'], kw['dtype']).storage_bytes for c in CLASSES for mm in models[c])
        row = {'variant': name, **met, 'proto_MB': round(pbytes/1e6, 4), 'score_s_1000rec': round(score_s, 2)}
        if not quick:
            cvm, cvs = cv_accuracy(lambda: et(200, None, 2), Xa, ytr); row['cv_accuracy'] = round(cvm, 4); row['cv_std'] = round(cvs, 4)
        vrows.append(row); print(f"  {name:18s} acc={met['accuracy']:.4f} cv={row.get('cv_accuracy','-')} proto={pbytes/1e6:.3f}MB score={score_s:.1f}s", flush=True)
    RESULTS['prototype_variants'] = vrows
    pd.DataFrame(vrows).to_csv(OUT/'prototype_variants.csv', index=False); save_results()

    print('[4] classifier grid on baseline 135 features...', flush=True)
    grows = []
    fitted = {}
    for name, make in classifier_grid():
        if quick and name not in ('ET500_base', 'ET200', 'ET200_d10l5', 'HistGB_base', 'LogReg'):
            continue
        row, m = eval_classifier(name, make, Xtr, ytr, Xte, yte, quick)
        grows.append(row); fitted[name] = m
    RESULTS['classifier_grid'] = grows
    pd.DataFrame(grows).to_csv(OUT/'classifier_grid.csv', index=False); save_results()

    print('[5] compact tree export (ET200_d10l5 and best ET by test)...', flush=True)
    compact_info = {}
    for cname in ['ET200_d10l5', 'ET200']:
        if cname not in fitted: continue
        clf = fitted[cname]; exp = export_trees(clf)
        agree = float(np.mean(compact_predict_proba(exp, Xte).argmax(1) == clf.predict(Xte)))
        lat_c = single_latency_ms(lambda x: compact_predict_proba(exp, x), Xte, n=30 if quick else 60)
        clf1 = copy.deepcopy(clf); clf1.set_params(n_jobs=1)
        lat_s = single_latency_ms(lambda x: clf1.predict(x), Xte, n=30 if quick else 60)
        compact_info[cname] = {'agreement_with_sklearn': agree, 'npz_MB': round(npz_bytes(exp, False)/1e6, 4),
                               'npz_compressed_MB': round(npz_bytes(exp, True)/1e6, 4),
                               'joblib_MB': round(joblib_bytes(clf)/1e6, 4),
                               'compact_single_ms': round(lat_c, 3), 'sklearn_single_ms': round(lat_s, 3)}
        print(' ', cname, compact_info[cname], flush=True)
    RESULTS['compact_export'] = compact_info; save_results()

    print('[6] ONNX (optional)...', flush=True)
    try:
        import onnxruntime as ort  # noqa
        from skl2onnx import to_onnx
        onx = to_onnx(fitted.get('ET200_d10l5', fitted['ET200']), Xte[:1].astype(np.float32))
        obytes = len(onx.SerializeToString())
        sess = ort.InferenceSession(onx.SerializeToString(), providers=['CPUExecutionProvider'])
        inp = sess.get_inputs()[0].name
        lat_o = single_latency_ms(lambda x: sess.run(None, {inp: x.astype(np.float32)}), Xte, n=30)
        RESULTS['onnx'] = {'available': True, 'size_MB': round(obytes/1e6, 4), 'single_ms': round(lat_o, 3)}
    except Exception as e:
        RESULTS['onnx'] = {'available': False, 'note': str(e)[:200]}
    print(' ', RESULTS['onnx'], flush=True); save_results()

    print('[7] fast extraction: subset equivalence + timing...', flush=True)
    subset = test_paths[:60]
    def time_extract(fn, files):
        ts = []
        for p in files:
            t0 = time.perf_counter(); fn(p); ts.append((time.perf_counter()-t0)*1000)
        return float(np.median(ts)), float(np.mean(ts))
    med_o, _ = time_extract(extract, subset)
    med_f, _ = time_extract(lambda p: extract_fast(p, decimate=1, interp=False), subset)
    med_f4, _ = time_extract(lambda p: extract_fast(p, decimate=4, interp=False), subset)
    med_i, _ = time_extract(lambda p: extract_fast(p, decimate=1, interp=True), subset)
    # equivalence: FFT autocorr (dec=1) vs original
    eq = {'n': 0, 'period_equal': 0, 'ncycles_equal': 0, 'max_cycle_diff': []}
    for p in subset:
        a = extract(p); b = extract_fast(p, decimate=1, interp=False)
        eq['n'] += 1
        if abs(a['period_s']-b['period_s']) < 1e-9: eq['period_equal'] += 1
        if len(a['cycles']) == len(b['cycles']):
            eq['ncycles_equal'] += 1
            for ca, cb in zip(a['cycles'], b['cycles']): eq['max_cycle_diff'].append(float(np.max(np.abs(ca[0]-cb[0]))))
    eq['max_cycle_diff'] = float(np.max(eq['max_cycle_diff'])) if eq['max_cycle_diff'] else None
    RESULTS['extraction'] = {'orig_median_ms': round(med_o, 2), 'fft_median_ms': round(med_f, 2), 'fft_dec4_median_ms': round(med_f4, 2),
                             'fft_interp_median_ms': round(med_i, 2), 'equivalence_dec1': eq}
    print(' ', RESULTS['extraction'], flush=True); save_results()

    print('[8] full pipeline with fast extraction (FFT autocorr)...', flush=True)
    cache_fast = load_or_extract(CACHE_FAST, lambda p: extract_fast(p, decimate=1, interp=False), paths, 'fast')
    train_f, test_f = recs(tr_df, cache_fast), recs(te_df, cache_fast)
    models_f = tighten_models(build_models(train_f), TIGHT)
    va = region_scores_fast(train_f, models_f); vb = region_scores_fast(test_f, models_f)
    va_c, vb_c, _, _ = calibrate(va, vb)
    Xtr_f, Xte_f = make_features(va_c, BOOST), make_features(vb_c, BOOST)
    m500 = et(500, None, 2); m500.fit(Xtr_f, ytr)
    RESULTS['fast_extraction_pipeline'] = {'ET500': accs(yte, m500.predict(Xte_f))}
    print('  fast-extraction ET500:', RESULTS['fast_extraction_pipeline']['ET500'], flush=True)

    if not quick:
        print('[8b] full pipeline with interp resampling...', flush=True)
        cache_i = load_or_extract(CACHE_INTERP, lambda p: extract_fast(p, decimate=1, interp=True), paths, 'interp')
        train_i, test_i = recs(tr_df, cache_i), recs(te_df, cache_i)
        models_i = tighten_models(build_models(train_i), TIGHT)
        va = region_scores_fast(train_i, models_i); vb = region_scores_fast(test_i, models_i)
        va_c, vb_c, _, _ = calibrate(va, vb)
        Xi_tr, Xi_te = make_features(va_c, BOOST), make_features(vb_c, BOOST)
        mi = et(200, None, 2); mi.fit(Xi_tr, ytr)
        RESULTS['fast_extraction_pipeline']['interp_ET200'] = accs(yte, mi.predict(Xi_te))
        print('  interp ET200:', RESULTS['fast_extraction_pipeline']['interp_ET200'], flush=True)
    save_results()

    print('[9] final recommended combination...', flush=True)
    # choose prototype variant: smallest proto among CV within 0.5pt of best CV (fallback: f32 base)
    base_cv = next((r['cv_accuracy'] for r in vrows if r['variant'] == 'base_f64_ds1_ch6'), None)
    chosen_var = 'f32_ds1_ch6'; chosen_kw = dict(channels=(0, 1, 2, 3, 4, 5), ds=1, dtype=np.float32)
    varmap = {v[0]: v[1] for v in variants}
    if base_cv is not None and not quick:
        ok = [r for r in vrows if r.get('cv_accuracy', 0) >= base_cv - 0.005]
        if ok:
            best = min(ok, key=lambda r: r['proto_MB']); chosen_var = best['variant']; chosen_kw = varmap[chosen_var]
    # choose classifier: highest CV accuracy, tie-break smaller size
    chosen_clf_name = 'ET200'; chosen_make = lambda: et(200, None, 2)
    if grows and not quick:
        withcv = [r for r in grows if 'cv_accuracy' in r]
        if withcv:
            best = sorted(withcv, key=lambda r: (-r['cv_accuracy'], r['size_MB']))[0]
            chosen_clf_name = best['name']; chosen_make = dict(classifier_grid())[chosen_clf_name]
    print(f'  chosen prototype variant={chosen_var}, classifier={chosen_clf_name}', flush=True)
    # final training on FAST extraction cycles with chosen variant+classifier
    va = region_scores_fast(train_f, models_f, **chosen_kw); vb = region_scores_fast(test_f, models_f, **chosen_kw)
    va_c, vb_c, mu_f, sd_f = calibrate(va, vb)
    Xtr_fin, Xte_fin = make_features(va_c, BOOST), make_features(vb_c, BOOST)
    fin = chosen_make(); fin.fit(Xtr_fin, ytr)
    fin_met = accs(yte, fin.predict(Xte_fin))
    pbytes_fin = sum(prepare_proto(mm, chosen_kw['channels'], chosen_kw['ds'], chosen_kw['dtype']).storage_bytes for c in CLASSES for mm in models_f[c])
    calib_bytes = joblib_bytes((mu_f, sd_f))
    final = {'prototype_variant': chosen_var, 'classifier': chosen_clf_name, **fin_met,
             'proto_MB': round(pbytes_fin/1e6, 4), 'calibration_MB': round(calib_bytes/1e6, 4)}
    # compact export if tree ensemble
    exp_fin = None
    if hasattr(fin, 'estimators_'):
        exp_fin = export_trees(fin)
        agree = float(np.mean(compact_predict_proba(exp_fin, Xte_fin).argmax(1) == fin.predict(Xte_fin)))
        final['compact_npz_MB'] = round(npz_bytes(exp_fin, True)/1e6, 4)
        final['compact_agreement'] = agree
        final['sklearn_joblib_MB'] = round(joblib_bytes(fin)/1e6, 4)
        final['total_MB_compact'] = round((pbytes_fin + calib_bytes + npz_bytes(exp_fin, True))/1e6, 4)
        final['total_MB_joblib'] = round((pbytes_fin + calib_bytes + joblib_bytes(fin))/1e6, 4)
    else:
        final['total_MB_joblib'] = round((pbytes_fin + calib_bytes + joblib_bytes(fin))/1e6, 4)
    # end-to-end single-thread latency on 60 test files: extract_fast + fast score + predict
    import torch  # ensure single-thread environment parity (not used by v63 path)
    try: torch.set_num_threads(1)
    except Exception: pass
    fin1 = copy.deepcopy(fin)
    if hasattr(fin1, 'set_params'):
        try: fin1.set_params(n_jobs=1)
        except Exception: pass
    e2e = []
    for p in test_paths[:60]:
        t0 = time.perf_counter()
        d = extract_fast(p, decimate=1, interp=False)
        rec = [dict(path=str(p), label=label(p), **d)]
        r = region_scores_fast(rec, models_f, **chosen_kw)
        r_c = (r - mu_f)/sd_f
        X1 = make_features(r_c, BOOST)
        if exp_fin is not None:
            compact_predict_proba(exp_fin, X1)
        else:
            fin1.predict(X1)
        e2e.append((time.perf_counter()-t0)*1000)
    clf_single = single_latency_ms(lambda x: compact_predict_proba(exp_fin, x) if exp_fin is not None else fin1.predict(x), Xte_fin, n=60)
    final['e2e_median_ms'] = round(float(np.median(e2e)), 2); final['e2e_p95_ms'] = round(float(np.percentile(e2e, 95)), 2)
    final['classifier_single_ms'] = round(float(clf_single), 3)
    RESULTS['final_recommended'] = final
    print('  FINAL:', final, flush=True); save_results()

    # figures
    print('[10] figures...', flush=True)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        g = pd.DataFrame(grows)
        fig, ax = plt.subplots(figsize=(8, 5))
        for _, r in g.iterrows(): ax.scatter(r['size_MB'], r['accuracy']*100, s=70)
        for _, r in g.iterrows(): ax.annotate(r['name'], (r['size_MB'], r['accuracy']*100), fontsize=7)
        ax.set_xscale('log'); ax.set_xlabel('Serialized size MB (log)'); ax.set_ylabel('Test accuracy %'); ax.set_title('v6.3 classifier grid: size vs accuracy'); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(OUT/'fig_classifier_tradeoff.png', dpi=160); plt.close(fig)
        v = pd.DataFrame(vrows)
        fig, ax = plt.subplots(figsize=(10, 5)); ax.bar(v['variant'], v['accuracy']*100); ax.set_ylabel('Test accuracy %'); ax.set_title('Prototype compression variants (fixed ET200)'); ax.tick_params(axis='x', rotation=35); ax.grid(axis='y', alpha=.3)
        fig.tight_layout(); fig.savefig(OUT/'fig_prototype_variants.png', dpi=160); plt.close(fig)
        ex = RESULTS['extraction']
        fig, ax = plt.subplots(figsize=(8, 4.5)); labels = ['Original\n(np.correlate)', 'FFT autocorr', 'FFT + decimate4', 'FFT + interp']; vals = [ex['orig_median_ms'], ex['fft_median_ms'], ex['fft_dec4_median_ms'], ex['fft_interp_median_ms']]
        ax.bar(labels, vals); ax.set_ylabel('Median ms / record'); ax.set_title('Extraction speed: original vs optimized'); ax.grid(axis='y', alpha=.3)
        fig.tight_layout(); fig.savefig(OUT/'fig_extraction_speedup.png', dpi=160); plt.close(fig)
    except Exception as e:
        print('  figure error:', e, flush=True)

    RESULTS['total_seconds'] = round(time.perf_counter()-t_all, 1)
    RESULTS['software'] = {'python': sys.version, 'numpy': np.__version__, 'scipy': __import__('scipy').__version__, 'sklearn': __import__('sklearn').__version__}
    save_results()
    print('DONE in', RESULTS['total_seconds'], 's ->', OUT, flush=True)

if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Edge cost comparison: approved v6.3 (prototypes + ExtraTrees) vs 1D-CNN.

Measures, on the SAME 700/300 split and SAME shared cycle extraction:
  - Model size: serialized bytes on disk (joblib pickle for v6.3 parts,
    torch state_dict FP32/FP16/INT8-quantized for 1D-CNN), parameter counts,
    and the in-memory prototype footprint of v6.3.
  - Inference latency: per-record end-to-end (WAV -> cycles -> features -> predict)
    and classifier-only, under a simulated weak edge device: single CPU thread.
    Torch threads pinned to 1; sklearn ExtraTrees pinned via n_jobs=1 for the
    edge profile (a full-parallel profile is also reported for reference).
  - Memory: peak RSS delta of loading/inference, model parameter bytes.
  - Accuracy on the held-out test (same split) so cost is never read alone.

Both models are retrained here from scratch under the fair protocol
(1D-CNN: val-selected epochs then refit on full train, seed 42) so sizes and
latencies correspond to the exact artifacts measured. This is a CPU-thread
simulation of a weak device, not a measurement on physical edge hardware.

Usage:
  python benchmarks/edge_cost_comparison/run_edge_cost.py [--quick]
"""
import argparse, copy, io, json, os, platform, resource, sys, time, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BENCH = Path(__file__).resolve().parent
OUT = BENCH / 'results'; OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(os.environ.get('HEART_SOUND_DATA_ROOT', ROOT / 'data' / 'extracted'))
CLASSES = ['AS', 'MR', 'MS', 'MVP', 'N']; C2I = {c: i for i, c in enumerate(CLASSES)}
SEED = 42; TIGHT, BOOST = 0.70, 1.50

sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'benchmarks' / 'fair_modern_comparison'))
from run_v6_1_aligned_prototypes import label, extract, build_models, feature
from run_v6_3_regionwise_corrector import region_scores, make_features, tighten_models, calibrate
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.ensemble import ExtraTreesClassifier
import joblib, pickle

# Import deep helpers from the fair-comparison module without running its main.
import importlib.util
_spec = importlib.util.spec_from_file_location('faircmp', ROOT / 'benchmarks' / 'fair_modern_comparison' / 'run_fair_comparison.py')
faircmp = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(faircmp)


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

def stats_ms(a):
    a = np.array(a, float)
    return {'mean': float(a.mean()), 'median': float(np.median(a)), 'p95': float(np.percentile(a, 95)),
            'min': float(a.min()), 'std': float(a.std()), 'n': int(len(a))}

def bench(fn, reps):
    ts = []
    out = None
    for _ in range(reps):
        t0 = time.perf_counter(); out = fn(); ts.append((time.perf_counter()-t0)*1000.0)
    return out, ts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='fewer latency reps and CNN epochs')
    ap.add_argument('--cnn-epochs', type=int, default=50)
    ap.add_argument('--reps', type=int, default=30)
    args = ap.parse_args()
    epochs = 10 if args.quick else args.cnn_epochs
    reps = 5 if args.quick else args.reps
    t_all = time.perf_counter()

    # ---------- data: identical split & shared extraction ----------
    print('[1/5] shared extraction + split (700/300, seed 42)...', flush=True)
    paths = sorted(DATA.rglob('*.wav'))
    manifest = pd.DataFrame({'path': [str(p) for p in paths], 'label': [label(p) for p in paths]})
    tr_df, te_df = train_test_split(manifest, train_size=.70, stratify=manifest.label, random_state=SEED)
    tr_df = tr_df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    te_df = te_df.sample(frac=1, random_state=SEED+1).reset_index(drop=True)
    ytr = np.array([C2I[x] for x in tr_df.label]); yte = np.array([C2I[x] for x in te_df.label])
    cache = {str(p): extract(Path(p)) for p in paths}
    def recs(df): return [dict(path=str(p), label=lab, **cache[str(p)]) for p, lab in zip(df.path, df.label)]
    train_recs, test_recs = recs(tr_df), recs(te_df)
    test_paths = [Path(p) for p in te_df.path]

    # ---------- train v6.3 (approved) ----------
    print('[2/5] training v6.3 prototypes + ExtraTrees...', flush=True)
    t0 = time.perf_counter()
    models = tighten_models(build_models(train_recs), TIGHT)
    ra = region_scores(train_recs, models); rte = region_scores(test_recs, models)
    ra_c, rte_c, mu, sd = calibrate(ra, rte)
    Xtr1, Xte1 = make_features(ra_c, BOOST), make_features(rte_c, BOOST)
    clf_par = ExtraTreesClassifier(n_estimators=500, max_features='sqrt', min_samples_leaf=2,
                                   class_weight='balanced', random_state=SEED, n_jobs=-1)
    clf_par.fit(Xtr1, ytr)
    clf_edge = copy.deepcopy(clf_par); clf_edge.set_params(n_jobs=1)  # single-thread edge profile
    v63_train_s = time.perf_counter()-t0
    p_v63 = clf_par.predict(Xte1)
    acc_v63 = float(accuracy_score(yte, p_v63))

    # ---------- train 1D-CNN (fair protocol: val-select epochs, refit full train) ----------
    print(f'[3/5] training 1D-CNN (epochs<={epochs}, seed 42)...', flush=True)
    import torch
    tr_in, va_in = train_test_split(np.arange(len(ytr)), test_size=0.15, stratify=ytr, random_state=SEED)
    Xall = faircmp.raw_cycle_tensor(train_recs); Xte4 = faircmp.raw_cycle_tensor(test_recs)
    mu4 = Xall[tr_in].mean(axis=(0, 2), keepdims=True); sd4 = Xall[tr_in].std(axis=(0, 2), keepdims=True)+1e-6
    def norm4(X): return ((X-mu4)/sd4).astype(np.float32)
    Xn, Xten = norm4(Xall), norm4(Xte4)
    t0 = time.perf_counter()
    _, npar, bestva, best_ep = faircmp.train_deep('cnn1d', Xn[tr_in], ytr[tr_in], Xn[va_in], ytr[va_in], SEED, epochs)
    cnn_model, _, _, _ = faircmp.train_deep('cnn1d', Xn, ytr, None, None, SEED, max(best_ep, 5))
    cnn_train_s = time.perf_counter()-t0
    cnn_model.eval()
    with torch.no_grad(): p_cnn = cnn_model(torch.tensor(Xten)).argmax(1).numpy()
    acc_cnn = float(accuracy_score(yte, p_cnn))

    # ---------- model sizes (serialized bytes) ----------
    print('[4/5] measuring serialized sizes...', flush=True)
    sizes = {}
    # v6.3: prototypes (models dict) + calibration + ExtraTrees (parallel & edge copies identical params)
    buf = io.BytesIO(); joblib.dump(models, buf); sizes['v63_prototypes_joblib_bytes'] = buf.tell()
    buf = io.BytesIO(); joblib.dump((mu, sd), buf); sizes['v63_calibration_joblib_bytes'] = buf.tell()
    buf = io.BytesIO(); joblib.dump(clf_par, buf); sizes['v63_extratrees_joblib_bytes'] = buf.tell()
    buf = io.BytesIO(); pickle.dump(clf_par, buf); sizes['v63_extratrees_pickle_bytes'] = buf.tell()
    # count prototype arrays in memory
    proto_arrays, proto_elems = 0, 0
    for c in CLASSES:
        for m in models[c]:
            for k in ('med', 'mad', 'q05', 'q95'):
                proto_arrays += 1; proto_elems += int(np.asarray(m[k]).size)
    sizes['v63_prototype_arrays'] = proto_arrays; sizes['v63_prototype_floats'] = proto_elems
    sizes['v63_prototype_float64_MB'] = round(proto_elems*8/1e6, 3)
    sizes['v63_prototype_float32_MB'] = round(proto_elems*4/1e6, 3)
    n_protos = sum(len(models[c]) for c in CLASSES)
    sizes['v63_n_prototypes'] = int(n_protos); sizes['v63_n_features'] = int(Xtr1.shape[1])
    sizes['v63_n_trees'] = int(clf_par.n_estimators)
    # 1D-CNN: state dicts FP32 / FP16 / dynamic INT8 quantized
    sd_fp32 = {k: v.cpu() for k, v in cnn_model.state_dict().items()}
    b = io.BytesIO(); torch.save(sd_fp32, b); sizes['cnn1d_state_dict_fp32_bytes'] = b.tell()
    sd_fp16 = {k: (v.half() if v.dtype == torch.float32 else v) for k, v in sd_fp32.items()}
    b = io.BytesIO(); torch.save(sd_fp16, b); sizes['cnn1d_state_dict_fp16_bytes'] = b.tell()
    try:
        qmodel = torch.quantization.quantize_dynamic(copy.deepcopy(cnn_model).eval(), {torch.nn.Conv1d, torch.nn.Linear}, dtype=torch.qint8)
        b = io.BytesIO(); torch.save(qmodel.state_dict(), b); sizes['cnn1d_quantized_int8_bytes'] = b.tell()
        qmodel.eval()
    except Exception as e:
        qmodel = None; sizes['cnn1d_quantized_int8_error'] = str(e)[:200]
    sizes['cnn1d_n_params'] = int(npar)
    sizes['cnn1d_fp32_param_MB'] = round(npar*4/1e6, 3)
    sizes['cnn1d_fp16_param_MB'] = round(npar*2/1e6, 3)
    sizes['cnn1d_int8_param_MB'] = round(npar*1/1e6, 3)
    # Save artifacts for reproducibility (small)
    joblib.dump({'models': models, 'mu': mu, 'sd': sd, 'clf': clf_par}, OUT/'v63_artifact.joblib')
    torch.save({'state_dict': sd_fp32, 'norm_mu': mu4, 'norm_sd': sd4}, OUT/'cnn1d_artifact.pt')

    # ---------- latency: simulated weak edge = single thread ----------
    print('[5/5] latency under single-thread edge profile...', flush=True)
    torch.set_num_threads(1)
    try: torch.set_num_interop_threads(1)
    except Exception: pass
    lat = {}
    # classifier-only latency (features already computed), per record via batch timing / n and single-sample timing
    def v63_clf_batch(): return clf_edge.predict(Xte1)
    _, ts = bench(v63_clf_batch, reps=5)
    lat['v63_classifier_batch300_ms_per_record'] = round(float(np.mean(ts))/len(Xte1), 4)
    def cnn_batch(): 
        with torch.no_grad(): return cnn_model(torch.tensor(Xten)).argmax(1).numpy()
    _, ts = bench(cnn_batch, reps=5)
    lat['cnn1d_batch300_ms_per_record'] = round(float(np.mean(ts))/len(Xten), 4)
    if qmodel is not None:
        def qcnn_batch():
            with torch.no_grad(): return qmodel(torch.tensor(Xten)).argmax(1).numpy()
        _, ts = bench(qcnn_batch, reps=5)
        lat['cnn1d_int8_batch300_ms_per_record'] = round(float(np.mean(ts))/len(Xten), 4)
        with torch.no_grad(): p_q = qmodel(torch.tensor(Xten)).argmax(1).numpy()
        lat['cnn1d_int8_accuracy'] = float(accuracy_score(yte, p_q))
    # per-record end-to-end latency on a fixed subset (WAV -> extract -> features -> predict), single thread
    rng = np.random.default_rng(SEED); subset_idx = rng.choice(len(test_paths), size=min(60, len(test_paths)), replace=False)
    subset = [test_paths[i] for i in subset_idx]
    v63_e2e, cnn_e2e, extract_only = [], [], []
    def v63_e2e_one(p):
        d = extract(p); rec = [dict(path=str(p), label=label(p), **d)]
        r = region_scores(rec, models); r_c = (r-mu)/sd
        return clf_edge.predict(make_features(r_c, BOOST))[0]
    def cnn_e2e_one(p):
        d = extract(p); rec = [dict(path=str(p), label=label(p), **d)]
        X = norm4(faircmp.raw_cycle_tensor(rec))
        with torch.no_grad(): return int(cnn_model(torch.tensor(X)).argmax(1).numpy()[0])
    for p in subset:
        t0 = time.perf_counter(); extract(p); extract_only.append((time.perf_counter()-t0)*1000)
        t0 = time.perf_counter(); v63_e2e_one(p); v63_e2e.append((time.perf_counter()-t0)*1000)
        t0 = time.perf_counter(); cnn_e2e_one(p); cnn_e2e.append((time.perf_counter()-t0)*1000)
    # repeated reps on first 20 subset files for stability stats
    v63_rep, cnn_rep = [], []
    for p in subset[:20]:
        for _ in range(reps):
            t0 = time.perf_counter(); v63_e2e_one(p); v63_rep.append((time.perf_counter()-t0)*1000)
            t0 = time.perf_counter(); cnn_e2e_one(p); cnn_rep.append((time.perf_counter()-t0)*1000)
    lat['shared_extraction_ms_per_record'] = stats_ms(extract_only)
    lat['v63_end_to_end_ms_per_record'] = stats_ms(v63_e2e)
    lat['cnn1d_end_to_end_ms_per_record'] = stats_ms(cnn_e2e)
    lat['v63_end_to_end_repeated'] = stats_ms(v63_rep)
    lat['cnn1d_end_to_end_repeated'] = stats_ms(cnn_rep)
    # classifier-only single-sample latency (features precomputed, looped)
    def time_single(fn, X, n=60):
        ts = []
        for i in range(min(n, len(X))):
            t0 = time.perf_counter(); fn(X[i:i+1]); ts.append((time.perf_counter()-t0)*1000)
        return stats_ms(ts)
    lat['v63_classifier_single_ms'] = time_single(lambda x: clf_edge.predict(x), Xte1)
    lat['cnn1d_classifier_single_ms'] = time_single(lambda x: cnn_model(torch.tensor(x)).argmax(1).numpy(), Xten)
    if qmodel is not None:
        lat['cnn1d_int8_classifier_single_ms'] = time_single(lambda x: qmodel(torch.tensor(x)).argmax(1).numpy(), Xten)
    # throughput: records/sec end-to-end (single thread)
    lat['v63_records_per_sec_e2e'] = round(1000.0/max(lat['v63_end_to_end_ms_per_record']['median'], 1e-9), 2)
    lat['cnn1d_records_per_sec_e2e'] = round(1000.0/max(lat['cnn1d_end_to_end_ms_per_record']['median'], 1e-9), 2)

    summary = {
        'protocol': {
            'split': 'stratified 700 train / 300 test, seed 42 (identical to fair comparison)',
            'shared_preprocessing': 'run_v6_1_aligned_prototypes.extract (same cycles for both models)',
            'edge_profile': 'single CPU thread (torch threads=1, ExtraTrees n_jobs=1); host is 6-core ARM64 CPU — a thread-count simulation, NOT physical edge hardware',
            'cnn_training': f'val-selected epochs (best_epoch={best_ep} of {epochs}) then refit on full 700 train, seed 42, mild augmentation as in fair comparison',
            'v63_setting': f'tighten={TIGHT}, continuity_boost={BOOST}, ExtraTrees 500 trees',
            'latency_reps': reps,
        },
        'accuracy_test': {'v63_extratrees': acc_v63, 'cnn1d_fp32': acc_cnn,
                          **({'cnn1d_int8_quantized': lat.get('cnn1d_int8_accuracy')} if qmodel is not None else {})},
        'training_seconds': {'v63_prototypes_plus_fit': round(v63_train_s, 2), 'cnn1d_valselect_plus_refit': round(cnn_train_s, 2)},
        'model_sizes': sizes,
        'latency_single_thread': lat,
        'resource_usage': {'max_rss_mb': round(rss_mb(), 2)},
        'total_seconds': round(time.perf_counter()-t_all, 2),
        'software': {'python': sys.version, 'torch': torch.__version__, 'sklearn': __import__('sklearn').__version__,
                     'numpy': np.__version__, 'scipy': __import__('scipy').__version__},
        'platform': platform.platform(), 'cpu_count': os.cpu_count(),
    }
    with open(OUT/'edge_cost_summary.json', 'w') as f: json.dump(summary, f, indent=2, ensure_ascii=False)
    # flat CSV for plotting/report
    rows = [
        {'model': 'v6.3 (prototypes+ExtraTrees)', 'accuracy': acc_v63, 'size_MB': round((sizes['v63_prototypes_joblib_bytes']+sizes['v63_calibration_joblib_bytes']+sizes['v63_extratrees_joblib_bytes'])/1e6, 3),
         'params_or_trees': f"{sizes['v63_n_trees']} trees / {sizes['v63_n_prototypes']} protos", 'e2e_median_ms': lat['v63_end_to_end_ms_per_record']['median'], 'clf_single_median_ms': lat['v63_classifier_single_ms']['median']},
        {'model': '1D-CNN FP32', 'accuracy': acc_cnn, 'size_MB': round(sizes['cnn1d_state_dict_fp32_bytes']/1e6, 3),
         'params_or_trees': f"{sizes['cnn1d_n_params']} params", 'e2e_median_ms': lat['cnn1d_end_to_end_ms_per_record']['median'], 'clf_single_median_ms': lat['cnn1d_classifier_single_ms']['median']},
    ]
    if qmodel is not None:
        rows.append({'model': '1D-CNN INT8 quantized', 'accuracy': lat.get('cnn1d_int8_accuracy'), 'size_MB': round(sizes['cnn1d_quantized_int8_bytes']/1e6, 3),
                     'params_or_trees': f"{sizes['cnn1d_n_params']} params (int8)", 'e2e_median_ms': None, 'clf_single_median_ms': lat['cnn1d_int8_classifier_single_ms']['median']})
    pd.DataFrame(rows).to_csv(OUT/'edge_cost_table.csv', index=False)
    print(json.dumps({'accuracy': summary['accuracy_test'], 'sizes': sizes, 'latency_keys': list(lat.keys())}, indent=2, ensure_ascii=False))
    print(f"v63 e2e median {lat['v63_end_to_end_ms_per_record']['median']:.1f}ms | cnn e2e median {lat['cnn1d_end_to_end_ms_per_record']['median']:.1f}ms | shared extract median {lat['shared_extraction_ms_per_record']['median']:.1f}ms")
    print(f"saved to {OUT}")

if __name__ == '__main__':
    main()

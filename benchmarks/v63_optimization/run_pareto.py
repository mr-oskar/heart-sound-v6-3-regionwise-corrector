#!/usr/bin/env python3
"""
Pareto combinations: extraction {original, FFT, FFT+interp} x prototype
compression {f64 base, f32 ds1 ch6, f32 ds2 ch0125, f32 ds2 ch015} x
classifier {ET500, ET200, ET100, ET50, MLP64, LogReg}.
Reports test accuracy, 5-fold train-CV accuracy (classifier-level), total
serialized size, classifier single-sample latency, and measured per-record
scoring time. Also: vectorized scoring prototype (equivalence + speed),
compact-tree export for ET50/ET100/ET500, and end-to-end latency for the
top candidate tiers.
"""
import copy, io, json, os, pickle, sys, time, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

ROOT = Path(__file__).resolve().parents[2]
BENCH = Path(__file__).resolve().parent
OUT = BENCH / 'results'
DATA = Path(os.environ.get('HEART_SOUND_DATA_ROOT', ROOT / 'data/extracted'))
CLASSES = ['AS', 'MR', 'MS', 'MVP', 'N']; C2I = {c: i for i, c in enumerate(CLASSES)}
SEED = 42; TIGHT, BOOST = 0.70, 1.50

sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(BENCH))
from run_v6_1_aligned_prototypes import label, build_models, feature
from run_v6_3_regionwise_corrector import tighten_models, calibrate, make_features
from run_optimization import (region_scores_fast, prepare_proto, ds_mean, slices_for,
                              export_trees, compact_predict_proba, npz_bytes,
                              et, accs, joblib_bytes, cv_accuracy, single_latency_ms)

def load_cache(p):
    with open(p, 'rb') as f: return pickle.load(f)

def vectorized_scores(records, models, channels=(0, 1, 2, 3, 4, 5), ds=1, dtype=np.float32):
    """Vectorized version of region_scores_fast: prototype constants stacked
    into arrays; per cycle, all prototypes of a class scored with broadcasting."""
    ch = list(channels)
    # stack per class: med/mad_inv/q05/q95/width_inv each (P, C, T)
    stacked = {}
    for c in CLASSES:
        ps = [prepare_proto(m, channels, ds, dtype) for m in models[c]]
        stacked[c] = {
            'med': np.stack([p.med for p in ps]), 'mad_inv': np.stack([p.mad_inv for p in ps]),
            'q05': np.stack([p.q05 for p in ps]), 'q95': np.stack([p.q95 for p in ps]),
            'winv': np.stack([p.width_inv for p in ps]), 'spec': np.array([p.spectral_med for p in ps]),
            'slices': ps[0].slices, 'med0diff': [np.stack([p.med0_diff[r] for p in ps]) for r in range(4)],
            'med0diffstd': np.array([[p.med0_diff_std[r] for p in ps] for r in range(4)]),
        }
    rows = []
    for rec in records:
        zs_list = []; specs = []
        for cy in rec['cycles']:
            z = feature(cy); specs.append(float(z[5, 0])); zs_list.append(ds_mean(z[ch], ds).astype(np.float64))
        w = np.asarray(rec['quality'], float); w = w / w.sum() if w.sum() > 0 else w
        class_rows = []
        for c in CLASSES:
            S = stacked[c]; P = S['med'].shape[0]
            agg = np.zeros((P, 4, 5))
            for wi, zs, sp in zip(w, zs_list, specs):
                for ri, (a, b) in enumerate(S['slices']):
                    zz = zs[:, a:b][None, :, :]; mm = S['med'][:, :, a:b]
                    rz = np.abs(zz - mm) * S['mad_inv'][:, :, a:b]
                    robust = np.mean(np.exp(-np.clip(rz, 0, 20)), axis=(1, 2))
                    outside = np.maximum(S['q05'][:, :, a:b] - zz, 0) + np.maximum(zz - S['q95'][:, :, a:b], 0)
                    inside = np.mean(np.exp(-outside * S['winv'][:, :, a:b]), axis=(1, 2))
                    shape = np.exp(-np.sqrt(np.mean((zz[:, 0, :] - mm[:, 0, :])**2, axis=1)))
                    cont = np.mean(np.exp(-np.abs(np.diff(zz[:, 0, :], axis=1) - S['med0diff'][ri]) / (S['med0diffstd'][ri][:, None] + .03)), axis=1)
                    spec = np.exp(-np.abs(sp - S['spec']) * 20)
                    agg[:, ri, :] += wi * np.stack([robust, inside, shape, cont, spec], axis=1)
            class_rows.append(np.max(agg, axis=0))
        rows.append(class_rows)
    return np.asarray(rows, float)

def main():
    paths = sorted(DATA.rglob('*.wav'))
    manifest = pd.DataFrame({'path': [str(p) for p in paths], 'label': [label(p) for p in paths]})
    tr_df, te_df = train_test_split(manifest, train_size=.70, stratify=manifest.label, random_state=SEED)
    tr_df = tr_df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    te_df = te_df.sample(frac=1, random_state=SEED+1).reset_index(drop=True)
    ytr = np.array([C2I[x] for x in tr_df.label]); yte = np.array([C2I[x] for x in te_df.label])
    caches = {'orig': load_cache('/tmp/v63_cycles_orig.pkl'),
              'fastFFT': load_cache('/tmp/v63_cycles_fast.pkl'),
              'interp': load_cache('/tmp/v63_cycles_interp.pkl')}
    def recs(df, cache): return [dict(path=str(p), label=lab, **cache[str(p)]) for p, lab in zip(df.path, df.label)]

    proto_variants = {
        'f64_ds1_ch6': dict(channels=(0, 1, 2, 3, 4, 5), ds=1, dtype=np.float64),
        'f32_ds1_ch6': dict(channels=(0, 1, 2, 3, 4, 5), ds=1, dtype=np.float32),
        'f32_ds2_ch0125': dict(channels=(0, 1, 2, 5), ds=2, dtype=np.float32),
        'f32_ds2_ch015': dict(channels=(0, 1, 5), ds=2, dtype=np.float32),
    }
    classifiers = {
        'ET500': lambda: et(500, None, 2),
        'ET200': lambda: et(200, None, 2),
        'ET100': lambda: et(100, None, 2),
        'ET50': lambda: et(50, None, 2),
        'MLP64': lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), alpha=1.0, max_iter=500, random_state=SEED)),
        'LogReg': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced', random_state=SEED)),
    }
    rows = []; fitted_store = {}
    for ex_name, cache in caches.items():
        train_r, test_r = recs(tr_df, cache), recs(te_df, cache)
        models = tighten_models(build_models(train_r), TIGHT)
        for vname, kw in proto_variants.items():
            t0 = time.perf_counter()
            va = region_scores_fast(train_r, models, **kw); vb = region_scores_fast(test_r, models, **kw)
            score_s = time.perf_counter() - t0
            va_c, vb_c, mu, sd = calibrate(va, vb)
            Xa, Xb = make_features(va_c, BOOST), make_features(vb_c, BOOST)
            pbytes = sum(prepare_proto(mm, kw['channels'], kw['ds'], kw['dtype']).storage_bytes for c in CLASSES for mm in models[c])
            # per-record scoring time (single record, 30 reps on first test rec)
            ts = []
            for _ in range(30):
                t1 = time.perf_counter(); region_scores_fast([test_r[0]], models, **kw); ts.append((time.perf_counter()-t1)*1000)
            score_ms_1 = float(np.median(ts))
            for cname, make in classifiers.items():
                m = make(); m.fit(Xa, ytr); met = accs(yte, m.predict(Xb))
                cvm, cvs = cv_accuracy(make, Xa, ytr)
                size = joblib_bytes(m)
                row = {'extraction': ex_name, 'proto_variant': vname, 'classifier': cname, **met,
                       'cv_accuracy': round(cvm, 4), 'cv_std': round(cvs, 4),
                       'proto_MB': round(pbytes/1e6, 4), 'clf_MB': round(size/1e6, 4),
                       'total_MB': round((pbytes + size)/1e6, 4), 'score_ms_per_record': round(score_ms_1, 2),
                       'score_s_1000': round(score_s, 1)}
                rows.append(row); fitted_store[(ex_name, vname, cname)] = (m, Xa, Xb, models, kw)
                print(f"{ex_name:8s} {vname:16s} {cname:7s} test={met['accuracy']:.4f} cv={cvm:.4f} total={row['total_MB']:.3f}MB score1={score_ms_1:.1f}ms", flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT/'pareto_combinations.csv', index=False)

    print('[vectorized scoring equivalence + speed]', flush=True)
    cache = caches['fastFFT']; train_r, test_r = recs(tr_df, cache), recs(te_df, cache)
    models = tighten_models(build_models(train_r), TIGHT)
    kw = proto_variants['f32_ds2_ch015']
    sub = test_r[:25]
    a = region_scores_fast(sub, models, **kw); b = vectorized_scores(sub, models, **kw)
    maxdiff = float(np.max(np.abs(a-b)))
    def time_per_record(fn, recs_list, reps=3):
        ts = []
        for r in recs_list[:10]:
            for _ in range(reps):
                t0 = time.perf_counter(); fn([r]); ts.append((time.perf_counter()-t0)*1000)
        return float(np.median(ts))
    t_loop = time_per_record(lambda rr: region_scores_fast(rr, models, **kw), sub)
    t_vec = time_per_record(lambda rr: vectorized_scores(rr, models, **kw), sub)
    vec_info = {'max_abs_diff': maxdiff, 'loop_ms_per_record': round(t_loop, 2), 'vectorized_ms_per_record': round(t_vec, 2),
                'speedup_x': round(t_loop/max(t_vec, 1e-9), 2)}
    print(' ', vec_info, flush=True)

    print('[compact export for ET tiers on fastFFT+f32_ds1_ch6]', flush=True)
    compact = {}
    for cname in ['ET50', 'ET100', 'ET500']:
        key = ('fastFFT', 'f32_ds1_ch6', cname)
        if key not in fitted_store: continue
        m, Xa, Xb, models_k, kw_k = fitted_store[key]
        exp = export_trees(m)
        agree = float(np.mean(compact_predict_proba(exp, Xb).argmax(1) == m.predict(Xb)))
        lat_c = single_latency_ms(lambda x: compact_predict_proba(exp, x), Xb, n=60)
        compact[cname] = {'agreement': agree, 'npz_MB': round(npz_bytes(exp, False)/1e6, 4),
                          'npz_compressed_MB': round(npz_bytes(exp, True)/1e6, 4),
                          'joblib_MB': round(joblib_bytes(m)/1e6, 4), 'compact_single_ms': round(lat_c, 3)}
        print(' ', cname, compact[cname], flush=True)

    print('[e2e tiers]', flush=True)
    # extraction medians measured previously (this host): orig 73.3 (subset60) / 79.1 (edge bench), FFT 12.92, interp 11.34
    ext_med = {'orig': 79.1, 'fastFFT': 12.9, 'interp': 11.3}
    tiers = {}
    cand = [
        ('A_accuracy_preserving_ET500_compact', 'fastFFT', 'f32_ds1_ch6', 'ET500', 'compact'),
        ('A2_ET50_compact', 'fastFFT', 'f32_ds1_ch6', 'ET50', 'compact'),
        ('B_balanced_ET100', 'fastFFT', 'f32_ds2_ch0125', 'ET100', 'joblib'),
        ('C_minimal_MLP64', 'fastFFT', 'f32_ds2_ch015', 'MLP64', 'joblib'),
        ('C2_minimal_LogReg', 'fastFFT', 'f32_ds2_ch015', 'LogReg', 'joblib'),
    ]
    for tname, ex_name, vname, cname, mode in cand:
        r = df[(df.extraction == ex_name) & (df.proto_variant == vname) & (df.classifier == cname)]
        if len(r) == 0: continue
        r = r.iloc[0]
        m, Xa, Xb, models_k, kw_k = fitted_store[(ex_name, vname, cname)]
        total = float(r['total_MB']); clf_ms = None
        if mode == 'compact' and hasattr(m, 'estimators_'):
            exp = export_trees(m); total = float(r['proto_MB']) + npz_bytes(exp, True)/1e6
            clf_ms = round(single_latency_ms(lambda x: compact_predict_proba(exp, x), Xb, n=60), 3)
        else:
            m1 = copy.deepcopy(m)
            if hasattr(m1, 'set_params'):
                try: m1.set_params(n_jobs=1)
                except Exception: pass
            clf_ms = round(single_latency_ms(lambda x: m1.predict(x), Xb, n=60), 3)
        score_ms = float(r['score_ms_per_record'])
        tiers[tname] = {'extraction': ex_name, 'proto_variant': vname, 'classifier': cname, 'mode': mode,
                        'test_accuracy': float(r['accuracy']), 'cv_accuracy': float(r['cv_accuracy']),
                        'total_MB': round(total, 4), 'clf_single_ms': clf_ms,
                        'est_e2e_ms': round(ext_med[ex_name] + score_ms + clf_ms, 2),
                        'extract_ms': ext_med[ex_name], 'score_ms': score_ms}
        print(' ', tname, tiers[tname], flush=True)

    summary = {'baseline_approved': {'test_accuracy': 0.97, 'total_MB': 14.62, 'e2e_median_ms': 138.9, 'clf_single_ms': 38.6},
               'vectorized_scoring': vec_info, 'compact_export_fastFFT_f32ds1': compact, 'tiers': tiers,
               'best_by_cv': df.sort_values(['cv_accuracy', 'accuracy'], ascending=False).head(8).to_dict('records'),
               'note': 'CV here is classifier-level CV on features from full-train prototypes (same protocol as classifier grid); test accuracy is held-out 300.'}
    with open(OUT/'pareto_summary.json', 'w') as f: json.dump(summary, f, indent=2, ensure_ascii=False)
    print('DONE', flush=True)

if __name__ == '__main__':
    main()

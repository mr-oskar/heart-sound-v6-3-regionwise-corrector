#!/usr/bin/env python3
"""
Noise robustness: approved v6.3 (original extraction, float64 prototypes,
ExtraTrees-500) vs Tier A2 (FFT extraction, float32 prototypes, ExtraTrees-50
compact export) at clean / 20 / 10 / 5 / 0 dB.

Protocol (identical to benchmarks/fair_modern_comparison):
- Same stratified 700 train / 300 test split, seed 42.
- Both models trained ONCE on clean training data only.
- Noise: deterministic AWGN per test file and SNR level
  (seed = 1000 + snr*10 + j as in the fair comparison noise rule; clean = no noise),
  SNR defined relative to each recording RMS, written to temp float32 WAV,
  then the SAME extraction used in training is applied to noisy files.
- No noisy test record is ever used for fitting prototypes, calibration, or classifiers.
- Additional controls: Tier A (ET500 compact, float32+FFT) and ET100 compact,
  to separate the effect of tree-count reduction from compression/extraction.
- Metrics per level: accuracy, balanced accuracy, macro-F1, per-class recall,
  confusion matrix, n valid cycles, agreement between original and A2 predictions.
Outputs: results/noise_a2_summary.json, noise_a2_metrics.csv,
         noise_a2_confusion.csv, noise_a2_predictions.csv,
         fig_noise_a2.png, run log.
"""
import copy, io, json, os, pickle, sys, tempfile, time, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd
from scipy.io import wavfile
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, recall_score
import joblib

ROOT = Path(__file__).resolve().parents[2]
BENCH = Path(__file__).resolve().parent
OUT = BENCH / 'results'; OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(os.environ.get('HEART_SOUND_DATA_ROOT', ROOT / 'data/extracted'))
CLASSES = ['AS', 'MR', 'MS', 'MVP', 'N']; C2I = {c: i for i, c in enumerate(CLASSES)}
SEED = 42; TIGHT, BOOST = 0.70, 1.50
SNR_LEVELS = ['clean', 20, 10, 5, 0]

sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(BENCH))
from run_v6_1_aligned_prototypes import label, extract
from run_v6_3_regionwise_corrector import region_scores, make_features, tighten_models, calibrate
from run_optimization import extract_fast, region_scores_fast, export_trees, compact_predict_proba, et, accs

def add_noise(path, out_path, snr_db, seed):
    """Deterministic AWGN per file/level, SNR relative to recording RMS.
    Mirrors fair_modern_comparison.make_noisy (seed=1000+snr*10+j)."""
    fs, x = wavfile.read(path); x = np.asarray(x)
    if x.ndim == 2: x = x.mean(axis=1)
    x = x.astype(np.float64)
    scale = max(float(np.max(np.abs(x))), 1.0); x = x/scale
    if snr_db != 'clean':
        rng = np.random.default_rng(int(seed))
        sig_rms = float(np.sqrt(np.mean(x*x)))
        noise_rms = sig_rms/(10.0**(float(snr_db)/20.0))
        x = x + rng.normal(0.0, noise_rms, size=x.shape)
    peak = max(float(np.max(np.abs(x))), 1e-12)
    x = np.clip(x/max(peak, 1.0), -1.0, 1.0)
    wavfile.write(out_path, fs, x.astype(np.float32))

def load_cache(p):
    with open(p, 'rb') as f: return pickle.load(f)

def main():
    t_all = time.perf_counter()
    paths = sorted(DATA.rglob('*.wav'))
    manifest = pd.DataFrame({'path': [str(p) for p in paths], 'label': [label(p) for p in paths]})
    tr_df, te_df = train_test_split(manifest, train_size=.70, stratify=manifest.label, random_state=SEED)
    tr_df = tr_df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    te_df = te_df.sample(frac=1, random_state=SEED+1).reset_index(drop=True)
    ytr = np.array([C2I[x] for x in tr_df.label]); yte = np.array([C2I[x] for x in te_df.label])
    test_paths = [Path(p) for p in te_df.path]

    cache_orig = load_cache('/tmp/v63_cycles_orig.pkl')
    cache_fast = load_cache('/tmp/v63_cycles_fast.pkl')
    def recs(df, cache): return [dict(path=str(p), label=lab, **cache[str(p)]) for p, lab in zip(df.path, df.label)]
    train_orig, train_fast = recs(tr_df, cache_orig), recs(tr_df, cache_fast)

    print('[train] approved original (orig extraction, f64 protos, ET500)...', flush=True)
    from run_v6_1_aligned_prototypes import build_models
    models_o = tighten_models(build_models(train_orig), TIGHT)
    ra_o = region_scores(train_orig, models_o)
    ra_o_c, _, mu_o, sd_o = calibrate(ra_o, ra_o)
    Xo_tr = make_features(ra_o_c, BOOST)
    clf_o = et(500, None, 2); clf_o.fit(Xo_tr, ytr)

    print('[train] Tier A / A2 / ET100 (FFT extraction, f32 protos)...', flush=True)
    models_f = tighten_models(build_models(train_fast), TIGHT)
    kw32 = dict(channels=(0, 1, 2, 3, 4, 5), ds=1, dtype=np.float32)
    ra_f = region_scores_fast(train_fast, models_f, **kw32)
    ra_f_c, _, mu_f, sd_f = calibrate(ra_f, ra_f)
    Xf_tr = make_features(ra_f_c, BOOST)
    clf_A = et(500, None, 2); clf_A.fit(Xf_tr, ytr)          # Tier A
    clf_A2 = et(50, None, 2); clf_A2.fit(Xf_tr, ytr)         # Tier A2
    clf_100 = et(100, None, 2); clf_100.fit(Xf_tr, ytr)      # control
    exp_A = export_trees(clf_A); exp_A2 = export_trees(clf_A2); exp_100 = export_trees(clf_100)

    # sanity: clean test accuracy of each (from cached clean cycles)
    def clean_feats(records, kind):
        if kind == 'orig':
            r = region_scores(records, models_o); return make_features((r-mu_o)/sd_o, BOOST)
        r = region_scores_fast(records, models_f, **kw32); return make_features((r-mu_f)/sd_f, BOOST)
    test_orig = recs(te_df, cache_orig); test_fast = recs(te_df, cache_fast)
    print('  clean orig ET500:', accs(yte, clf_o.predict(clean_feats(test_orig, 'orig'))), flush=True)
    print('  clean A2 ET50 compact:', accs(yte, compact_predict_proba(exp_A2, clean_feats(test_fast, 'fast')).argmax(1)), flush=True)

    metrics = []; conf_rows = []; pred_rows = []
    with tempfile.TemporaryDirectory(prefix='v63_noise_a2_') as tmp:
        tmp = Path(tmp)
        for snr in SNR_LEVELS:
            t0 = time.perf_counter()
            noisy_dir = tmp/str(snr); noisy_dir.mkdir()
            recs_o = []; recs_f = []
            for j, p in enumerate(test_paths):
                dst = noisy_dir/f'{j:04d}_{p.name}'
                seed = 1000 + (0 if snr == 'clean' else int(snr))*10 + j
                add_noise(p, dst, snr, seed)
                recs_o.append(dict(path=str(p), label=te_df.label.iloc[j], **extract(dst)))
                recs_f.append(dict(path=str(p), label=te_df.label.iloc[j], **extract_fast(dst, decimate=1, interp=False)))
            Xo = clean_feats(recs_o, 'orig'); Xf = clean_feats(recs_f, 'fast')
            preds = {
                'original_ET500': clf_o.predict(Xo),
                'A2_ET50_compact': compact_predict_proba(exp_A2, Xf).argmax(1),
                'A_ET500_compact': compact_predict_proba(exp_A, Xf).argmax(1),
                'ET100_compact': compact_predict_proba(exp_100, Xf).argmax(1),
            }
            agree_a2 = float(np.mean(preds['original_ET500'] == preds['A2_ET50_compact']))
            agree_a = float(np.mean(preds['original_ET500'] == preds['A_ET500_compact']))
            for name, pred in preds.items():
                m = accs(yte, pred)
                rec = recall_score(yte, pred, labels=list(range(5)), average=None, zero_division=0)
                metrics.append({'snr_db': str(snr), 'model': name, **m,
                                **{f'recall_{c}': float(v) for c, v in zip(CLASSES, rec)},
                                'n_test': len(yte),
                                'n_cycles_mean': round(float(np.mean([len(r['cycles']) for r in recs_o])), 3)})
                cm = confusion_matrix(yte, pred, labels=list(range(5)))
                for i, tc in enumerate(CLASSES):
                    for jj, pc in enumerate(CLASSES):
                        conf_rows.append({'snr_db': str(snr), 'model': name, 'true': tc, 'predicted': pc, 'count': int(cm[i, jj])})
                for idx, (pp, yy, pr) in enumerate(zip(test_paths, yte, pred)):
                    pred_rows.append({'snr_db': str(snr), 'model': name, 'path': str(pp), 'true': CLASSES[yy],
                                      'predicted': CLASSES[int(pr)], 'correct': bool(yy == pr)})
            print(f"  SNR={snr}: orig={metrics[-4]['accuracy']:.4f} A2={metrics[-3]['accuracy']:.4f} "
                  f"A={metrics[-2]['accuracy']:.4f} ET100={metrics[-1]['accuracy']:.4f} "
                  f"agree(orig,A2)={agree_a2:.4f} agree(orig,A)={agree_a:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    mdf = pd.DataFrame(metrics); mdf.to_csv(OUT/'noise_a2_metrics.csv', index=False)
    pd.DataFrame(conf_rows).to_csv(OUT/'noise_a2_confusion.csv', index=False)
    pd.DataFrame(pred_rows).to_csv(OUT/'noise_a2_predictions.csv', index=False)

    piv = mdf.pivot(index='snr_db', columns='model', values='accuracy')
    order = ['clean', '20', '10', '5', '0']
    piv = piv.reindex(order)
    delta = {}
    for lvl in order:
        delta[lvl] = {'A2_minus_original_pp': round(float((piv.loc[lvl, 'A2_ET50_compact'] - piv.loc[lvl, 'original_ET500'])*100), 3),
                      'A_minus_original_pp': round(float((piv.loc[lvl, 'A_ET500_compact'] - piv.loc[lvl, 'original_ET500'])*100), 3),
                      'ET100_minus_original_pp': round(float((piv.loc[lvl, 'ET100_compact'] - piv.loc[lvl, 'original_ET500'])*100), 3)}
    summary = {
        'protocol': {
            'split': 'stratified 700/300 seed42 (identical to fair comparison)',
            'noise': 'deterministic AWGN per test file/level, seed=1000+snr*10+j (clean=no noise), SNR rel. to recording RMS; temp float32 WAV',
            'training': 'clean-only training for every model; noisy test never used for prototypes/calibration/classifiers',
            'models': {
                'original_ET500': 'original extraction (np.correlate), float64 prototypes, ExtraTrees-500 sklearn (approved)',
                'A2_ET50_compact': 'FFT extraction, float32 prototypes, ExtraTrees-50 compact NPZ export',
                'A_ET500_compact': 'FFT extraction, float32 prototypes, ExtraTrees-500 compact NPZ export (control: compression w/o tree reduction)',
                'ET100_compact': 'FFT extraction, float32 prototypes, ExtraTrees-100 compact NPZ export (control)'},
            'reference_fair_noise': 'fair_modern_comparison noise_robustness.csv v63reg__extra_trees: clean .9700, 20dB .9600, 10dB .9433, 5dB .7567, 0dB .3667 (same noise rule; reproduction check)'},
        'metrics': mdf.to_dict('records'),
        'delta_percentage_points': delta,
        'total_seconds': round(time.perf_counter()-t_all, 1),
        'software': {'python': sys.version, 'numpy': np.__version__, 'sklearn': __import__('sklearn').__version__},
    }
    with open(OUT/'noise_a2_summary.json', 'w') as f: json.dump(summary, f, indent=2, ensure_ascii=False)

    # figure: accuracy vs SNR for the 4 models + delta panel
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={'width_ratios': [1.6, 1]})
        x = np.arange(len(order))
        for name, mk in [('original_ET500', 'o-'), ('A_ET500_compact', 's--'), ('ET100_compact', '^--'), ('A2_ET50_compact', 'x-')]:
            axes[0].plot(x, piv[name].values*100, mk, label=name)
        axes[0].set_xticks(x); axes[0].set_xticklabels([f'{s} dB' if s != 'clean' else 'clean' for s in order])
        axes[0].set_ylabel('Test accuracy %'); axes[0].set_title('Noise robustness: original vs A2 (+ controls)')
        axes[0].grid(alpha=.3); axes[0].legend(fontsize=8)
        d_a2 = piv['A2_ET50_compact'].values - piv['original_ET500'].values
        d_a = piv['A_ET500_compact'].values - piv['original_ET500'].values
        axes[1].plot(x, d_a2*100, 'x-', label='A2 - original')
        axes[1].plot(x, d_a*100, 's--', label='A - original')
        axes[1].axhline(0, color='gray', lw=1)
        axes[1].set_xticks(x); axes[1].set_xticklabels(order); axes[1].set_ylabel('Delta (percentage points)')
        axes[1].set_title('Delta vs approved original'); axes[1].grid(alpha=.3); axes[1].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(OUT/'fig_noise_a2.png', dpi=160); plt.close(fig)
        print('saved fig_noise_a2.png', flush=True)
    except Exception as e:
        print('figure error:', e, flush=True)
    print('DONE', flush=True)

if __name__ == '__main__':
    main()

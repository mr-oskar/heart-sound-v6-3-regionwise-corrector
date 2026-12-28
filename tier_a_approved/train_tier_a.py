#!/usr/bin/env python3
"""
تدريب وتصدير الطبقة A المعتمدة (Tier A Approved).

يبني النموذج بالضبط كما في تجارب benchmarks/v63_optimization (الطبقة A):
  استخراج FFT للدورات -> بناء القوالب من التدريب النظيف فقط (النواة الأصلية
  build_models) -> تضييق 0.70 -> تقييم إقليمي مخزّن السمات مع قوالب float32
  -> معايرة (mu, sd) من التدريب -> سمات 135 (boost=1.50)
  -> ExtraTrees-500 (نفس إعداد v6.3 المعتمد) -> تصدير مدمج NPZ.

ثم يتحقق: اتفاق المدمج مع sklearn (100% متوقع)، دقة الاختبار المحجوب،
أحجام الملفات، وزمن الاستدلال بخيط واحد، ويكتب results/training_summary.json.

الاستخدام:
  python tier_a_approved/train_tier_a.py [--data-root PATH] [--out-model PATH]
"""
import argparse, io, json, os, pickle, sys, time, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, recall_score
from sklearn.ensemble import ExtraTreesClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'results'; OUT.mkdir(parents=True, exist_ok=True)
MODEL_DEFAULT = HERE / 'model' / 'tier_a_model.npz'
CACHE_FAST = Path('/tmp/v63_cycles_fast.pkl')
CLASSES = ['AS', 'MR', 'MS', 'MVP', 'N']; C2I = {c: i for i, c in enumerate(CLASSES)}
SEED = 42; TIGHT, BOOST = 0.70, 1.50

sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'benchmarks' / 'v63_optimization'))
sys.path.insert(0, str(HERE))
from run_v6_1_aligned_prototypes import label, build_models
from run_v6_3_regionwise_corrector import tighten_models, calibrate, make_features
from run_optimization import extract_fast, region_scores_fast, export_trees, compact_predict_proba
from tier_a_lib import TierAModel


def load_or_extract_fast(paths):
    if CACHE_FAST.exists():
        with open(CACHE_FAST, 'rb') as f:
            cache = pickle.load(f)
        if all(str(p) in cache for p in paths):
            print(f'[cache] استخدام {CACHE_FAST} ({len(paths)} ملفًا)', flush=True)
            return cache
    t0 = time.perf_counter(); cache = {}
    for i, p in enumerate(paths):
        cache[str(p)] = extract_fast(p, decimate=1, interp=False)
        if (i + 1) % 200 == 0:
            print(f'  [استخراج FFT] {i+1}/{len(paths)} {time.perf_counter()-t0:.1f}s', flush=True)
    with open(CACHE_FAST, 'wb') as f:
        pickle.dump(cache, f)
    print(f'  [استخراج FFT] اكتمل في {time.perf_counter()-t0:.1f}s', flush=True)
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default=os.environ.get('HEART_SOUND_DATA_ROOT', str(ROOT / 'data/extracted')))
    ap.add_argument('--out-model', default=str(MODEL_DEFAULT))
    args = ap.parse_args()
    t_all = time.perf_counter()
    DATA = Path(args.data_root)

    paths = sorted(DATA.rglob('*.wav'))
    if not paths:
        raise SystemExit(f'لا ملفات WAV في {DATA} — شغّل scripts/extract_dataset.sh أولًا')
    manifest = pd.DataFrame({'path': [str(p) for p in paths], 'label': [label(p) for p in paths]})
    tr_df, te_df = train_test_split(manifest, train_size=.70, stratify=manifest.label, random_state=SEED)
    tr_df = tr_df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    te_df = te_df.sample(frac=1, random_state=SEED + 1).reset_index(drop=True)
    ytr = np.array([C2I[x] for x in tr_df.label]); yte = np.array([C2I[x] for x in te_df.label])

    cache = load_or_extract_fast(paths)
    def recs(df): return [dict(path=str(p), label=lab, **cache[str(p)]) for p, lab in zip(df.path, df.label)]
    train_recs, test_recs = recs(tr_df), recs(te_df)

    print('[1/5] بناء القوالب من التدريب النظيف فقط...', flush=True)
    models = tighten_models(build_models(train_recs), TIGHT)
    kw32 = dict(channels=(0, 1, 2, 3, 4, 5), ds=1, dtype=np.float32)
    print('[2/5] التقييم الإقليمي (سمات مخزّنة، قوالب float32)...', flush=True)
    ra = region_scores_fast(train_recs, models, **kw32)
    rb = region_scores_fast(test_recs, models, **kw32)
    ra_c, rb_c, mu, sd = calibrate(ra, rb)
    Xtr, Xte = make_features(ra_c, BOOST), make_features(rb_c, BOOST)
    print(f'  أبعاد السمات: تدريب {Xtr.shape}، اختبار {Xte.shape}', flush=True)

    print('[3/5] تدريب ExtraTrees-500 (إعداد v6.3 المعتمد)...', flush=True)
    clf = ExtraTreesClassifier(n_estimators=500, max_features='sqrt', min_samples_leaf=2,
                               class_weight='balanced', random_state=SEED, n_jobs=-1)
    clf.fit(Xtr, ytr)
    pred_sk = clf.predict(Xte)

    print('[4/5] التصدير المدمج والتحقق من الاتفاق...', flush=True)
    exp = export_trees(clf)
    probs_c = compact_predict_proba(exp, Xte)
    pred_c = probs_c.argmax(1)
    agreement = float(np.mean(pred_c == pred_sk))
    metrics = {'accuracy': float(accuracy_score(yte, pred_c)),
               'balanced_accuracy': float(balanced_accuracy_score(yte, pred_c)),
               'macro_f1': float(f1_score(yte, pred_c, average='macro')),
               'per_class_recall': {c: float(v) for c, v in zip(CLASSES, recall_score(yte, pred_c, labels=list(range(5)), average=None, zero_division=0))},
               'confusion_matrix': confusion_matrix(yte, pred_c, labels=list(range(5))).tolist(),
               'sklearn_accuracy': float(accuracy_score(yte, pred_sk)),
               'compact_agreement_with_sklearn': agreement}
    print(' ', metrics, flush=True)

    protos_f32 = {}
    for c in CLASSES:
        protos_f32[c] = [{'med': np.asarray(m['med'], dtype=np.float32),
                          'mad': np.asarray(m['mad'], dtype=np.float32),
                          'q05': np.asarray(m['q05'], dtype=np.float32),
                          'q95': np.asarray(m['q95'], dtype=np.float32)} for m in models[c]]
    meta = {'version': 'tier-a-approved-1.0', 'based_on': 'v6.3 regionwise corrector',
            'tighten': TIGHT, 'boost': BOOST, 'seed': SEED,
            'n_train': int(len(ytr)), 'n_test': int(len(yte)), 'n_features': int(Xtr.shape[1]),
            'n_trees': 500, 'test_accuracy': metrics['accuracy']}
    model = TierAModel(protos_f32, mu, sd, exp, meta)
    out_path = Path(args.out_model)
    model.save(out_path)

    print('[5/5] قياس الحجم والزمن...', flush=True)
    # إعادة تحميل والتحقق من تطابق التنبؤات بعد الحفظ/التحميل
    model2 = TierAModel.load(out_path)
    pred_reload = model2.predict_features(Xte)[0]
    reload_agree = float(np.mean(pred_reload == pred_c))
    # زمن الاستدلال الكامل بخيط واحد على 30 ملف اختبار
    import copy
    test_paths = [Path(p) for p in te_df.path]
    e2e = []
    for p in test_paths[:30]:
        t0 = time.perf_counter(); model2.predict_wav(p); e2e.append((time.perf_counter() - t0) * 1000)
    # زمن المصنف المفرد
    ts = []
    for i in range(60):
        t0 = time.perf_counter(); compact_predict_proba(exp, Xte[i:i+1]); ts.append((time.perf_counter() - t0) * 1000)

    size_bytes = out_path.stat().st_size
    summary = {
        'version': 'tier-a-approved-1.0',
        'definition': 'استخراج FFT + قوالب float32 (حساب float64) + ExtraTrees-500 مدمج NPZ؛ مطابق عدديًا للنسخة الأصلية v6.3',
        'protocol': {'split': 'stratified 700/300 seed42', 'tighten': TIGHT, 'boost': BOOST,
                     'training_data': 'clean only; prototypes/calibration fit on train only'},
        'metrics_test300': metrics,
        'reload_agreement': reload_agree,
        'model_file': str(out_path), 'model_size_MB': round(size_bytes / 1e6, 4),
        'latency_single_thread': {
            'end_to_end_median_ms': round(float(np.median(e2e)), 2),
            'end_to_end_p95_ms': round(float(np.percentile(e2e, 95)), 2),
            'classifier_single_median_ms': round(float(np.median(ts)), 3)},
        'comparison_approved_original': {'accuracy': 0.97, 'size_MB': 14.62, 'e2e_median_ms': 138.9},
        'total_seconds': round(time.perf_counter() - t_all, 1),
        'software': {'python': sys.version, 'numpy': np.__version__,
                     'sklearn_train_only': __import__('sklearn').__version__},
    }
    with open(OUT / 'training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    pd.DataFrame({'path': te_df.path, 'true': te_df.label,
                  'predicted': [CLASSES[int(p)] for p in pred_c]}).to_csv(OUT / 'test_predictions.csv', index=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f'DONE -> {out_path} ({size_bytes/1e6:.3f} MB)', flush=True)


if __name__ == '__main__':
    main()

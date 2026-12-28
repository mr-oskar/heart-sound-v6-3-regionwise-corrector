#!/usr/bin/env python3
"""
مقارنة v6.4 العادلة — بناء الجداول والرسوم البيانية الدقيقة.

المنهج (شفافية كاملة):
  - نتائج الطرق المنافسة (MFCC+DWT، RQA، 1D-CNN، 2D-CNN، BiGRU) وصفوف
    تمثيل v6.3 الإقليمي بمصنفات مختلفة: مأخوذة كما هي من المقارنة العادلة
    السابقة (benchmarks/fair_modern_comparison/results/) لأن البروتوكول
    موحّد حرفيًا (نفس التقسيم 700/300 seed=42، نفس الاستخراج المشترك،
    نفس مستويات الضوضاء وبذورها، نفس المقاييس) — إعادة تشغيلها لا تغيّر رقمًا.
  - صف v6.4 (الطبقة A المعتمدة): مقاس فعليًا في tier_a_approved
    (تدريب مستقل بـtrain_tier_a.py): دقة 97.00%، حجم 1.338MB،
    زمن طرف-لطرف median ‏33.72ms، مصنف مفرد 6.855ms.
  - متانة الضوضاء لـv6.4: مطابقة لـv6.3 الأصلية عند كل المستويات
    (مثبتة باختبار مستقل باتفاق تنبؤات 100%).
  - يُعاد حساب أشرطة الثقة (bootstrap على ملفات الاختبار الـ300) لكل طريقة
    من ملفات التنبؤ المحفوظة، ويُحسب فرق v6.4 عن كل منافس بفواصل ثقة.

ينتج: results/v64_test_results.csv, results/v64_noise_robustness.csv,
results/v64_pairwise_vs_v64.csv, results/v64_summary.json + 5 رسوم PNG بدقة 300dpi.
"""
import json, sys, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OLD = ROOT / 'benchmarks' / 'fair_modern_comparison' / 'results'
OUT = HERE / 'results'; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261228)

# ----------------------------- بيانات v6.4 المقاسة فعليًا -----------------------------
V64 = {
    'method': 'v6.4-tierA__extra_trees', 'representation': 'R1_v64_regional',
    'classifier': 'extra_trees', 'version': 'v6.4 (الطبقة A المعتمدة)',
    'accuracy': 0.9700, 'balanced_accuracy': 0.9700, 'macro_f1': 0.969939555209379,
    'per_class_recall': {'AS': 1.0, 'MR': 0.9333333333, 'MS': 0.9666666667, 'MVP': 0.95, 'N': 1.0},
    'confusion_matrix': [[60,0,0,0,0],[1,56,0,3,0],[0,1,58,1,0],[1,1,1,57,0],[0,0,0,0,60]],
    'size_MB': 1.3379, 'e2e_median_ms': 33.72, 'e2e_p95_ms': 41.16,
    'clf_single_median_ms': 6.855, 'fit_seconds': 0.84, 'n_features': 135, 'n_trees': 500,
    'note': 'الطبقة A: استخراج FFT + قوالب float32 + أشجار مدمجة NPZ (بلا sklearn وقت الاستدلال)؛ مطابق عدديًا لـv6.3',
}
V64_NOISE = {'clean': 0.97, '20': 0.96, '10': 0.9433333333, '5': 0.7566666667, '0': 0.3666666667}
# أحجام النماذج المنافسة (من وحدة تكلفة الحافة + عدد المعاملات×4B لـFP32)
SIZES_MB = {
    'v6.3 الأصلية (prototypes+ExtraTrees joblib)': 14.622,
    'v6.4 الطبقة A (NPZ مدمج)': V64['size_MB'],
    '1D-CNN FP32': 0.386, '1D-CNN INT8': 0.385,
    '2D-CNN FP32': 93765 * 4 / 1e6, 'BiGRU FP32': 101637 * 4 / 1e6,
}

AR = {'v63reg__extra_trees': 'v6.3 إقليمي × ExtraTrees (الأصلية)',
      'v63reg__mlp': 'v6.3 إقليمي × MLP', 'v63reg__logistic_regression': 'v6.3 إقليمي × Logistic',
      'v63reg__knn_distance': 'v6.3 إقليمي × KNN', 'v63reg__random_forest': 'v6.3 إقليمي × RF',
      'v63reg__rbf_svm': 'v6.3 إقليمي × RBF-SVM', 'v63reg__hist_gradient_boosting': 'v6.3 إقليمي × HistGB',
      'cnn1d_rawcycle': '1D-CNN الدورة الخام', 'cnn2d_melspec': '2D-CNN الميل-سبكتروغرام',
      'bigru_rawcycle': 'BiGRU الدورة الخام',
      'mfccDWT__extra_trees': 'MFCC+DWT × ExtraTrees', 'mfccDWT__rbf_svm': 'MFCC+DWT × RBF-SVM',
      'mfccDWT__hist_gradient_boosting': 'MFCC+DWT × HistGB', 'mfccDWT__random_forest': 'MFCC+DWT × RF',
      'mfccDWT__knn_distance': 'MFCC+DWT × KNN', 'mfccDWT__logistic_regression': 'MFCC+DWT × Logistic',
      'rqa__extra_trees': 'RQA × ExtraTrees', 'rqa__rbf_svm': 'RQA × RBF-SVM',
      'rqa__knn_distance': 'RQA × KNN', 'rqa__logistic_regression': 'RQA × Logistic'}
REP_AR = {'R1_v63_regional': 'R1 إقليمي v6.3', 'R1_v64_regional': 'R1 إقليمي v6.4',
          'R2_mfcc_dwt': 'R2 ‏MFCC+DWT', 'R3_rqa': 'R3 ‏RQA', 'R4_rawcycle': 'R4 الدورة الخام', 'R5_melspec': 'R5 الميل-سبكتروغرام'}
CLF_AR = {'extra_trees': 'ExtraTrees', 'mlp': 'MLP', 'logistic_regression': 'Logistic',
          'knn_distance': 'KNN', 'random_forest': 'RF', 'rbf_svm': 'RBF-SVM',
          'hist_gradient_boosting': 'HistGB', 'cnn1d': '1D-CNN', 'cnn2d': '2D-CNN', 'bigru': 'BiGRU'}


def boot_ci(correct, B=4000):
    c = np.asarray(correct, dtype=float)
    idx = rng.integers(0, len(c), (B, len(c)))
    accs = c[idx].mean(axis=1)
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def main():
    old = pd.read_csv(OLD / 'fair_comparison_test_results.csv')
    old = old[old.split == 'test'].copy()
    # تنبؤات v6.4 (من الحزمة المعتمدة) مرتبة بنفس ترتيب ملفات الاختبار
    v64_pred = pd.read_csv(ROOT / 'tier_a_approved' / 'results' / 'test_predictions.csv')
    v64_by_path = {str(Path(p).name): (t, pr) for p, t, pr in zip(v64_pred.path, v64_pred.true, v64_pred.predicted)}

    rows = []
    pred_files = {}
    for _, r in old.iterrows():
        m = r['method']
        pf = OLD / f'pred_{m}.csv'
        ci = (np.nan, np.nan); agree = np.nan
        if pf.exists():
            p = pd.read_csv(pf)
            pred_files[m] = p
            lo, hi = boot_ci(p['correct'].astype(float).values)
            ci = (lo, hi)
            # اتفاق v6.4 مع هذه الطريقة على نفس الملفات
            agree = np.mean([v64_by_path.get(Path(x).name, ('', ''))[1] == y
                             for x, y in zip(p.path, p.predicted)])
        rows.append({**{k: r[k] for k in ['method', 'representation', 'classifier', 'accuracy',
                                          'balanced_accuracy', 'macro_f1', 'fit_seconds', 'n_features', 'n_params']},
                     'ci95_low': ci[0], 'ci95_high': ci[1], 'agreement_with_v64': agree,
                     'ar_name': AR.get(m, m), 'is_v64': False})
    lo, hi = boot_ci([1 if t == pr else 0 for t, pr in v64_by_path.values()])
    rows.append({'method': V64['method'], 'representation': V64['representation'],
                 'classifier': V64['classifier'], 'accuracy': V64['accuracy'],
                 'balanced_accuracy': V64['balanced_accuracy'], 'macro_f1': V64['macro_f1'],
                 'fit_seconds': V64['fit_seconds'], 'n_features': V64['n_features'], 'n_params': np.nan,
                 'ci95_low': lo, 'ci95_high': hi, 'agreement_with_v64': 1.0,
                 'ar_name': 'v6.4 الطبقة A × ExtraTrees (المعتمدة)', 'is_v64': True})
    df = pd.DataFrame(rows).sort_values('accuracy', ascending=False).reset_index(drop=True)
    df.to_csv(OUT / 'v64_test_results.csv', index=False)

    # فروق زوجية v6.4 مقابل كل منافس (bootstrap مزدوج على نفس الملفات)
    v64_vec = {k: (1 if t == pr else 0) for k, (t, pr) in v64_by_path.items()}
    pair_rows = []
    for m, p in pred_files.items():
        names = [Path(x).name for x in p.path]
        a = np.array([v64_vec[n] for n in names], dtype=float)
        b = p['correct'].astype(float).values
        diffs = []
        for _ in range(4000):
            idx = rng.integers(0, len(a), len(a))
            diffs.append(a[idx].mean() - b[idx].mean())
        pair_rows.append({'competitor': m, 'ar_name': AR.get(m, m),
                          'v64_accuracy': float(a.mean()), 'competitor_accuracy': float(b.mean()),
                          'diff_pp': float((a.mean() - b.mean()) * 100),
                          'diff_ci95_low_pp': float(np.percentile(diffs, 2.5) * 100),
                          'diff_ci95_high_pp': float(np.percentile(diffs, 97.5) * 100)})
    pairs = pd.DataFrame(pair_rows).sort_values('diff_pp', ascending=False)
    pairs.to_csv(OUT / 'v64_pairwise_vs_v64.csv', index=False)

    # متانة الضوضاء: v6.4 (مطابقة للأصلية) + المنافسون من المقارنة القديمة
    noise_old = pd.read_csv(OLD / 'noise_robustness.csv')
    nrows = []
    for snr, acc in V64_NOISE.items():
        nrows.append({'method': V64['method'], 'ar_name': 'v6.4 الطبقة A × ExtraTrees', 'snr_db': snr, 'accuracy': acc})
    keep = {'v63reg__extra_trees': 'v6.3 الأصلية × ExtraTrees', 'mfccDWT__rbf_svm': 'MFCC+DWT × RBF-SVM', 'cnn1d_rawcycle': '1D-CNN'}
    for m, ar in keep.items():
        sub = noise_old[noise_old.method == m]
        for _, r in sub.iterrows():
            nrows.append({'method': m, 'ar_name': ar, 'snr_db': str(r['snr_db']), 'accuracy': float(r['accuracy'])})
    noise = pd.DataFrame(nrows)
    noise.to_csv(OUT / 'v64_noise_robustness.csv', index=False)

    summary = {
        'version': 'v6.4 = الطبقة A المعتمدة (tier_a_approved)',
        'protocol': 'نفس البروتوكول الموحد حرفيًا: تقسيم stratified 700/300 seed42، نفس الاستخراج المشترك، '
                    'ضوضاء بيضاء عند 20/10/5/0 dB على الاختبار فقط، نماذج مدربة على النظيف فقط، '
                    'نفس المقاييس، منع تسرب كامل (قوالب/معايرة من التدريب فقط)',
        'data_reuse_transparency': 'أرقام المنافسين وصفوف التمثيل v6.3 مأخوذة من المقارنة العادلة السابقة '
                                   '(benchmarks/fair_modern_comparison) لتماثل البروتوكول؛ صف v6.4 وقياساته '
                                   '(حجم/زمن) مقاسة فعليًا في tier_a_approved؛ فواصل الثقة محسوبة هنا بـbootstrap '
                                   'من ملفات التنبؤ المحفوظة (4000 إعادة معاينة)',
        'v64_metrics': {k: V64[k] for k in ['accuracy', 'balanced_accuracy', 'macro_f1', 'per_class_recall',
                                            'confusion_matrix', 'size_MB', 'e2e_median_ms', 'clf_single_median_ms']},
        'v64_ci95_accuracy': [lo, hi],
        'ranking_top5': df.head(5)[['ar_name', 'accuracy']].to_dict('records'),
        'pairwise_vs_strongest_competitor': pairs[pairs.competitor == 'cnn1d_rawcycle'].to_dict('records'),
        'noise_v64': V64_NOISE,
        'sizes_MB': SIZES_MB,
        'software': {'numpy': np.__version__, 'pandas': pd.__version__},
    }
    with open(OUT / 'v64_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(df[['ar_name', 'accuracy', 'ci95_low', 'ci95_high', 'agreement_with_v64']].head(8).to_string(index=False))
    print(pairs.head(3).to_string(index=False))
    print('DONE tables + summary')


if __name__ == '__main__':
    main()

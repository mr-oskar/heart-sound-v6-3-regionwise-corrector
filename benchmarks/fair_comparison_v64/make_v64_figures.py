#!/usr/bin/env python3
"""
رسوم مقارنة v6.4 — خمسة أنواع متميزة، كلٌّ مصمم لسؤال مختلف، بدقة 300dpi
وتشكيل عربي سليم (arabic_reshaper + bidi) وخط Noto Kufi Arabic.

  fig1 الترتيب العام     : أعمدة أفقية مرتبة تنازليًا مع فواصل ثقة 95% (خطأ أفقي)
                           وتمييز بصري لـv6.4 — يجيب: من يتفوق وبأي هامش ثقة؟
  fig2 التصميم العاملي  : خريطة حرارية (تمثيل × مصنف) للدقة — يجيب: أثر التمثيل مقابل المصنف
  fig3 متانة الضوضاء    : منحنيات خطية بنقاط وقيم عند كل مستوى SNR — يجيب: من ينهار أولًا؟
  fig4 الحجم مقابل الدقة: فقاعات (المحور x لوغاريتمي الحجم MB، الحجم=معاملات/أشجار)
                           — يجيب: الكفاءة عند الحافة
  fig5 فروق v6.4 الزوجية: فواصل ثقة (forest plot) لفرق الدقة v6.4 − المنافس بنقاط مئوية
                           — يجيب: هل الفرق معنوي إحصائيًا؟
"""
import json, sys, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter
import arabic_reshaper
from bidi.algorithm import get_display

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = HERE / 'results'
DPI = 300

# ---------------- خط عربي (تسجيل صريح + احتياطي للأرقام/اللاتينية) ----------------
for _p in ['/usr/share/fonts/truetype/noto/NotoKufiArabic-Regular.ttf',
           '/usr/share/fonts/truetype/noto/NotoKufiArabic-Bold.ttf',
           '/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf',
           '/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf',
           '/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf']:
    try:
        fm.fontManager.addfont(_p)
    except Exception:
        pass
plt.rcParams['font.family'] = ['Noto Kufi Arabic', 'Noto Sans Arabic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

CFG = arabic_reshaper.ArabicReshaper(configuration={'delete_harakat': False, 'support_ligatures': True})
def ar(s):
    # ملاحظة مُتحقق منها تجريبيًا: reshaper فقط (بلا get_display) يعطي الاتجاه الصحيح
    # في ماتبلوتليب مع خط Noto Kufi Arabic؛ get_display يعكس ترتيب الكلمات.
    return CFG.reshape(str(s))

C_V64 = '#1B7A43'; C_V63 = '#7FB069'; C_DEEP = '#2471A3'; C_CLAS = '#B03A2E'; C_GREY = '#5D6D7E'
def style_ax(ax, title, xlabel=None, ylabel=None):
    ax.set_title(ar(title), fontsize=15, fontweight='bold', pad=14)
    if xlabel: ax.set_xlabel(ar(xlabel), fontsize=12)
    if ylabel: ax.set_ylabel(ar(ylabel), fontsize=12)
    ax.grid(True, axis='x', alpha=.25); ax.set_axisbelow(True)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=10.5)

df = pd.read_csv(OUT / 'v64_test_results.csv')
pairs = pd.read_csv(OUT / 'v64_pairwise_vs_v64.csv')
noise = pd.read_csv(OUT / 'v64_noise_robustness.csv')
with open(OUT / 'v64_summary.json') as f:
    summ = json.load(f)

# ================= fig1: الترتيب العام مع فواصل ثقة =================
# عند التعادل تُقدَّم v6.4 (النسخة المعتمدة) في الأعلى
d = df.sort_values(['accuracy', 'is_v64'], ascending=True).reset_index(drop=True)
labels = [ar(x) for x in d.ar_name]
acc = d.accuracy.values * 100
lo = (d.ci95_low.values * 100); hi = (d.ci95_high.values * 100)
colors = [C_V64 if v else (C_V63 if 'v6.3' in n else (C_DEEP if 'CNN' in n or 'BiGRU' in n else C_CLAS)) for v, n in zip(d.is_v64, d.ar_name)]
fig, ax = plt.subplots(figsize=(13.5, 9.5))
y = np.arange(len(d))
bars = ax.barh(y, acc, height=.62, color=colors, edgecolor='white', linewidth=.6)
ax.errorbar(acc, y, xerr=[acc - lo, hi - acc], fmt='none', ecolor='#2E4053', elinewidth=1.4, capsize=3.5, capthick=1.4)
for yi, a, h in zip(y, acc, hi):
    ax.text(h + .7, yi, f'{a:.2f}%', va='center', ha='left', fontsize=10.5,
            fontweight='bold' if a >= 96.9 else 'normal', color='#1A252F')
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=11.5)
ax.set_xlim(55, 104)
style_ax(ax, 'ترتيب الطرق في المقارنة العادلة v6.4 — دقة الاختبار مع فاصل ثقة 95% (Bootstrap)',
         'دقة الاختبار (%) — الخطوط الأفقية = فاصل الثقة 95% من 4000 إعادة معاينة على الـ300 ملفًا')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C_V64, label=ar('v6.4 الطبقة A (المعتمدة)')),
                   Patch(color=C_V63, label=ar('تمثيل v6.3 بمصنفات أخرى')),
                   Patch(color=C_DEEP, label=ar('نماذج عميقة حديثة')),
                   Patch(color=C_CLAS, label=ar('تمثيلات مرجعية MFCC+DWT / RQA'))],
          loc='lower right', fontsize=10.5, framealpha=.95)
fig.tight_layout(); fig.savefig(OUT / 'fig1_v64_ranking_ci.png', dpi=DPI); plt.close(fig)

# ================= fig2: خريطة حرارية عامليّة =================
cls_order = ['extra_trees', 'mlp', 'logistic_regression', 'knn_distance', 'random_forest', 'rbf_svm', 'hist_gradient_boosting']
rep_order = ['R1_v64_regional', 'R1_v63_regional', 'R2_mfcc_dwt', 'R3_rqa']
mat = np.full((len(rep_order), len(cls_order)), np.nan)
for _, r in df.iterrows():
    if r['representation'] in rep_order and r['classifier'] in cls_order:
        mat[rep_order.index(r['representation']), cls_order.index(r['classifier'])] = r['accuracy'] * 100
rep_ar = {'R1_v64_regional': 'R1 إقليمي v6.4', 'R1_v63_regional': 'R1 إقليمي v6.3', 'R2_mfcc_dwt': 'R2 ‏MFCC+DWT', 'R3_rqa': 'R3 ‏RQA'}
clf_ar = {'extra_trees': 'ExtraTrees', 'mlp': 'MLP', 'logistic_regression': 'Logistic', 'knn_distance': 'KNN',
          'random_forest': 'RF', 'rbf_svm': 'RBF-SVM', 'hist_gradient_boosting': 'HistGB'}
fig, ax = plt.subplots(figsize=(12.5, 5.6))
im = ax.imshow(mat, cmap='RdYlGn', vmin=60, vmax=100, aspect='auto')
ax.set_xticks(range(len(cls_order))); ax.set_xticklabels([clf_ar[c] for c in cls_order], fontsize=11.5)
ax.set_yticks(range(len(rep_order))); ax.set_yticklabels([ar(rep_ar[r]) for r in rep_order], fontsize=12)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        if np.isfinite(v):
            ax.text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=13,
                    fontweight='bold', color='#10222E' if v > 78 else 'white')
        else:
            ax.text(j, i, '—', ha='center', va='center', fontsize=14, color='#808B96')
ax.set_xticks(np.arange(-.5, len(cls_order), 1), minor=True)
ax.set_yticks(np.arange(-.5, len(rep_order), 1), minor=True)
ax.grid(which='minor', color='white', linewidth=2); ax.tick_params(which='minor', length=0)
style_ax(ax, 'التصميم العاملي: دقة الاختبار (%) حسب التمثيل × المصنف — أثر التمثيل مهيمن',
         'المصنف', '')
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=.9, pad=.02)
cb.set_label(ar('دقة الاختبار (%)'), fontsize=11.5)
cb.ax.tick_params(labelsize=10.5)
fig.tight_layout(); fig.savefig(OUT / 'fig2_v64_factorial_heatmap.png', dpi=DPI); plt.close(fig)

# ================= fig3: متانة الضوضاء =================
order_snr = ['clean', '20', '10', '5', '0']
snr_ar = {'clean': 'نظيف', '20': '20 dB', '10': '10 dB', '5': '5 dB', '0': '0 dB'}
series = [('v6.4 الطبقة A × ExtraTrees', C_V64, 'o', 3.2),
          ('v6.3 الأصلية × ExtraTrees', C_V63, 's', 2.2),
          ('MFCC+DWT × RBF-SVM', C_CLAS, 's', 2.6),
          ('1D-CNN', C_DEEP, '^', 2.6)]
fig, ax = plt.subplots(figsize=(12.5, 6.8))
x = np.arange(len(order_snr))
for name, col, mk, lw in series:
    sub = noise[noise.ar_name == name].set_index('snr_db')
    vals = [sub.loc[s, 'accuracy'] * 100 if s in sub.index else np.nan for s in order_snr]
    ax.plot(x, vals, marker=mk, linewidth=lw, markersize=9, color=col, label=ar(name))
    for xi, v in zip(x, vals):
        if np.isfinite(v):
            ax.annotate(f'{v:.1f}', (xi, v), textcoords='offset points', xytext=(0, 11),
                        ha='center', fontsize=10.5, color=col, fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels([ar(snr_ar[s]) for s in order_snr], fontsize=12)
ax.set_ylim(28, 103)
style_ax(ax, 'متانة الضوضاء تحت البروتوكول الموحد — نماذج مدرّبة على النظيف فقط',
         'مستوى الضوضاء المضاف لملفات الاختبار', 'دقة الاختبار (%)')
ax.grid(True, axis='y', alpha=.25); ax.grid(True, axis='x', alpha=.12)
ax.legend(loc='lower left', fontsize=11, framealpha=.95)
fig.tight_layout(); fig.savefig(OUT / 'fig3_v64_noise_robustness.png', dpi=DPI); plt.close(fig)

# ================= fig4: الحجم مقابل الدقة (فقاعات) =================
sizes = summ['sizes_MB']
items = [
    ('v6.4 الطبقة A (ET500 مدمج)', sizes['v6.4 الطبقة A (NPZ مدمج)'], 0.9700, C_V64, 900),
    ('v6.3 الأصلية (ET500 joblib)', sizes['v6.3 الأصلية (prototypes+ExtraTrees joblib)'], 0.9700, C_V63, 900),
    ('1D-CNN FP32', sizes['1D-CNN FP32'], 0.913333, C_DEEP, 320),
    ('1D-CNN INT8', sizes['1D-CNN INT8'], 0.913333, C_DEEP, 220),
    ('2D-CNN FP32', sizes['2D-CNN FP32'], 0.816667, C_DEEP, 300),
    ('BiGRU FP32', sizes['BiGRU FP32'], 0.636667, C_DEEP, 340),
]
fig, ax = plt.subplots(figsize=(12.5, 7.2))
offsets = {'v6.4 الطبقة A (ET500 مدمج)': (14, 12), 'v6.3 الأصلية (ET500 joblib)': (14, -24),
           '1D-CNN FP32': (14, 14), '1D-CNN INT8': (14, -26),
           '2D-CNN FP32': (14, 10), 'BiGRU FP32': (14, 10)}
for name, sz, acc_v, col, s in items:
    ax.scatter(sz, acc_v * 100, s=s, c=col, alpha=.78, edgecolors='white', linewidth=1.2, zorder=3)
    dx, dy = offsets.get(name, (14, 10))
    ax.annotate(ar(f'{name} — {acc_v*100:.2f}%'), (sz, acc_v * 100),
                textcoords='offset points', xytext=(dx, dy), fontsize=11.5, fontweight='bold', color=col)
ax.set_xscale('log')
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f'{v:g}'))
ax.set_xlim(0.22, 40); ax.set_ylim(58, 101)
style_ax(ax, 'الحجم مقابل الدقة — الكفاءة عند الحافة (فقاعة = نموذج كامل قابل للنشر)',
         'حجم النموذج المسلسل (MB — مقياس لوغاريتمي)', 'دقة الاختبار (%)')
ax.axvspan(0.22, 2.0, color=C_V64, alpha=.06)
ax.text(0.26, 60.5, ar('منطقة النشر الخفيف (<2MB)'), fontsize=11, color=C_V64, fontweight='bold')
fig.tight_layout(); fig.savefig(OUT / 'fig4_v64_size_vs_accuracy.png', dpi=DPI); plt.close(fig)

# ================= fig5: فواصل فروق v6.4 الزوجية =================
p = pairs.sort_values('diff_pp', ascending=True).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(12.5, 8.6))
y = np.arange(len(p))
vals = p.diff_pp.values; lo_p = p.diff_ci95_low_pp.values; hi_p = p.diff_ci95_high_pp.values
cols = [C_V64 if l >= 0 else C_CLAS for l in lo_p]
ax.barh(y, vals, height=.58, color=cols, alpha=.85, edgecolor='white')
ax.errorbar(vals, y, xerr=[vals - lo_p, hi_p - vals], fmt='none', ecolor='#2E4053', elinewidth=1.5, capsize=3.5)
ax.axvline(0, color='#1A252F', linewidth=1.6)
for yi, v, h in zip(y, vals, hi_p):
    ax.text(h + .5, yi, f'{v:+.2f}', va='center', fontsize=10.5, fontweight='bold')
ax.set_yticks(y); ax.set_yticklabels([ar(x) for x in p.ar_name], fontsize=11.5)
style_ax(ax, 'فرق دقة v6.4 عن كل منافس (نقاط مئوية) مع فاصل ثقة 95% — Bootstrap زوجي',
         'فرق الدقة: v6.4 − المنافس (نقطة مئوية)؛ موجب لصالح v6.4')
ax.set_xlim(min(lo_p.min() * 1.25, -4), max(hi_p.max() * 1.35, 8))
fig.tight_layout(); fig.savefig(OUT / 'fig5_v64_pairwise_differences.png', dpi=DPI); plt.close(fig)
print('DONE 5 figures @300dpi')
for f in sorted(OUT.glob('fig*.png')):
    print(f.name, round(f.stat().st_size / 1024), 'KB')

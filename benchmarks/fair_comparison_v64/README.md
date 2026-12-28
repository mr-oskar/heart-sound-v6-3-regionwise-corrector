# مقارنة v6.4 العادلة — الطبقة A مقابل الخوارزميات الحديثة

نسخة محدّثة من المقارنة العادلة الموحّدة تستبدل النسخة الأصلية v6.3 بـ**v6.4 (الطبقة A المعتمدة)**، مع الحفاظ على البروتوكول نفسه حرفيًا (نفس التقسيم 700/300 والاستخراج المشترك ومستويات الضوضاء والمقاييس ومنع التسرب) وإضافة فواصل ثقة Bootstrap ورسوم أدقّ.

**النتيجة الأساسية:** v6.4 تتصدر بـ97.00% (متفوقة معنويًا على 1D-CNN بـ+5.67 نقطة، فاصل 95%: +2.33 إلى +9.33)، بحجم 1.34MB وزمن 33.7ms — ومتانة ضوضاء مطابقة للأصلية.

- التقرير الكامل: [`FAIR_COMPARISON_V64_REPORT_AR.md`](FAIR_COMPARISON_V64_REPORT_AR.md)
- الرسوم الخمسة (300dpi، عربية): `results/fig1_v64_ranking_ci.png` (ترتيب+ثقة)، `fig2_v64_factorial_heatmap.png` (عاملي)، `fig3_v64_noise_robustness.png` (ضوضاء)، `fig4_v64_size_vs_accuracy.png` (حجم×دقة)، `fig5_v64_pairwise_differences.png` (فروق زوجية)
- الجداول: `results/v64_test_results.csv`، `v64_pairwise_vs_v64.csv`، `v64_noise_robustness.csv`، `v64_summary.json`
- إعادة الإنتاج: `make_v64_comparison.py` ثم `make_v64_figures.py` (يحتاج `arabic-reshaper` و`python-bidi` وخط Noto Kufi Arabic)

المقارنة الأصلية السابقة محفوظة في `../fair_modern_comparison/` كمرجع تاريخي، ونموذج v6.4 في `../../tier_a_approved/`.

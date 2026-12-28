# تصنيف أصوات القلب — النسخة المعتمدة v6.3 (المصحّح الإشرافي الإقليمي)

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Version](https://img.shields.io/badge/version-v6.3%20regionwise%20corrector-2ea44f)](docs/v6_3_regionwise_corrector_report.md)
[![Internal accuracy](https://img.shields.io/badge/internal%20test%20accuracy-97.00%25-2ea44f)](results/v6_3_regionwise_corrector/v6_3_summary.json)
[![Dataset](https://img.shields.io/badge/dataset-1000%20WAV-6f42c1)](data/archives/)

مستودع مفتوح ومنظّم يضم **النسخة المعتمدة فقط v6.3** من مشروع استخراج وتصنيف أصوات القلب، منقولة من المستودع المصدر
[oskar-77/heart-sound-signal-extraction-adam-v2-research-docs](https://github.com/oskar-77/heart-sound-signal-extraction-adam-v2-research-docs)
بعد تنزيله وتشغيله والتحقق من إعادة إنتاج نتيجته. لا يحتوي هذا المستودع على النسخ التجريبية الأقدم (v4–v6.2 وv7) ولا على مجلدات المقارنة المؤقتة؛ أُبقيت فيه الملفات اللازمة لتشغيل v6.3 وفهمها وإعادة إنتاج نتائجها فقط.

> **تنبيه:** مشروع بحثي وتعليمي، وليس جهازًا طبيًا ولا يقدم تشخيصًا. النتيجة الداخلية (97%) مقاسة على تقسيم ثابت من بيانات Yaseen نفسها، بينما بلغ اختبار التعميم الخارجي على PhysioNet ‏43% فقط لـ Balanced Accuracy، لذلك لا تثبت النتيجة الداخلية تعميمًا سريريًا أو استقلالًا على مستوى المرضى.

## ما هي v6.3؟

تُصنّف v6.3 تسجيلات أصوات القلب إلى خمس فئات: `AS` و`MR` و`MS` و`MVP` و`N` (طبيعي). تبدأ من ملف WAV حقيقي، تنظّف الإشارة، تقصّ الصمت، تقدّر فترة الدورة القلبية، تستخرج حتى ثلاث دورات، وتعيد محاذاة كل دورة إلى 512 نقطة. ثم تُبنى قوالب (prototypes) لكل فئة من بيانات التدريب فقط، وتُقارن كل دورة بتلك القوالب داخل أربع مناطق زمنية — `S1` و`systole` و`S2` و`diastole` — باستخدام خمسة مقاييس: التشابه المتين، والتوافق مع المجال الكمي، والتشابه الشكلي، والاستمرارية، والتشابه الطيفي. تُضاف فروق الاستمرارية بين المناطق، ويتعلّم مصنّف إشرافي (Extra Trees في التشغيل المعتمد) أن يصحّح مناطق الالتباس بين الفئات. **لا تُستخدم خوارزمية Adam في v6.3.**

| القياس (تشغيل تحقق جديد في هذا المستودع) | النتيجة |
|---|---:|
| 5-fold CV على التدريب — Macro-F1 | **95.68% ± 0.94%** |
| اختبار Accuracy (300 تسجيل) | **97.00%** |
| اختبار Balanced Accuracy | **97.00%** |
| اختبار Macro-F1 | **96.99%** |
| Recall: AS / MR / MS / MVP / N | 100% / 93.33% / 96.67% / 95.00% / 100% |
| الأخطاء المتبقية على الاختبار | 9 من 300 (أكبرها `MR→MVP = 3`) |

أعاد تشغيل التحقق إنتاج النتيجة نفسها حرفيًا (نفس المصفوفة: `[[60,0,0,0,0],[1,56,0,3,0],[0,1,58,1,0],[1,1,1,57,0],[0,0,0,0,60]]`) في 394.7 ثانية وبذروة ذاكرة 560.7 MB على CPU من 6 أنوية، دون GPU. التفاصيل في [`results/v6_3_regionwise_corrector/v6_3_summary.json`](results/v6_3_regionwise_corrector/v6_3_summary.json).

## التشغيل

المتطلبات: Python 3.12+، وأداة `unrar` لاستخراج الأرشيفات (على Ubuntu: `sudo apt install unrar p7zip-full`).

```bash
git clone https://github.com/mr-oskar/heart-sound-v6-3-regionwise-corrector.git
cd heart-sound-v6-3-regionwise-corrector
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash scripts/extract_dataset.sh   # يستخرج 1000 ملف WAV إلى data/extracted/
python scripts/run_v6_3_regionwise_corrector.py
```

يُنتج التشغيل ملفات النتائج في `results/v6_3_regionwise_corrector/` (جودة الدورات، التحقق المتقاطع، مقارنة المصنفات على الاختبار، Recall لكل فئة، تنبؤات الفائز، وملخص JSON). يستغرق التشغيل الكامل نحو 6–7 دقائق على CPU حديث. لاستخدام بيانات في مسار آخر: `export HEART_SOUND_DATA_ROOT=/path/to/wav_root`.

## بنية المستودع

```text
scripts/
  run_v6_3_regionwise_corrector.py   # النسخة المعتمدة v6.3 (نقطة الدخول)
  run_v6_1_aligned_prototypes.py     # مكتبة مشتركة تستوردها v6.3 فقط (قراءة WAV، استخراج الدورات، بناء القوالب)
  run_v6_3_ablation.py               # دراسة الحذف (ablation) الداعمة لـ v6.3
  run_v63_noise_robustness.py        # متانة الضوضاء
  run_v63_external_physionet.py      # التقييم الخارجي على PhysioNet (يحتاج بيانات خارجية منفصلة)
  run_v63_segmentation_comparison.py # مقارنة التجزئة
  extract_dataset.sh                 # استخراج أرشيفات البيانات
notebooks/
  10_v6_3_regionwise_corrector_experiment.ipynb          # تجربة v6.3
  10_v6_3_regionwise_corrector_experiment_executed.ipynb # النسخة المنفذة بمخرجاتها
  v6_3_algorithm_slides_ar.ipynb                         # شرائح عربية لشرح الخوارزمية
  v6_3_algorithm_slides_ar_executed.ipynb                # النسخة المنفذة بمخرجاتها
docs/
  v6_3_regionwise_corrector_report.md  # تقرير النسخة المعتمدة
  v6_3_academic_research_report.md     # التقرير الأكاديمي الكامل
  v6_3_full_experiment_report.md       # تقرير التجربة الكامل
  v6_3_resource_profile.md             # ملف الموارد (الزمن والذاكرة)
  v6_3_ablation_report.md / v6_3_noise_robustness_report.md / v6_3_external_physionet_300_report.md
  v6_3_paper_figures/                  # صور الورقة العلمية (8 أشكال)
  research_ar/unified_arabic_research_paper.md  # البحث العربي الموحد في صفحة واحدة
  research_ar/figures/ , research_ar/tables/
results/
  v6_3_regionwise_corrector/   # نتائج التشغيل الرئيسي (أُعيد توليدها في التحقق)
  v6_3_ablation/ , v6_3_noise_robustness/ , v6_3_external_physionet/ , v6_3_segmentation_comparison/
data/archives/                 # أرشيفات الفئات الخمس الأصلية (AS, MR, MS, MVP, N) — 1000 ملف WAV عند الاستخراج
requirements.txt
```

### ما الذي استُبعد ولماذا؟

استُبعدت النسخ التاريخية والتجريبية (v4 وv5 وv6 وv6.1 كنسخة قائمة بذاتها وv6.2 وv7/v7.1 ودفاترها)، ومجلد `benchmarks/` الموازي، وأرشيف `Code.rar` الأصلي، لأن v6.3 المعتمدة لا تحتاجها. ملف `run_v6_1_aligned_prototypes.py` أُبقي فقط لأنه مكتبة دوال تستوردها سكربتات v6.3 مباشرة (`label`, `extract`, `build_models`, `feature`)، وليس لأنه نسخة معتمدة بذاته. البيانات المستخرجة (`data/extracted/`) وبيئة `.venv` لا تُرفع إلى Git وتُستخرج محليًا بالأمر أعلاه.

## البيانات والمصدر

البيانات من مشروع Yaseen الأصلي: 1,000 تسجيل WAV (200 لكل فئة) بمعدل 8 kHz، موزعة في خمسة أرشيفات RAR داخل `data/archives/`. المرجع: Yaseen, Son & Kwon, *Applied Sciences* 2018, 8(12), 2344 — [المستودع الأصلي](https://github.com/yaseen21khan/Classification-of-Heart-Sound-Signal-Using-Multiple-Features-) و[الورقة](https://www.mdpi.com/2076-3417/8/12/2344). يُرجى احترام شروط النشر وإعادة التوزيع الخاصة بالمصدر الأصلي قبل إعادة استخدام البيانات. المستودع المصدر لهذا العمل: [oskar-77/heart-sound-signal-extraction-adam-v2-research-docs](https://github.com/oskar-77/heart-sound-signal-extraction-adam-v2-research-docs) (دون ترخيص معلن؛ راجع المصدر قبل إعادة الاستخدام التجاري).

## مقارنة عادلة موحّدة مع الخوارزميات الحديثة

حُدّثت المقارنة العادلة إلى نسخة **v6.4** في وحدة `benchmarks/fair_comparison_v64/`، حيث تُقارن النسخة المعتمدة الجديدة v6.4 (الطبقة A) بالخوارزميات الحديثة والمرجعية تحت البروتوكول الموحّد نفسه حرفيًا (نفس التقسيم 700/300 والتنظيف الأولي ومستويات الضوضاء والمقاييس والتكلفة ومنع التسرب) وبتصميم عاملي (تمثيل × مصنف) يفصل أثر التمثيل عن أثر المصنف، وتشمل MFCC+DWT وRQA و1D-CNN و2D-CNN وBiGRU. النتيجة: **v6.4 تتصدر بـ97.00%** (متفوقة معنويًا على أقوى منافس حديث 1D-CNN بـ+5.67 نقطة، فاصل ثقة 95%: +2.33 إلى +9.33) بحجم 1.34MB فقط، بينما تبقى MFCC+DWT الأكثر متانة تحت ضوضاء قوية. تضم الوحدة خمسة رسوم بيانية دقيقة (ترتيب مع فواصل ثقة Bootstrap، خريطة عامليّة حرارية، منحنيات متانة الضوضاء، حجم مقابل دقة، وفروق زوجية). التفاصيل في [تقرير مقارنة v6.4](benchmarks/fair_comparison_v64/FAIR_COMPARISON_V64_REPORT_AR.md). المقارنة الأصلية السابقة محفوظة في `benchmarks/fair_modern_comparison/` كمرجع تاريخي.

## تكلفة الحافة: حجم النموذج وزمن الاستدلال (v6.3 مقابل 1D-CNN)

أُضيفت وحدة `benchmarks/edge_cost_comparison/` تقيس الحجم المسلسل الفعلي وزمن الاستدلال بنواة واحدة على نفس البروتوكول: v6.3 أدق (97.00%) لكن نموذجها 14.62MB وزمن مصنفها المفرد 38.60ms، مقابل 1D-CNN بحجم 0.39MB وزمن 1.87ms ودقة 91.33%. التفاصيل في [تقرير تكلفة الحافة](benchmarks/edge_cost_comparison/EDGE_COST_REPORT_AR.md).

## تحسين وقت وحجم v6.3 مع الحفاظ على فعاليتها

أُضيفت وحدة `benchmarks/v63_optimization/` تجرّب مدروسًا — على نفس البروتوكول — إصلاحات قابلة للدمج في نسخة نشر لاحقة دون المساس بالنواة المعتمدة: ارتباط FFT ذاتي متكافئ تمامًا مع الأصلي (الاستخراج 73→13ms)، تخزين سمات الدورة مرة واحدة، قوالب float32 (نصف الحجم بصفر خسارة)، وتصدير أشجار مدمج مضغوط (ET500 من 13.14MB إلى 0.80MB باتفاق 100% مع sklearn). التركيبة الحافظة للدقة تحقق 97.00% بحجم 1.54MB وزمن ~37ms/سجل. التفاصيل في [تقرير تحسين v6.3](benchmarks/v63_optimization/OPTIMIZATION_REPORT_AR.md).

## الطبقة A المعتمدة — نسخة النشر المحسّنة من v6.3

اعتُمدت **الطبقة A** رسميًا كنسخة نشر مستقلة من v6.3 في مجلد [`tier_a_approved/`](tier_a_approved/)، دون أي تعديل على النواة الأصلية. هي نفس الخوارزمية (نفس القوالب والسمات والمصنف ET500) بثلاثة تحسينات تنفيذية مثبتة التكافؤ العددي: ارتباط ذاتي عبر FFT، سمات دورة مخزّنة مرة واحدة، وقوالب float32 مع غابة مصدّرة مدمجة تُستدل بـNumPy فقط (بلا sklearn وقت التشغيل). النتيجة: **97.00%** دقة (مطابقة للأصلية حتى تحت الضوضاء عند 20/10/5/0 dB)، حجم **1.34MB** بدل 14.62MB، وزمن طرف-لطرف **33.7ms** بدل 138.9ms (خيط واحد). النموذج الجاهز `tier_a_approved/model/tier_a_model.npz` يعمل مباشرة بـ`predict_tier_a.py`، وإعادة التدريب بـ`train_tier_a.py`. التوثيق الكامل لمراحل الخوارزمية من WAV إلى القرار في [توثيق الطبقة A](tier_a_approved/TIER_A_DOCUMENTATION_AR.md).

## القراءة المقترحة

1. [البحث العربي الموحد](docs/research_ar/unified_arabic_research_paper.md) — المنهجية والمعادلات والنتائج والقيود في صفحة واحدة.
2. [تقرير v6.3 المعتمد](docs/v6_3_regionwise_corrector_report.md) — الإعداد المختار والأرقام الأساسية.
3. [دفتر شرائح الخوارزمية](notebooks/v6_3_algorithm_slides_ar_executed.ipynb) — شرح تفاعلي من WAV إلى القرار.

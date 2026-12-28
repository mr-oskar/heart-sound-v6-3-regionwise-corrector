# تكلفة الحافة: حجم النموذج وزمن الاستدلال — v6.3 مقابل 1D-CNN

وحدة مستقلة تقيس على نفس تقسيم 700/300 والاستخراج المشترك: حجم النموذج المسلسل فعليًا على القرص، وزمن الاستدلال (مصنف مفرد ودفعة ومن WAV إلى القرار) تحت محاكاة جهاز ضعيف بنواة واحدة، مع الدقة المرافقة.

- التقرير الكامل: [EDGE_COST_REPORT_AR.md](EDGE_COST_REPORT_AR.md)
- السكربت: `run_edge_cost.py`
- النتائج والقطع المقاسة والرسوم وسجل التشغيل: `results/`

```bash
# من جذر المستودع
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install PyWavelets
bash scripts/extract_dataset.sh
python benchmarks/edge_cost_comparison/run_edge_cost.py
```

> محاكاة بنواة واحدة على CPU خادم، وليست قياسًا على عتاد حافة فيزيائي؛ النسب بين النموذجين هي المؤشر القابل للنقل.

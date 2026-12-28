#!/usr/bin/env python3
"""
استدلال الطبقة A المعتمدة من سطر الأوامر (بلا sklearn).

أمثلة:
  python tier_a_approved/predict_tier_a.py recording.wav
  python tier_a_approved/predict_tier_a.py data/extracted --recursive
  python tier_a_approved/predict_tier_a.py recording.wav --json
"""
import argparse, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tier_a_lib import TierAModel, CLASSES


def main():
    ap = argparse.ArgumentParser(description='استدلال الطبقة A المعتمدة')
    ap.add_argument('inputs', nargs='+', help='ملف WAV أو مجلد')
    ap.add_argument('--model', default=str(HERE / 'model' / 'tier_a_model.npz'))
    ap.add_argument('--recursive', action='store_true', help='بحث متكرر داخل المجلدات')
    ap.add_argument('--json', action='store_true', help='إخراج JSON')
    args = ap.parse_args()

    model = TierAModel.load(args.model)
    files = []
    for inp in args.inputs:
        p = Path(inp)
        if p.is_dir():
            files += sorted(p.rglob('*.wav')) if args.recursive else sorted(p.glob('*.wav'))
        else:
            files.append(p)
    if not files:
        raise SystemExit('لا ملفات WAV مطابقة')

    rows = []
    for f in files:
        t0 = time.perf_counter()
        label, probs, info = model.predict_wav(f)
        ms = (time.perf_counter() - t0) * 1000
        row = {'file': str(f), 'predicted': label,
               'probs': {c: round(float(v), 4) for c, v in zip(CLASSES, probs)},
               'n_cycles': info['n_cycles'], 'bpm': round(info['bpm'], 1),
               'mean_quality': round(info['mean_quality'], 3),
               'status': info['status'], 'ms': round(ms, 1)}
        rows.append(row)
        if not args.json:
            top = max(row['probs'].items(), key=lambda kv: kv[1])
            print(f"{f.name}: {label} (ثقة {top[1]:.2f}) | دورات={row['n_cycles']} "
                  f"BPM={row['bpm']} جودة={row['mean_quality']} زمن={row['ms']}ms")
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()

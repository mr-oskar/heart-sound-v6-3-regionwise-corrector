#!/usr/bin/env python3
"""
الطبقة A المعتمدة (Tier A Approved) — مكتبة الاستدلال الكاملة.

هذه المكتبة تنفّذ خط أنابيب v6.3 كاملًا من ملف WAV إلى القرار، لكن بثلاث
تحسينات تنفيذية مُثبتة التكافؤ عدديًا مع النسخة الأصلية المعتمدة:
  1) ارتباط ذاتي عبر FFT بدل الارتباط المباشر O(N^2) في تقدير دورية القلب.
  2) تخزين سمات كل دورة مرة واحدة + ثوابت قوالب محسوبة مسبقًا (لا إعادة حساب 45×).
  3) قوالب مخزّنة بـfloat32 (الحساب بـfloat64) + غابة ExtraTrees مصدّرة كمصفوفات
     int32/float32 مدمجة يُتنقّل فيها بـNumPy فقط — لا حاجة إلى scikit-learn وقت الاستدلال.

الاستخدام:
  from tier_a_lib import TierAModel
  model = TierAModel.load('tier_a_approved/model/tier_a_model.npz')
  label, probs, info = model.predict_wav('recording.wav')
  # أو على مصفوفة عينات مباشرة:
  label, probs, info = model.predict_signal(fs, samples)

لا تعتمد هذه الوحدة على أي كود من scripts/ وقت التشغيل؛ فهي مكتفية ذاتيًا
(Numpy + Scipy فقط). التدريب يتم في train_tier_a.py ويستخدم النواة الأصلية
لبناء القوالب ثم يصدّر النموذج إلى NPZ.
"""
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, hilbert, find_peaks, resample

CLASSES = ['AS', 'MR', 'MS', 'MVP', 'N']
C2I = {c: i for i, c in enumerate(CLASSES)}
N_PTS = 512            # نقاط الدورة بعد المحاذاة
TARGET_CYCLES = 3      # أقصى عدد دورات يُحتفظ بها لكل تسجيل
TIGHT = 0.70           # معامل تضييق نطاقات القوالب (إعداد v6.3 المعتمد)
BOOST = 1.50           # مضاعف الاستمرارية في بناء السمات (إعداد v6.3 المعتمد)
REGIONS = ['S1', 'systole', 'S2', 'diastole']
METRICS = ['robust_probability', 'quantile_inside', 'shape', 'continuity', 'spectral']


# ----------------------------------------------------------------------------
# المرحلة 1: قراءة الإشارة والتنظيف الأولي
# ----------------------------------------------------------------------------
def read_wav(p):
    """قراءة WAV: توحيد القنوات، تطبيع بالذروة، إزالة الوسيط (DC)."""
    fs, x = wavfile.read(p)
    x = np.asarray(x)
    if x.ndim == 2:
        x = x.mean(1)
    x = x.astype(float)
    scale = float(max(abs(x.min()), abs(x.max()), 1.0))
    x = x / scale
    x = x - np.median(x)
    return int(fs), x


def fft_autocorr(z):
    """الارتباط الذاتي عبر FFT (نفس كمية np.correlate المباشرة، بتعقيد O(N log N))."""
    n = len(z)
    nfft = 1 << int(np.ceil(np.log2(max(2 * n, 2))))
    F = np.fft.rfft(z, nfft)
    return np.fft.irfft(F * np.conj(F), nfft)[:n]


# ----------------------------------------------------------------------------
# المرحلة 2: استخراج الدورات القلبية ومحاذاتها إلى 512 نقطة
# ----------------------------------------------------------------------------
def extract_cycles_from_signal(fs, raw):
    """
    من إشارة خام (بعد read_wav) إلى حتى 3 دورات مُحاذاة بطول 512.

    الخطوات: مرشح نطاقي Butterworth (20–1000Hz) -> غلاف Hilbert منعم بمتوسط
    متحرك 25ms -> قص الصمت بعتبة نشاط -> تقدير الدورية بالارتباط الذاتي FFT
    ضمن [0.30, 1.50] ثانية -> قمم طاقة كمراسي بدايات دورات -> داخل كل دورة
    أقوى قمتَي غلاف داخليتين كمعلمين -> تقسيم إلى 4 مناطق وإعادة معاينة كل
    منطقة بتوزيع ثابت (25%/35%/20%/20% من 512) -> حساب جودة الدورة.
    يعيد dict فيه cycles: قائمة (إشارة512, غلاف512, مشتق512)، quality، period_s، bpm.
    """
    hi = min(1000, fs * .45)
    lo = max(20, min(25, hi * .2))
    sos = butter(4, [lo / (fs / 2), hi / (fs / 2)], btype='bandpass', output='sos')
    filt = sosfiltfilt(sos, raw) if len(raw) > 50 else raw

    env = np.abs(hilbert(filt))
    win = max(3, int(.025 * fs))
    smooth = np.convolve(env, np.ones(win) / win, mode='same')

    active = smooth > max(np.percentile(smooth, 30) * .5, smooth.max() * .05)
    ids = np.where(active)[0]
    onset = int(ids[0]) if len(ids) else 0
    end = int(ids[-1] + 1) if len(ids) else len(raw)
    end = max(end, onset + fs // 2)
    x = filt[onset:end]
    e = smooth[onset:end]

    # تقدير الدورية: الارتباط الذاتي للغلاف عبر FFT (تكافؤ تام مع المباشر)
    z = e - e.mean()
    ac = fft_autocorr(z)
    lo_lag = max(1, int(.30 * fs))
    hi_lag = min(len(ac) - 1, int(1.50 * fs))
    lag = lo_lag + int(np.argmax(ac[lo_lag:hi_lag + 1])) if hi_lag > lo_lag else max(1, len(x) // 3)
    period = lag / fs

    peaks, _ = find_peaks(e, distance=max(1, int(.20 * fs)),
                          prominence=max(e.std() * .20, e.max() * .02))
    starts = []
    for q in peaks:
        if q + lag <= len(x) and (not starts or q - starts[-1] >= .55 * lag):
            starts.append(int(q))
    if not starts and len(x) >= lag:
        starts = list(range(0, max(1, len(x) - lag + 1), lag))

    cycles, qualities = [], []
    alloc = [round(N_PTS * .25), round(N_PTS * .35), round(N_PTS * .20),
             N_PTS - round(N_PTS * .25) - round(N_PTS * .35) - round(N_PTS * .20)]
    for s in starts[:max(TARGET_CYCLES, len(starts))]:
        b = min(len(x), s + lag)
        seg = x[s:b]
        en = e[s:b]
        if len(seg) < .65 * lag:
            continue
        seg = seg - np.median(seg)
        q95 = np.percentile(np.abs(seg), 95)
        seg = seg / (q95 + 1e-9)

        pp, _ = find_peaks(en, distance=max(1, int(.12 * fs)))
        pp = pp[(pp > 0) & (pp < len(en) - 1)]
        if len(pp) >= 2:
            pp = pp[np.argsort(en[pp])[-2:]]
            pp = np.sort(pp)
            a, b2 = int(pp[0]), int(pp[1])
            if not (0.12 * len(seg) < a < b2 < .88 * len(seg)):
                a, b2 = int(.25 * len(seg)), int(.60 * len(seg))
        else:
            a, b2 = int(.25 * len(seg)), int(.60 * len(seg))

        cuts = [0, a, b2, len(seg)]
        y = np.concatenate([
            resample(seg[u:v], n) if len(seg[u:v]) > 3 else np.zeros(n)
            for (u, v), n in zip(zip(cuts[:-1], cuts[1:]), alloc)])
        if len(y) != N_PTS:
            y = resample(y, N_PTS)
        y = y[:N_PTS]
        der = np.gradient(y)
        envelope = np.abs(hilbert(y))

        snr = float(np.mean(en) / (np.std(y) + 1e-9))
        complete = float(len(seg) / lag)
        anchor_conf = float(min(1, len(pp) / 2))
        quality = float(np.clip(.45 * min(1, complete) + .30 * anchor_conf +
                                .25 * np.clip(snr / 2, 0, 1), 0, 1))
        cycles.append((y, envelope, der))
        qualities.append(quality)

    if not cycles:
        return {'cycles': [], 'quality': [], 'period_s': period, 'bpm': 60 / period,
                'method': 'failed', 'n_peaks': len(peaks)}
    order = np.argsort(qualities)[::-1][:TARGET_CYCLES]
    order = np.sort(order)
    return {'cycles': [cycles[i] for i in order],
            'quality': [qualities[i] for i in order],
            'period_s': period, 'bpm': 60 / period,
            'method': 'autocorrFFT_landmark_piecewise', 'n_peaks': len(peaks)}


def extract_cycles(path):
    """غلاف ملف: قراءة WAV ثم استخراج الدورات."""
    fs, raw = read_wav(path)
    return extract_cycles_from_signal(fs, raw)


# ----------------------------------------------------------------------------
# المرحلة 3: سمات الدورة (مصفوفة 6×512)
# ----------------------------------------------------------------------------
def cycle_feature(cy):
    """
    من دورة (إشارة, غلاف, مشتق) إلى مصفوفة سمات 6×512:
    [الإشارة، الغلاف، المشتق، |المشتق|، مشتق الغلاف، المركز الطيفي الثابت].
    المركز الطيفي = متوسط التردد المرجح بالطيف، مكررًا على كامل الطول.
    """
    y, en, d = cy
    if len(y) != N_PTS:
        y = resample(y, N_PTS)
        en = np.abs(hilbert(y))
        d = np.gradient(y)
    f = np.fft.rfft(y)
    power = np.abs(f)
    spectral = float(np.sum(np.arange(len(power)) * power) / (np.sum(power) + 1e-9) / len(power))
    return np.array([y, en, d, np.abs(d), np.gradient(en), np.full(N_PTS, spectral)], float)


# ----------------------------------------------------------------------------
# المرحلة 4: التقييم الإقليمي مقابل القوالب (4 مناطق × 5 مقاييس)
# ----------------------------------------------------------------------------
def region_slices(n=N_PTS):
    return [(0, round(n * .25)), (round(n * .25), round(n * .60)),
            (round(n * .60), round(n * .80)), (round(n * .80), n)]


class _Prep:
    __slots__ = ('med', 'mad_inv', 'q05', 'q95', 'width_inv', 'slices',
                 'med0_diff', 'med0_diff_std', 'spectral_med')


def _prepare_proto_arrays(med, mad, q05, q95):
    """حساب ثوابت القالب مرة واحدة من مصفوفاته المخزّنة float32 (الحساب float64)."""
    p = _Prep()
    p.med = np.asarray(med, dtype=np.float64)
    p.q05 = np.asarray(q05, dtype=np.float64)
    p.q95 = np.asarray(q95, dtype=np.float64)
    mad64 = np.asarray(mad, dtype=np.float64)
    p.mad_inv = 1.0 / (1.4826 * mad64 + 1e-6)
    width = np.maximum(p.q95 - p.q05, .05)
    p.width_inv = 1.0 / (width + .02)
    p.slices = region_slices(p.med.shape[1])
    p.med0_diff, p.med0_diff_std = [], []
    for a, b in p.slices:
        dd = np.diff(p.med[0, a:b])
        p.med0_diff.append(dd)
        p.med0_diff_std.append(float(np.std(dd)))
    p.spectral_med = float(p.med[5, 0])
    return p


def _sim_regions(zs, spectral_z, p):
    """المقاييس الخمسة لكل منطقة: robust / inside / shape / continuity / spectral."""
    out = np.empty((4, 5))
    for ri, (a, b) in enumerate(p.slices):
        zz = zs[:, a:b]
        mm = p.med[:, a:b]
        rz = np.abs(zz - mm) * p.mad_inv[:, a:b]
        robust = float(np.mean(np.exp(-np.clip(rz, 0, 20))))
        outside = np.maximum(p.q05[:, a:b] - zz, 0) + np.maximum(zz - p.q95[:, a:b], 0)
        inside = float(np.mean(np.exp(-outside * p.width_inv[:, a:b])))
        shape = float(np.exp(-np.sqrt(np.mean((zz[0] - mm[0]) ** 2))))
        cont = float(np.mean(np.exp(-np.abs(np.diff(zz[0]) - p.med0_diff[ri]) /
                                     (p.med0_diff_std[ri] + .03))))
        spec = float(np.exp(-abs(spectral_z - p.spectral_med) * 20))
        out[ri] = [robust, inside, shape, cont, spec]
    return out


# ----------------------------------------------------------------------------
# المرحلة 5: المعايرة وبناء متجه الـ135 سمة
# ----------------------------------------------------------------------------
def make_features(z, continuity_boost=BOOST):
    """
    من درجات معايَرة (n × 5 فئات × 4 مناطق × 5 مقاييس) إلى متجه 135:
    الدرجات المسطحة (100) + هوامش الاستمرارية لكل فئة/منطقة (20)
    + فروق الاستمرارية بين المناطق المتتالية (15).
    مقياس الاستمرارية (index 3) يُضاعف بـcontinuity_boost قبل الاشتقاق.
    """
    z = np.array(z, dtype=float, copy=True)
    if z.ndim == 3:            # تسجيل واحد: class × region × metric
        z = z[None, ...]
    z[:, :, :, 3] *= continuity_boost
    cont = z[:, :, :, 3]
    others = np.delete(z, 3, axis=3).mean(axis=3)
    margin = cont - others
    temporal = np.diff(cont, axis=2).reshape(len(z), -1)
    return np.concatenate([z.reshape(len(z), -1), margin.reshape(len(z), -1), temporal], axis=1)


# ----------------------------------------------------------------------------
# المرحلة 6: متنبئ الأشجار المدمج (NumPy فقط)
# ----------------------------------------------------------------------------
def compact_predict_proba(exp, X):
    """تنقّل كل شجرة من الجذر إلى الورقة ومتوسط توزيعات الأوراق. X: (n,135) أو (135,)."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    cl, cr, feat, thr, val = exp['cl'], exp['cr'], exp['feat'], exp['thr'], exp['val']
    starts, ends, nc = exp['starts'], exp['ends'], int(exp['n_classes'])
    out = np.zeros((len(X), nc))
    for s in starts:
        for i in range(len(X)):
            node = 0
            while cl[s + node] != -1:
                node = cl[s + node] if X[i, feat[s + node]] <= thr[s + node] else cr[s + node]
            out[i] += val[s + node]
    return out / max(len(starts), 1)


# ----------------------------------------------------------------------------
# نموذج الطبقة A الكامل
# ----------------------------------------------------------------------------
class TierAModel:
    """
    حزمة نموذج الطبقة A: قوالب float32 + معايرة (mu, sd) + غابة مدمجة.
    يُحمَّل من NPZ واحد (tier_a_model.npz) ويستدل بلا sklearn.
    """

    def __init__(self, protos, mu, sd, trees, meta=None):
        # protos: dict class -> list من dict فيها med/mad/q05/q95 (float32)
        self.protos = protos
        self.mu = np.asarray(mu, dtype=float)
        self.sd = np.asarray(sd, dtype=float)
        self.trees = trees
        self.meta = meta or {}
        self._preps = {c: [_prepare_proto_arrays(m['med'], m['mad'], m['q05'], m['q95'])
                           for m in protos[c]] for c in CLASSES}

    # -- التحميل والحفظ -------------------------------------------------------
    @classmethod
    def load(cls, path):
        path = Path(path)
        with np.load(path, allow_pickle=False) as d:
            meta = {k: d[k].item() if d[k].shape == () else d[k] for k in d.files if k.startswith('meta_')}
            protos = {}
            for ci, c in enumerate(CLASSES):
                lst = []
                for j in range(int(d[f'proto_count_{ci}'])):
                    lst.append({k: d[f'{c}_{j}_{k}'] for k in ('med', 'mad', 'q05', 'q95')})
                protos[c] = lst
            mu, sd = d['mu'], d['sd']
            trees = {k: d[f'tree_{k}'] for k in ('cl', 'cr', 'feat', 'thr', 'val', 'starts', 'ends', 'n_classes')}
        return cls(protos, mu, sd, trees, meta)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {'mu': self.mu, 'sd': self.sd}
        for ci, c in enumerate(CLASSES):
            arrays[f'proto_count_{ci}'] = np.array(len(self.protos[c]))
            for j, m in enumerate(self.protos[c]):
                for k in ('med', 'mad', 'q05', 'q95'):
                    arrays[f'{c}_{j}_{k}'] = np.asarray(m[k], dtype=np.float32)
        for k, v in self.trees.items():
            arrays[f'tree_{k}'] = v
        for k, v in self.meta.items():
            try:
                arrays[f'meta_{k}'] = np.array(v)
            except Exception:
                arrays[f'meta_{k}'] = np.array(str(v))
        np.savez_compressed(path, **arrays)
        return path

    # -- مراحل الاستدلال -----------------------------------------------------
    def region_scores(self, cycles, quality):
        """درجات إقليمية (5 فئات × 4 مناطق × 5 مقاييس) لتسجيل واحد."""
        zs_list, specs = [], []
        for cy in cycles:
            z = cycle_feature(cy)
            specs.append(float(z[5, 0]))
            zs_list.append(z.astype(np.float64))
        w = np.asarray(quality, float)
        rows = []
        for c in CLASSES:
            proto_scores = []
            for p in self._preps[c]:
                ss = [_sim_regions(zs, sp, p) for zs, sp in zip(zs_list, specs)]
                proto_scores.append(np.average(ss, axis=0, weights=w) if ss else np.zeros((4, 5)))
            rows.append(np.max(proto_scores, axis=0) if proto_scores else np.zeros((4, 5)))
        return np.asarray(rows, float)

    def features_from_extraction(self, ext):
        """من ناتج الاستخراج إلى متجه الـ135 سمة (مع المعايرة)."""
        if not ext.get('cycles'):
            return None
        r = self.region_scores(ext['cycles'], ext['quality'])
        r_c = (r - self.mu) / self.sd
        return make_features(r_c, BOOST)[0]

    def predict_features(self, X):
        """من متجهات 135 إلى (تنبؤات، احتمالات)."""
        probs = compact_predict_proba(self.trees, X)
        return probs.argmax(axis=1), probs

    def predict_signal(self, fs, samples):
        """من عينات خام إلى (التسمية، الاحتمالات، معلومات تشخيصية)."""
        x = np.asarray(samples, dtype=float)
        if x.ndim == 2:
            x = x.mean(1)
        scale = float(max(abs(x.min()), abs(x.max()), 1.0))
        x = x / scale
        x = x - np.median(x)
        ext = extract_cycles_from_signal(int(fs), x)
        return self._predict_extraction(ext)

    def predict_wav(self, path):
        """من ملف WAV إلى (التسمية، الاحتمالات، معلومات تشخيصية)."""
        ext = extract_cycles(path)
        return self._predict_extraction(ext)

    def _predict_extraction(self, ext):
        info = {'n_cycles': len(ext.get('cycles', [])),
                'period_s': float(ext.get('period_s', 0.0)),
                'bpm': float(ext.get('bpm', 0.0)),
                'mean_quality': float(np.mean(ext['quality'])) if ext.get('quality') else 0.0,
                'method': ext.get('method', '')}
        X = self.features_from_extraction(ext)
        if X is None:
            return 'UNKNOWN', np.zeros(5), {**info, 'status': 'no_cycles_extracted'}
        pred, probs = self.predict_features(X[None, :])
        return CLASSES[int(pred[0])], probs[0], {**info, 'status': 'ok',
                                                  'region_scores_raw': None}

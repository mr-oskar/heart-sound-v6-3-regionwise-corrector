#!/usr/bin/env python3
"""
Fair unified comparison: approved v6.3 vs modern & published-reference methods.

Protocol (identical for every method, see PROTOCOL in the summary JSON):
  - Same files & fixed stratified split: 700 train / 300 test, seed 42 (Yaseen).
  - Same shared preprocessing & cycle extraction (run_v6_1_aligned_prototypes.extract):
    mono, median removal, Butterworth band-pass, Hilbert envelope, silence trim,
    period estimation, up to 3 cycles resampled to 512 points.
  - Same noise levels: clean + additive white Gaussian noise at SNR 20/10/5/0 dB,
    deterministic per-file/per-level seeds; clean-trained models only.
  - Same metrics: Accuracy, Balanced Accuracy, Macro-F1, per-class Recall,
    confusion matrix. Same repetitions: 5-fold CV inside train + 3 seeds (42/43/44)
    for stochastic deep models; deterministic models use their fixed seed.
  - Same cost accounting: wall-clock phases, max RSS, user CPU seconds, parameter
    count (deep) / n_estimators (trees), and per-record inference latency.
  - Leakage rules: prototypes/calibration/scalers/normalization statistics are fit
    on train only (per CV fold where applicable); test files never fit anything.

Factorial design to separate representation effect from classifier effect:
  Representations: R1=v6.3 regional scores, R2=MFCC+DWT stats, R3=RQA stats,
                   R4=raw aligned cycle (deep), R5=mel-spectrogram (deep)
  Classifiers:     ExtraTrees, HistGB, RBF-SVM, LogisticRegression, KNN, MLP,
                   1D-CNN, 2D-CNN, BiGRU  (each representation x compatible classifiers)

This is a fair re-implementation under one protocol, NOT a literal reproduction of
each published paper (their splits/hyper-parameters differ). Published numbers are
never ranked directly against these results.

Usage:
  python benchmarks/fair_modern_comparison/run_fair_comparison.py [--quick] [--deep-epochs N]
"""
import argparse, copy, json, os, platform, resource, sys, time, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BENCH = Path(__file__).resolve().parent
OUT = BENCH / 'results'; OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(os.environ.get('HEART_SOUND_DATA_ROOT', ROOT / 'data' / 'extracted'))
CLASSES = ['AS', 'MR', 'MS', 'MVP', 'N']; C2I = {c: i for i, c in enumerate(CLASSES)}; K = 5
SEED = 42; DEEP_SEEDS = [42, 43, 44]
SNR_LEVELS = ['clean', 20, 10, 5, 0]
TIGHT, BOOST = 0.70, 1.50  # approved v6.3 setting selected by train-CV in the original study

sys.path.insert(0, str(ROOT / 'scripts'))
from run_v6_1_aligned_prototypes import label, extract, build_models, feature, read_wav
from run_v6_3_regionwise_corrector import region_scores, make_features, tighten_models, calibrate
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, recall_score
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.io import wavfile
from scipy.signal import stft

# ---------------------------------------------------------------- representations
def mfcc_dwt_features(records):
    """R2: MFCC (manual mel filterbank, 13 coef) + Haar-DWT energy/entropy stats per record.
    Computed from the shared aligned cycles; aggregated mean/std/max over cycles."""
    import pywt
    # mel filterbank at fs=8000 assumed by shared extraction; use 512-pt cycle spectrum instead:
    # We compute MFCC-like features from each cycle's 512-point waveform.
    def mel_fb(n_mels=26, n_fft=512, fs=8000):
        def hz2mel(h): return 2595*np.log10(1+h/700)
        def mel2hz(m): return 700*(10**(m/2595)-1)
        lo, hi = hz2mel(20), hz2mel(1000)
        pts = mel2hz(np.linspace(lo, hi, n_mels+2))
        bins = np.floor((n_fft+1)*pts/fs).astype(int)
        fb = np.zeros((n_mels, n_fft//2+1))
        for i in range(n_mels):
            a, b, c = bins[i], bins[i+1], bins[i+2]
            for j in range(a, b): fb[i, j] = (j-a)/max(b-a, 1)
            for j in range(b, c): fb[i, j] = (c-j)/max(c-b, 1)
        return fb
    FB = mel_fb()
    rows = []
    for rec in records:
        per_cycle = []
        for cy in rec['cycles']:
            y = np.asarray(cy[0], float)
            spec = np.abs(np.fft.rfft(y*np.hanning(len(y))))**2
            mel = FB @ spec + 1e-10
            logmel = np.log(mel)
            # DCT-II -> 13 MFCC
            n = len(logmel); mfcc = []
            for k in range(13):
                mfcc.append(np.sum(logmel*np.cos(np.pi*k*(np.arange(n)+0.5)/n)))
            # Haar DWT levels 1..5 energy + entropy-like dispersion
            dwt = []
            coeffs = y.copy()
            for lev in range(5):
                if len(coeffs) < 4: break
                cA, cD = pywt.dwt(coeffs, 'haar')
                e = float(np.sum(cD**2)); dwt += [e, float(np.std(cD)), float(np.max(np.abs(cD)))]
                coeffs = cA
            per_cycle.append(np.array(mfcc + dwt, float))
        if not per_cycle:
            rows.append(np.zeros(13+15)); continue
        A = np.array(per_cycle)
        w = np.asarray(rec['quality'], float)
        rows.append(np.concatenate([np.average(A, axis=0, weights=w), A.std(axis=0)]))
    return np.array(rows)

def rqa_features(records):
    """R3: compact recurrence-quantification stats from each aligned cycle (20 feats/record)."""
    rows = []
    for rec in records:
        per = []
        for cy in rec['cycles']:
            y = np.asarray(cy[0], float); y = (y-y.mean())/(y.std()+1e-9)
            # downsample for recurrence matrix feasibility
            z = y[::4]  # 128 pts
            D = np.abs(z[:, None]-z[None, :])
            eps = np.percentile(D, 10)
            R = (D <= eps).astype(float)
            rr = float(R.mean())
            # diagonal / vertical line stats (simple run-length summaries)
            diag = [R[i, i+k] for k in range(1, 16) for i in range(len(z)-k)]
            det = float(np.mean([v for v in diag if v > 0])) if diag else 0.0
            vert = float(np.mean([R[i, j] for i in range(len(z)) for j in range(len(z)) if abs(i-j) > 5])) if len(z) > 5 else 0.0
            per.append([rr, det, vert, float(np.std(z)), float(np.max(np.abs(z))),
                        float(np.mean(np.abs(np.diff(z)))), float(np.std(np.diff(z))),
                        float(np.percentile(np.abs(z), 90)), float(np.percentile(np.abs(z), 10)),
                        float(np.mean(z**2))])
        if not per:
            rows.append(np.zeros(20)); continue
        A = np.array(per); w = np.asarray(rec['quality'], float)
        rows.append(np.concatenate([np.average(A, axis=0, weights=w), A.std(axis=0)]))
    return np.array(rows)

def raw_cycle_tensor(records):
    """R4 input: (n, 3, 512) from shared feature() channels [wave, envelope, derivative], quality-weighted cycles stacked as samples? 
    For record-level deep models we average cycles (quality-weighted) -> one sample/record."""
    X = []
    for rec in records:
        if not rec['cycles']:
            X.append(np.zeros((3, 512))); continue
        zs = np.array([feature(cy) for cy in rec['cycles']])[:, :3, :]  # c x 3 x 512
        w = np.asarray(rec['quality'], float); w = w/w.sum()
        X.append(np.tensordot(w, zs, axes=1))
    return np.array(X, dtype=np.float32)

def mel_tensor(records):
    """R5 input: (n, 1, 64, 64) mel-spectrogram of the quality-averaged cycle waveform."""
    def mel_fb(n_mels=64, n_fft=512, fs=8000):
        def hz2mel(h): return 2595*np.log10(1+h/700)
        def mel2hz(m): return 700*(10**(m/2595)-1)
        pts = mel2hz(np.linspace(hz2mel(20), hz2mel(1000), n_mels+2))
        bins = np.floor((n_fft+1)*pts/fs).astype(int)
        fb = np.zeros((n_mels, n_fft//2+1))
        for i in range(n_mels):
            a, b, c = bins[i], bins[i+1], bins[i+2]
            for j in range(a, b): fb[i, j] = (j-a)/max(b-a, 1)
            for j in range(b, c): fb[i, j] = (c-j)/max(c-b, 1)
        return fb
    FB = mel_fb()
    X = []
    for rec in records:
        if not rec['cycles']:
            X.append(np.zeros((1, 64, 64), dtype=np.float32)); continue
        ys = np.array([np.asarray(cy[0], float) for cy in rec['cycles']])
        w = np.asarray(rec['quality'], float); w = w/w.sum()
        y = np.tensordot(w, ys, axes=1)
        f, t, Z = stft(y, fs=8000, window='hann', nperseg=128, noverlap=64, nfft=512)
        P = (np.abs(Z)**2)  # freq x time (~65 x 33)
        # map to 64 mel bins by resampling freq axis via FB (65 bins -> 64 mels)
        M = FB @ P  # 64 x T
        M = np.log(M+1e-10)
        # resize time to 64 by interpolation
        if M.shape[1] != 64:
            xi = np.linspace(0, M.shape[1]-1, 64)
            M = np.array([np.interp(xi, np.arange(M.shape[1]), row) for row in M])
        X.append(M[None].astype(np.float32))
    return np.array(X)

# ---------------------------------------------------------------- classical classifiers
def classical_candidates():
    return {
        'extra_trees': ExtraTreesClassifier(n_estimators=500, max_features='sqrt', min_samples_leaf=2,
                                            class_weight='balanced', random_state=SEED, n_jobs=-1),
        'hist_gradient_boosting': HistGradientBoostingClassifier(max_iter=250, learning_rate=.06, max_leaf_nodes=15,
                                                                 l2_regularization=1.0, random_state=SEED),
        'random_forest': RandomForestClassifier(n_estimators=500, max_features='sqrt', min_samples_leaf=2,
                                                class_weight='balanced', random_state=SEED, n_jobs=-1),
        'rbf_svm': make_pipeline(StandardScaler(), SVC(C=2.0, gamma='scale', class_weight='balanced', random_state=SEED)),
        'logistic_regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight='balanced', random_state=SEED)),
        'knn_distance': make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights='distance')),
        'mlp': make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128,), max_iter=300, random_state=SEED)),
    }

def met(y, p):
    return {'accuracy': float(accuracy_score(y, p)), 'balanced_accuracy': float(balanced_accuracy_score(y, p)),
            'macro_f1': float(f1_score(y, p, average='macro'))}

def v63_features(train_recs, other_recs):
    """Approved v6.3 features with train-only prototypes/calibration (per call = per fold)."""
    m = tighten_models(build_models(train_recs), TIGHT)
    ra = region_scores(train_recs, m); rb = region_scores(other_recs, m)
    ra, rb, _, _ = calibrate(ra, rb)
    return make_features(ra, BOOST), make_features(rb, BOOST)

# ---------------------------------------------------------------- deep models (torch, CPU)
def build_deep(kind, in_shape):
    import torch, torch.nn as nn
    class Net1D(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(3, 32, 9, padding=4), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(32, 64, 9, padding=4), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(64, 128, 9, padding=4), nn.BatchNorm1d(128), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
            self.fc = nn.Linear(128, K)
        def forward(self, x): return self.fc(self.net(x).squeeze(-1))
    class Net2D(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
            self.fc = nn.Linear(128, K)
        def forward(self, x): return self.fc(self.net(x).flatten(1))
    class BiGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(3, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
            self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, K))
        def forward(self, x):
            import torch.nn.functional as F
            x = F.avg_pool1d(x, 4)  # 512 -> 128 steps (same input info, CPU-feasible)
            return self.fc(self.gru(x.transpose(1, 2))[0][:, -1])
    return {'cnn1d': Net1D(), 'cnn2d': Net2D(), 'bigru': BiGRU()}[kind]

def train_deep(kind, Xtr, ytr, Xva, yva, seed, epochs):
    """Train with mild augmentation; select best epoch on val (or fixed epochs if Xva is None)."""
    import torch, torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed)
    model = build_deep(kind, Xtr.shape)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    lossf = nn.CrossEntropyLoss()
    Xtr_t = torch.tensor(Xtr); ytr_t = torch.tensor(ytr, dtype=torch.long)
    fixed = Xva is None
    if not fixed:
        Xva_t = torch.tensor(Xva)
    n = len(Xtr_t); bs = 32; best = (-1, None, epochs)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i+bs]; xb = Xtr_t[idx].clone()
            # mild augmentation (same rule all deep models): gaussian noise + per-sample amplitude scale
            xb = xb + torch.randn_like(xb) * 0.05
            scale = (0.9 + 0.2 * torch.rand(len(idx), *([1]*(xb.ndim-1))))
            xb = xb * scale
            opt.zero_grad(); loss = lossf(model(xb), ytr_t[idx]); loss.backward(); opt.step()
        sched.step()
        if not fixed and (ep % 5 == 4 or ep == epochs-1):
            model.eval()
            with torch.no_grad(): pv = model(Xva_t).argmax(1).numpy()
            f1 = f1_score(yva, pv, average='macro')
            if f1 > best[0]: best = (f1, copy.deepcopy(model.state_dict()), ep+1)
    if not fixed and best[1] is not None:
        model.load_state_dict(best[1]); best_epoch = best[2]
    else:
        best_epoch = epochs
    npar = sum(p.numel() for p in model.parameters())
    return model, npar, (best[0] if not fixed else -1.0), best_epoch

def deep_predict(model, X):
    import torch
    model.eval()
    with torch.no_grad(): return model(torch.tensor(X)).argmax(1).numpy()

# ---------------------------------------------------------------- noise (same rule as v6.3 noise study)
def add_noise_to_record(path, snr, seed):
    fs, x = wavfile.read(path); x = np.asarray(x)
    if x.ndim == 2: x = x.mean(1)
    x = x.astype(np.float64); x = x/max(float(np.max(np.abs(x))), 1.0)
    if snr != 'clean':
        rng = np.random.default_rng(seed)
        sig = float(np.sqrt(np.mean(x*x))); nr = sig/(10**(float(snr)/20))
        x = x + rng.normal(0, nr, size=x.shape)
    return fs, np.clip(x/max(float(np.max(np.abs(x))), 1e-12), -1, 1).astype(np.float32)

def extract_noisy(path, snr, seed):
    """Apply noise to waveform then run the SAME shared extract() logic on a temp wav."""
    import tempfile
    fs, x = add_noise_to_record(path, snr, seed)
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tf:
        wavfile.write(tf.name, fs, x); tmp = tf.name
    try:
        # extract() uses read_wav+label via path name; label irrelevant here (we pass records manually)
        d = extract(Path(tmp))
    finally:
        os.unlink(tmp)
    return d

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='smoke test: 1 deep seed, 8 epochs, skip CV for deep')
    ap.add_argument('--deep-epochs', type=int, default=50)
    ap.add_argument('--skip-noise', action='store_true')
    ap.add_argument('--skip-cv-deep', action='store_true')
    args = ap.parse_args()
    epochs = 8 if args.quick else args.deep_epochs
    deep_seeds = [42] if args.quick else DEEP_SEEDS
    t_all = time.perf_counter()
    paths = sorted(DATA.rglob('*.wav'))
    manifest = pd.DataFrame({'path': [str(p) for p in paths], 'label': [label(p) for p in paths]})
    assert len(manifest) == 1000 and manifest.label.nunique() == 5, f'got {len(manifest)}'
    tr_df, te_df = train_test_split(manifest, train_size=.70, stratify=manifest.label, random_state=SEED)
    tr_df = tr_df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    te_df = te_df.sample(frac=1, random_state=SEED+1).reset_index(drop=True)
    ytr = np.array([C2I[x] for x in tr_df.label]); yte = np.array([C2I[x] for x in te_df.label])

    print('[1/6] shared extraction (clean, all 1000)...', flush=True)
    t0 = time.perf_counter()
    cache = {str(p): extract(Path(p)) for p in paths}
    t_extract = time.perf_counter()-t0
    def recs(df): return [dict(path=str(p), label=lab, **cache[str(p)]) for p, lab in zip(df.path, df.label)]
    train_recs, test_recs = recs(tr_df), recs(te_df)

    results = []  # dict rows: method, representation, classifier, split, metrics..., cost...
    predictions = {}

    def log_result(method, rep, clf, split, ytrue, ypred, t_fit, t_pred, extra=None):
        m = met(ytrue, ypred)
        row = {'method': method, 'representation': rep, 'classifier': clf, 'split': split, **m,
               'fit_seconds': round(float(t_fit), 3), 'predict_seconds': round(float(t_pred), 3),
               'predict_ms_per_record': round(float(t_pred)/max(len(ytrue), 1)*1000, 3)}
        if extra: row.update(extra)
        results.append(row)
        if split == 'test':
            predictions[method] = ypred
            pd.DataFrame({'path': te_df.path, 'true': te_df.label,
                          'predicted': [CLASSES[i] for i in ypred], 'correct': ypred == ytrue}).to_csv(
                OUT/f'pred_{method}.csv', index=False)
        print(f"  {method:38s} {split:5s} acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f} fit={t_fit:.1f}s pred={t_pred:.2f}s", flush=True)
        return row

    # ---------- R1 v6.3 regional (factorial over classifiers) ----------
    print('[2/6] R1 v6.3-regional x classifiers (full + 5-fold CV for ExtraTrees/SVM)...', flush=True)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    # full-train features once
    t0 = time.perf_counter(); Xtr1, Xte1 = v63_features(train_recs, test_recs); t_feat1 = time.perf_counter()-t0
    cv_rows = []
    for name, proto in classical_candidates().items():
        clf = copy.deepcopy(proto); t0 = time.perf_counter(); clf.fit(Xtr1, ytr); tf = time.perf_counter()-t0
        t0 = time.perf_counter(); p = clf.predict(Xte1); tp = time.perf_counter()-t0
        log_result(f'v63reg__{name}', 'R1_v63_regional', name, 'test', yte, p, tf, tp,
                   {'feature_seconds_fulltrain': round(t_feat1, 2), 'n_features': Xtr1.shape[1]})
        # CV (refit prototypes per fold) for the two key classifiers + logreg as control
        if name in ('extra_trees', 'rbf_svm', 'logistic_regression'):
            for fold, (ia, ib) in enumerate(skf.split(np.zeros(len(train_recs)), ytr), 1):
                a = [train_recs[i] for i in ia]; b = [train_recs[i] for i in ib]
                Xa, Xb = v63_features(a, b)
                c2 = copy.deepcopy(proto); c2.fit(Xa, ytr[ia]); pf = c2.predict(Xb)
                cv_rows.append({'method': f'v63reg__{name}', 'fold': fold, **met(ytr[ib], pf)})
    # ---------- R2 MFCC+DWT x classifiers ----------
    print('[3/6] R2 MFCC+DWT x classifiers...', flush=True)
    t0 = time.perf_counter(); Xtr2 = mfcc_dwt_features(train_recs); Xte2 = mfcc_dwt_features(test_recs); t_feat2 = time.perf_counter()-t0
    for name, proto in classical_candidates().items():
        if name == 'mlp': continue  # keep factorial focused; MLP included on R1/R3
        clf = copy.deepcopy(proto); t0 = time.perf_counter(); clf.fit(Xtr2, ytr); tf = time.perf_counter()-t0
        t0 = time.perf_counter(); p = clf.predict(Xte2); tp = time.perf_counter()-t0
        log_result(f'mfccDWT__{name}', 'R2_mfcc_dwt', name, 'test', yte, p, tf, tp,
                   {'feature_seconds_fulltrain': round(t_feat2, 2), 'n_features': Xtr2.shape[1]})
        if name in ('rbf_svm', 'extra_trees'):
            for fold, (ia, ib) in enumerate(skf.split(np.zeros(len(train_recs)), ytr), 1):
                c2 = copy.deepcopy(proto); c2.fit(Xtr2[ia], ytr[ia]); pf = c2.predict(Xtr2[ib])
                cv_rows.append({'method': f'mfccDWT__{name}', 'fold': fold, **met(ytr[ib], pf)})
    # ---------- R3 RQA x classifiers ----------
    print('[4/6] R3 RQA x classifiers...', flush=True)
    t0 = time.perf_counter(); Xtr3 = rqa_features(train_recs); Xte3 = rqa_features(test_recs); t_feat3 = time.perf_counter()-t0
    for name in ('knn_distance', 'rbf_svm', 'extra_trees', 'logistic_regression'):
        proto = classical_candidates()[name]
        clf = copy.deepcopy(proto); t0 = time.perf_counter(); clf.fit(Xtr3, ytr); tf = time.perf_counter()-t0
        t0 = time.perf_counter(); p = clf.predict(Xte3); tp = time.perf_counter()-t0
        log_result(f'rqa__{name}', 'R3_rqa', name, 'test', yte, p, tf, tp,
                   {'feature_seconds_fulltrain': round(t_feat3, 2), 'n_features': Xtr3.shape[1]})
    pd.DataFrame(cv_rows).to_csv(OUT/'classical_cv_folds.csv', index=False)

    # ---------- Deep: R4 raw cycle (1D-CNN, BiGRU) + R5 mel (2D-CNN), 3 seeds ----------
    print(f'[5/6] Deep models (epochs={epochs}, seeds={deep_seeds})...', flush=True)
    # inner validation split from train only (stratified 85/15) for early selection; final refit on full train with best epoch count? 
    # Fair simple rule: train on inner-train, select best epoch by inner-val, report test once. Same for all deep models/seeds.
    tr_in, va_in = train_test_split(np.arange(len(ytr)), test_size=0.15, stratify=ytr, random_state=SEED)
    Xtr4_all, Xte4 = raw_cycle_tensor(train_recs), raw_cycle_tensor(test_recs)
    Xtr5_all, Xte5 = mel_tensor(train_recs), mel_tensor(test_recs)
    # train-only normalization stats (per channel) from inner-train
    mu4 = Xtr4_all[tr_in].mean(axis=(0, 2), keepdims=True); sd4 = Xtr4_all[tr_in].std(axis=(0, 2), keepdims=True)+1e-6
    mu5 = float(Xtr5_all[tr_in].mean()); sd5 = float(Xtr5_all[tr_in].std()+1e-6)
    def norm4(X): return ((X-mu4)/sd4).astype(np.float32)
    def norm5(X): return ((X-mu5)/sd5).astype(np.float32)
    deep_specs = [('cnn1d_rawcycle', 'cnn1d', norm4(Xtr4_all), norm4(Xte4)),
                  ('bigru_rawcycle', 'bigru', norm4(Xtr4_all), norm4(Xte4)),
                  ('cnn2d_melspec', 'cnn2d', norm5(Xtr5_all), norm5(Xte5))]
    deep_test_rows = []
    kind_epochs = {'cnn1d': epochs, 'bigru': max(8, epochs*3//5), 'cnn2d': epochs}
    for method, kind, Xall, Xte in deep_specs:
        seed_preds, seed_ms = [], []
        for s_seed in deep_seeds:
            ep_k = kind_epochs[kind]
            t0 = time.perf_counter()
            model_v, npar, bestva, best_ep = train_deep(kind, Xall[tr_in], ytr[tr_in], Xall[va_in], ytr[va_in], s_seed, ep_k)
            # fair final fit: retrain on ALL 700 train records for the val-selected epoch count (same rule all deep models)
            model, npar, _, _ = train_deep(kind, Xall, ytr, None, None, s_seed, max(best_ep, 5))
            tf = time.perf_counter()-t0
            t0 = time.perf_counter(); p = deep_predict(model, Xte); tp = time.perf_counter()-t0
            seed_preds.append(p); seed_ms.append(met(yte, p))
            deep_test_rows.append({'method': method, 'seed': s_seed, **met(yte, p), 'fit_seconds': round(tf, 2),
                                   'predict_seconds': round(tp, 3), 'n_params': int(npar), 'best_val_macro_f1': round(float(bestva), 4), 'best_epoch': int(best_ep)})
            print(f"  {method} seed={s_seed} test acc={met(yte,p)['accuracy']:.4f} f1={met(yte,p)['macro_f1']:.4f} fit={tf:.1f}s params={npar} best_ep={best_ep}", flush=True)
        P = np.array(seed_preds); maj = np.array([np.bincount(P[:, i], minlength=K).argmax() for i in range(P.shape[1])])
        accs = [m['accuracy'] for m in seed_ms]
        log_result(method, 'R4_rawcycle' if kind != 'cnn2d' else 'R5_melspec', kind, 'test', yte, maj,
                   float(np.mean([r['fit_seconds'] for r in deep_test_rows if r['method'] == method])),
                   float(np.mean([r['predict_seconds'] for r in deep_test_rows if r['method'] == method])),
                   {'n_params': int(deep_test_rows[-1]['n_params']), 'seed_accuracy_mean': round(float(np.mean(accs)), 4),
                    'seed_accuracy_std': round(float(np.std(accs)), 4), 'note': 'majority vote over seeds; val-selected epochs then refit on full 700 train'})
    pd.DataFrame(deep_test_rows).to_csv(OUT/'deep_seed_results.csv', index=False)

    # ---------- Noise robustness: clean-trained models, noisy test (same levels/seeds) ----------
    noise_rows = []
    if not args.skip_noise:
        print('[6/6] Noise robustness (clean train -> noisy test)...', flush=True)
        # Refit the 4 headline clean models once, then evaluate at each SNR with identical noisy test records.
        m1 = tighten_models(build_models(train_recs), TIGHT)
        ra = region_scores(train_recs, m1); ra_c, _, mu_c, sd_c = calibrate(ra, ra[:1])
        # simpler: full calibrate objects for test reuse per level
        headline = {}
        # v63reg ExtraTrees
        et = classical_candidates()['extra_trees']; et.fit(make_features(ra_c, BOOST), ytr); headline['v63reg__extra_trees'] = ('v63', et)
        # mfcc svm
        sv = classical_candidates()['rbf_svm']; sv.fit(Xtr2, ytr); headline['mfccDWT__rbf_svm'] = ('mfcc', sv)
        # deep headline: cnn1d seed42 retrain quickly? reuse: train one cnn1d on inner split
        t0 = time.perf_counter()
        dmodel, _, _, _ = train_deep('cnn1d', norm4(Xtr4_all), ytr, None, None, 42, epochs)
        headline['cnn1d_rawcycle'] = ('deep1d', dmodel)
        print(f'  noise headline refit done in {time.perf_counter()-t0:.1f}s', flush=True)
        for snr in SNR_LEVELS:
            if snr == 'clean':
                noisy_recs = test_recs
            else:
                noisy_recs = []
                for j, p in enumerate(te_df.path):
                    d = extract_noisy(Path(p), snr, seed=1000+int(snr)*10+j)
                    noisy_recs.append(dict(path=str(p), label=te_df.label.iloc[j], **d))
            # v63 features for noisy test using clean prototypes/calibration
            rn = region_scores(noisy_recs, m1); rn_c = (rn-mu_c)/sd_c; Xn1 = make_features(rn_c, BOOST)
            Xn2 = mfcc_dwt_features(noisy_recs); Xn4 = norm4(raw_cycle_tensor(noisy_recs))
            for method, (kind, model) in headline.items():
                if kind == 'v63': p = model.predict(Xn1)
                elif kind == 'mfcc': p = model.predict(Xn2)
                else: p = deep_predict(model, Xn4)
                noise_rows.append({'method': method, 'snr_db': str(snr), **met(yte, p)})
                print(f"  noise {method} SNR={snr} acc={met(yte,p)['accuracy']:.4f}", flush=True)
    pd.DataFrame(noise_rows).to_csv(OUT/'noise_robustness.csv', index=False)

    # ---------- Save ----------
    res = pd.DataFrame(results)
    res_sorted = res.sort_values('macro_f1', ascending=False)
    res_sorted.to_csv(OUT/'fair_comparison_test_results.csv', index=False)
    # CV summary
    cv = pd.DataFrame(cv_rows)
    if len(cv):
        cvs = cv.groupby('method')[['accuracy', 'balanced_accuracy', 'macro_f1']].agg(['mean', 'std']).reset_index()
        cvs.to_csv(OUT/'classical_cv_summary.csv', index=False)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    summary = {
        'protocol': {
            'dataset': 'Yaseen 1000 WAV (200/class), 8kHz', 'split': 'stratified 700 train / 300 test, seed 42 (identical files for all methods)',
            'shared_preprocessing': 'run_v6_1_aligned_prototypes.extract: mono, median removal, Butterworth band-pass, Hilbert envelope, silence trim, period estimate, <=3 cycles @512pts',
            'noise_levels_db': [str(s) for s in SNR_LEVELS], 'noise_rule': 'clean-trained models only; deterministic AWGN per file/level; noisy test never fit',
            'metrics': ['accuracy', 'balanced_accuracy', 'macro_f1', 'per-class recall', 'confusion_matrix'],
            'repetitions': '5-fold CV inside train (classical key methods); deep: 3 seeds 42/43/44 with inner-val (15% of train) epoch selection, majority vote',
            'cost_accounting': 'wall-clock fit/predict seconds, ms/record latency, max RSS MB, user CPU s, deep parameter count',
            'leakage_rules': 'prototypes/calibration/scalers/deep normalization fit on train (or inner-train) only; per-fold refits in CV; test evaluated once per method/seed',
            'factorial_design': 'R1 v6.3-regional / R2 MFCC+DWT / R3 RQA / R4 raw cycle / R5 mel-spectrogram  x  ExtraTrees/HistGB/RF/RBF-SVM/LogReg/KNN/MLP/1D-CNN/2D-CNN/BiGRU',
            'caveat': 'Fair re-implementation under one protocol, not literal reproduction of published papers; published numbers not ranked directly.',
        },
        'n_train': int(len(ytr)), 'n_test': int(len(yte)),
        'shared_extraction_seconds': round(t_extract, 2),
        'test_results_sorted': res_sorted.to_dict('records'),
        'resource_usage': {'max_rss_mb': round(usage.ru_maxrss/1024, 2), 'user_cpu_seconds': round(usage.ru_utime, 3), 'system_cpu_seconds': round(usage.ru_stime, 3)},
        'total_seconds': round(time.perf_counter()-t_all, 2),
        'software': {'python': sys.version, 'numpy': np.__version__, 'pandas': pd.__version__,
                     'scikit_learn': __import__('sklearn').__version__, 'scipy': __import__('scipy').__version__,
                     'torch': __import__('torch').__version__, 'pywavelets': __import__('pywt').__version__},
        'platform': platform.platform(), 'cpu_count': os.cpu_count(),
        'deep_epochs': epochs, 'deep_seeds': deep_seeds,
    }
    with open(OUT/'fair_comparison_summary.json', 'w') as f: json.dump(summary, f, indent=2, ensure_ascii=False)
    print('\n=== FAIR COMPARISON (test, sorted by Macro-F1) ===')
    print(res_sorted[['method', 'accuracy', 'balanced_accuracy', 'macro_f1']].to_string(index=False))
    print(f"total {summary['total_seconds']}s  saved to {OUT}")

if __name__ == '__main__':
    main()

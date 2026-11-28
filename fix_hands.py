for fname in ['train_local.py', 'live_test.py']:
    with open(fname, 'r') as f:
        code = f.read()
    code = code.replace('return normalize_landmarks(pose, lh, rh)', 'combined = lh if np.any(lh) else rh\n    return normalize_landmarks(pose, combined, combined)')
    with open(fname, 'w') as f:
        f.write(code)
print("SAĞ/SOL ƏL FƏRQİ ARADAN QALDIRILDI!")

"""Algoritma aljabar matriks manual (tanpa numpy.linalg). Matriks = list of list."""
EPS = 1e-9

def perkalian_matriks_manual(A, B):
    if len(A[0]) != len(B):
        raise ValueError("Ukuran matriks tidak cocok")
    return [[sum(A[i][k] * B[k][j] for k in range(len(B)))
             for j in range(len(B[0]))] for i in range(len(A))]

def transpose_manual(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]

def tambah_matriks_manual(A, B):
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]

def kali_skalar_manual(c, A):
    return [[c * a for a in r] for r in A]

def determinan_2x2_manual(A):
    return A[0][0] * A[1][1] - A[0][1] * A[1][0]

def eliminasi_gauss_obe_manual(M, ncoef=2):
    """RREF dengan partial pivoting. Hasil: (matriks, langkah, kolom_pivot)."""
    M = [[float(x) for x in r] for r in M]
    langkah, pivot, r = [], [], 0
    def catat(teks):
        langkah.append((teks, [row[:] for row in M]))
    for c in range(ncoef):
        if r == len(M):
            break
        p = max(range(r, len(M)), key=lambda i: abs(M[i][c]))
        if abs(M[p][c]) < EPS:
            continue
        if p != r:
            M[r], M[p] = M[p], M[r]
            catat(f"Tukar B{r+1} ↔ B{p+1}")
        s = M[r][c]
        if abs(s - 1) > EPS:
            M[r] = [x / s for x in M[r]]
            catat(f"B{r+1} ← (1/{s:.4g}) B{r+1}")
        for i in range(len(M)):
            f = M[i][c]
            if i != r and abs(f) > EPS:
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
                catat(f"B{i+1} ← B{i+1} − ({f:.4g}) B{r+1}")
        pivot.append(c)
        r += 1
    return M, langkah, pivot

def selesaikan_spl(A, b):
    """Klasifikasi Ax = b. Hasil: (jenis, x_khusus, arah_bebas, langkah)."""
    R, langkah, pivot = eliminasi_gauss_obe_manual([A[0] + [b[0]], A[1] + [b[1]]])
    rank = len(pivot)
    if any(abs(R[i][2]) > 1e-8 for i in range(rank, 2)):
        return "tidak ada", None, None, langkah
    x = [0.0, 0.0]
    for i, c in enumerate(pivot):
        x[c] = R[i][2]
    if rank == 2:
        return "tunggal", x, None, langkah
    if rank == 0:
        return "tak hingga", x, "semua", langkah
    bebas = 1 - pivot[0]
    v = [0.0, 0.0]
    v[bebas], v[pivot[0]] = 1.0, -R[0][bebas]
    return "tak hingga", x, v, langkah

def eigen_2x2_manual(A):
    """Akar λ² − tr(A)λ + det(A) = 0. Hasil: (diskriminan, [(λ, v), ...])."""
    (a, b), (c, d) = A
    tr, det = a + d, determinan_2x2_manual(A)
    D = tr * tr - 4 * det
    if D < -EPS:
        return D, []
    akar = max(D, 0) ** 0.5
    nilai = [tr / 2] if akar < 1e-6 else [(tr + akar) / 2, (tr - akar) / 2]
    hasil = []
    for l in nilai:
        if abs(a - l) + abs(b) > 1e-6:
            hasil.append((l, [-b, a - l]))
        elif abs(c) + abs(d - l) > 1e-6:
            hasil.append((l, [d - l, -c]))
        else:  # A = λI: semua vektor adalah vektor eigen
            hasil += [(l, [1.0, 0.0]), (l, [0.0, 1.0])]
    return D, [(l, [x / (v[0]**2 + v[1]**2) ** 0.5 for x in v]) for l, v in hasil]

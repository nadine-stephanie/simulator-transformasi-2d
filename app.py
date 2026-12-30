import math
import matplotlib.pyplot as plt
import streamlit as st
from operasi_matriks import *

st.set_page_config("Lab Transformasi 2D", "📐", layout="wide")

BANGUN = {
    "Huruf F": [(0,0),(0,4),(3,4),(3,3),(1,3),(1,2.5),(2,2.5),(2,1.5),(1,1.5),(1,0)],
    "Huruf L": [(0,0),(0,4),(1,4),(1,1),(3,1),(3,0)],
    "Segitiga": [(0,0),(3,0),(0,2)],
    "Persegi": [(0,0),(2,0),(2,2),(0,2)],
}

def latex_m(M):
    isi = r" \\ ".join(" & ".join(f"{round(x,3)+0:g}" for x in r) for r in M)
    return r"\begin{bmatrix}" + isi + r"\end{bmatrix}"

def reset():
    st.session_state.clear()

with st.sidebar:
    st.header("Atur simulasi")
    bentuk = st.selectbox("Bangun datar", list(BANGUN) + ["Titik kustom"], key="bentuk")
    if bentuk == "Titik kustom":
        teks = st.text_area("Satu titik per baris (x,y)", "0,0\n3,1\n1,3", key="teks")
        try:
            titik = [tuple(float(v) for v in baris.split(",")) for baris in teks.split("\n") if baris.strip()]
            assert len(titik) >= 2 and all(len(t) == 2 and all(math.isfinite(v) for v in t) for t in titik)
        except (ValueError, AssertionError):
            st.error("Isi minimal 2 titik dengan format x,y. Desimal memakai titik, mis. 1.5,2")
            st.stop()
    else:
        titik = BANGUN[bentuk]

    jenis = st.selectbox("Transformasi", ["Rotasi", "Refleksi", "Scaling", "Shear", "Matriks bebas"], key="jenis")
    if jenis == "Rotasi":
        t = math.radians(st.slider("Sudut (derajat, berlawanan jarum jam)", -180, 180, 90, key="sudut"))
        A = [[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]
    elif jenis == "Refleksi":
        A = {"Sumbu x": [[1,0],[0,-1]], "Sumbu y": [[-1,0],[0,1]],
             "Garis y = x": [[0,1],[1,0]], "Garis y = −x": [[0,-1],[-1,0]]}[
             st.radio("Cermin", ["Sumbu x", "Sumbu y", "Garis y = x", "Garis y = −x"], key="cermin")]
    elif jenis == "Scaling":
        A = [[st.slider("Skala x", -3.0, 3.0, 2.0, 0.25, key="sx"), 0],
             [0, st.slider("Skala y", -3.0, 3.0, 1.0, 0.25, key="sy")]]
    elif jenis == "Shear":
        A = [[1, st.slider("Geser x (kx)", -3.0, 3.0, 1.0, 0.25, key="kx")],
             [st.slider("Geser y (ky)", -3.0, 3.0, 0.0, 0.25, key="ky"), 1]]
    else:
        kol = st.columns(2)
        A = [[kol[j].number_input(f"a{i+1}{j+1}", -100.0, 100.0, float(v), 0.5, key=f"a{i}{j}")
              for j, v in enumerate(r)] for i, r in enumerate([[2, 1], [1, 2]])]
    A = [[0.0 if abs(x) < 1e-12 else float(x) for x in r] for r in A]

    s = st.slider("Animasi manual: 0 = asal, 1 = hasil", 0.0, 1.0, 1.0, 0.05, key="s")
    vertikal = st.toggle("Tata letak vertikal (untuk Shorts)", key="vertikal")
    st.button("Reset semua", on_click=reset, width="stretch")

I = [[1.0, 0.0], [0.0, 1.0]]
# M(s) = (1-s)I + sA
M = tambah_matriks_manual(kali_skalar_manual(1 - s, I), kali_skalar_manual(s, A))
P = transpose_manual([list(t) for t in titik])          # matriks 2 x n
Q = perkalian_matriks_manual(M, P)
det = determinan_2x2_manual(M)
E = transpose_manual(M)                                 # baris = Ae1, Ae2

def batas(*kumpulan):
    return 1.15 * max([1.5] + [abs(v) for k in kumpulan for r in k for v in r])

def bidang(judul, L):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set(xlim=(-L, L), ylim=(-L, L), aspect="equal", title=judul)
    ax.grid(color="#dbe4f0")
    ax.axhline(0, color="#17233c", lw=1)
    ax.axvline(0, color="#17233c", lw=1)
    return fig, ax

def bangun(ax, K, warna, gaya="-"):
    ax.fill(K[0], K[1], color=warna, alpha=.18)
    ax.plot(K[0] + K[0][:1], K[1] + K[1][:1], gaya, color=warna, marker="o", ms=4)

def panah(ax, v, warna, nama):
    ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=warna, lw=2.5))
    ax.text(v[0], v[1], nama, color=warna, fontsize=12, weight="bold")

def tampil(fig, tempat=st):
    tempat.pyplot(fig)
    plt.close(fig)

st.title("📐 Lab Transformasi 2D")
st.write("Pilih bangun dan transformasi di panel samping, lalu amati apa yang dilakukan matriks pada bidang.")
utama, obe, spl, eig = st.tabs(["Simulasi", "OBE dan rank", "SPL (cari titik asal)", "Eigen"])

with utama:
    k = st.columns(3)
    k[0].metric("Determinan", f"{round(det,3)+0:g}")
    k[1].metric("Faktor skala luas", f"{abs(det):.3g}×")
    orientasi = "Kolaps" if abs(det) < EPS else ("Terbalik (cermin)" if det < 0 else "Tetap")
    k[2].metric("Orientasi", orientasi)
    L = batas(P, Q, M)
    kol = [st.container(), st.container()] if vertikal else st.columns(2)
    for tempat, judul, K, basis, nama, warna in [
            (kol[0], "Sebelum", P, I, ("e1", "e2"), "#64748b"),
            (kol[1], "Sesudah", Q, E, ("Ae1", "Ae2"), "#2448d8")]:
        fig, ax = bidang(judul, L)
        bangun(ax, K, warna)
        panah(ax, basis[0], "#e4572e", nama[0])
        panah(ax, basis[1], "#0f9d8a", nama[1])
        tampil(fig, tempat)
    st.latex(f"P' = MP,\\quad M = {latex_m(M)},\\quad \\det M = ad-bc = {det:.3g}")
    with st.expander("Matriks koordinat dan hitungan titik pertama"):
        st.latex("P = " + latex_m(P))
        st.latex("P' = " + latex_m(Q))
        x, y = P[0][0], P[1][0]
        for i, n in enumerate(("x'", "y'")):
            st.latex(f"{n} = ({M[i][0]:.3g})({x:g}) + ({M[i][1]:.3g})({y:g}) = {Q[i][0]:.3g}")
        st.latex(f"M^T = {latex_m(E)},\\quad \\det M^T = {determinan_2x2_manual(E):.3g}")
    st.subheader("Kombinasi linier, span, dan kebebasan linier")
    c = st.columns(2)
    c1 = c[0].slider("c1", -3.0, 3.0, 1.0, 0.5, key="c1")
    c2 = c[1].slider("c2", -3.0, 3.0, 1.0, 0.5, key="c2")
    w = tambah_matriks_manual(kali_skalar_manual(c1, [E[0]]), kali_skalar_manual(c2, [E[1]]))[0]
    st.latex(f"c_1 Ae_1 + c_2 Ae_2 = ({w[0]:.3g},\\ {w[1]:.3g})")
    rank = len(eliminasi_gauss_obe_manual(M)[2])
    st.info(["Kedua vektor nol. Span hanya titik asal.",
             "Ae1 dan Ae2 bergantung linier. Span berupa garis.",
             "Ae1 dan Ae2 bebas linier. Span adalah seluruh bidang R²."][rank])

with obe:
    R, langkah, pivot = eliminasi_gauss_obe_manual(A)
    st.latex("A = " + latex_m(A))
    for n, (teks, isi) in enumerate(langkah, 1):
        st.write(f"**Langkah {n}:** {teks}")
        st.latex(latex_m(isi))
    if not langkah:
        st.write("A sudah berbentuk eselon baris tereduksi.")
    st.success(f"RREF diperoleh. Rank(A) = {len(pivot)}")

with spl:
    st.write("Diketahui titik hasil **b**. Cari titik asal **x** dari Ax = b.")
    c = st.columns(2)
    b = [c[0].number_input("b1", value=2.0, key="b1"), c[1].number_input("b2", value=3.0, key="b2")]
    jenis_solusi, x, v, langkah = selesaikan_spl(A, b)
    st.latex(latex_m(A) + r"\begin{bmatrix}x\\y\end{bmatrix} = " + latex_m([[b[0]], [b[1]]]))
    if jenis_solusi == "tunggal":
        cek = perkalian_matriks_manual(A, [[x[0]], [x[1]]])
        st.success(f"Solusi tunggal: x = ({x[0]:.4g}, {x[1]:.4g}). Cek Ax = ({cek[0][0]:.4g}, {cek[1][0]:.4g})")
    elif jenis_solusi == "tidak ada":
        st.error("Tidak ada solusi: b berada di luar span kolom A.")
    elif v == "semua":
        st.warning("Solusi tak hingga: setiap titik (x, y) dipetakan ke (0, 0).")
    else:
        st.warning(f"Solusi tak hingga: x = ({x[0]:.3g}, {x[1]:.3g}) + t({v[0]:.3g}, {v[1]:.3g})")
    with st.expander("Langkah OBE pada matriks augmented"):
        for teks, isi in langkah:
            st.write(teks)
            st.latex(latex_m(isi))

with eig:
    D, pasangan = eigen_2x2_manual(A)
    tr, dA = A[0][0] + A[1][1], determinan_2x2_manual(A)
    st.latex(f"\\lambda^2 - ({tr:.3g})\\lambda + ({dA:.3g}) = 0,\\quad D = {D:.3g}")
    if not pasangan:
        st.warning("D < 0: nilai eigen kompleks, tidak ada arah real yang tetap (contoh: rotasi 90°).")
    else:
        hasil = [perkalian_matriks_manual(A, [[v[0]], [v[1]]]) for _, v in pasangan]
        fig, ax = bidang("v dan Av segaris", batas(*hasil, [v for _, v in pasangan]))
        for i, ((l, v), Av) in enumerate(zip(pasangan, hasil)):
            Av = [Av[0][0], Av[1][0]]
            warna = ["#e4572e", "#0f9d8a"][i]
            ax.axline((0, 0), (v[0], v[1]), color=warna, ls=":", lw=1)
            panah(ax, Av, warna, f"Av{i+1}")
            panah(ax, v, "#17233c", f"v{i+1}")
            res = max(abs(Av[0] - l * v[0]), abs(Av[1] - l * v[1]))
            st.write(f"λ{i+1} = {l:.4g}, v{i+1} = ({v[0]:.3f}, {v[1]:.3f}), residual |Av − λv| = {res:.1e}")
        tampil(fig, st.columns([1, 2, 1])[1])

"""SIGAP-WO: Sistem Penjadwalan Rigless Workover Berbasis Peluang Gangguan."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # cegah XGBoost berebut CPU di Streamlit Cloud
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import sigap_core as K

st.set_page_config(page_title="SIGAP-WO", page_icon="🛢️", layout="wide")

BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
WARNA = {"Konvensional": "#8e44ad", "P50": "#e8a33d", "Probabilistik": "#1f6f8b", "Oracle": "#c0392b"}
NAMA_FITUR = {"lag1": "UPDT 1 bulan lalu", "lag2": "UPDT 2 bulan lalu", "roll3_mean": "Rata-rata UPDT 3 bln",
              "roll3_max": "Maks UPDT 3 bln", "trip_roll3": "Jumlah trip 3 bln", "issue_ratio": "Rasio isu berulang",
              "h_max": "Umur terlama sejak overhaul", "h_w": "Umur tertimbang sejak overhaul",
              "PDT": "PDT rencana", "dry": "Musim kemarau"}


# =====================================================================
# PERHITUNGAN (di-cache supaya model tidak dilatih ulang tiap klik)
# =====================================================================
@st.cache_data(show_spinner=False)
def forecast_2026(seed):
    df = K.feats(K.generate(seed)); n = int(df.UPDT.notna().sum()); o = n - 12
    tr = df[df.t < o].dropna(subset=K.F + ["UPDT"])
    ms = {a: K.fit(tr, a) for a in (.1, .5, .9)}
    off = K.cqr_offset(tr)
    P, P_raw = K.forecast(df, ms, o, off), K.forecast(df, ms, o, 0.0)
    te = df[(df.t >= o) & (df.t < n)]
    hist = df[df.t < o]
    imp = pd.Series(ms[.5].get_booster().get_score(importance_type="gain")).reindex(K.F).fillna(0)
    return dict(df=df, o=o, n=n, n_train=len(tr), off=off, P=P, P_raw=P_raw,
                y=te.UPDT.values, days=te.days.values, Q=te.Qpot.values, pdt=te.PDT.values,
                months=te.month.values, U=float(hist.UPDT.quantile(0.75)),
                thr=float(3 * hist.PDT.median()), naive=float(tr.UPDT.tail(12).mean()), imp=imp)


@st.cache_data(show_spinner=False)
def forecast_2027(seed):
    f = forecast_2026(seed); df, n = f["df"], f["n"]
    hist_all = df[df.t < n]
    allh = hist_all.dropna(subset=K.F + ["UPDT"])
    ms = {a: K.fit(allh, a) for a in (.1, .5, .9)}
    P = K.forecast(df, ms, n, K.cqr_offset(allh))
    fu = df[df.t >= n]
    return dict(P=P, U=float(hist_all.UPDT.quantile(0.75)), thr=float(3 * hist_all.PDT.median()),
                days=fu.days.values, Q=fu.Qpot.values, pdt=fu.PDT.values)


def schedules_2026(seed, beta, cap_n, cap_oh):
    f = forecast_2026(seed); c = K.candidates()
    p50 = f["P"][:, 1]; y, days, Q, pdt, U = f["y"], f["days"], f["Q"], f["pdt"], f["U"]
    pi, pi50, pit = K.exceed(U, f["P"]), (p50 > U) * 1.0, (y > U) * 1.0
    Ap, At = 1 - (pdt + p50) / (Q * days), 1 - (pdt + y) / (Q * days)
    cap = np.where(pdt > f["thr"], cap_oh, cap_n)
    Vt = K.value(c, pit, At, days, beta)
    X = {"Konvensional": K.even(c, 12),
         "P50": K.ilp(K.value(c, pi50, Ap, days, beta), cap)[0],
         "Probabilistik": K.ilp(K.value(c, pi, Ap, days, beta), cap)[0],
         "Oracle": K.ilp(Vt, cap)[0]}
    prof = {k: K.profile(x, c, pit, At, days, Q, pdt, y, beta) for k, x in X.items()}
    return dict(c=c, pi=pi, pi50=pi50, pit=pit, cap=cap, X=X, Vt=Vt, prof=prof,
                Z={k: float((x * Vt).sum()) for k, x in X.items()},
                base_prof=(Q * days - pdt - y) / days)


@st.cache_data(show_spinner=False)
def robustness(n_real, betas, cap_n, cap_oh):
    rows, bar = [], st.progress(0.0, text="Menjalankan uji ketahanan...")
    for i, s in enumerate(range(1, n_real + 1)):
        f = forecast_2026(s)
        y, U = f["y"], f["U"]; pi, pi50, pit = K.exceed(U, f["P"]), (f["P"][:, 1] > U) * 1.0, (y > U) * 1.0
        r = {"seed": s, "brier_prob": np.mean((pi - pit) ** 2), "brier_p50": np.mean((pi50 - pit) ** 2)}
        for b in betas:
            for k, v in schedules_2026(s, b, cap_n, cap_oh)["Z"].items():
                r[f"{k}_{b}"] = v
        rows.append(r); bar.progress((i + 1) / n_real, text=f"Realisasi {i + 1}/{n_real}")
    bar.empty()
    return pd.DataFrame(rows)


def plan_2027(seed, beta, cap_n, cap_oh):
    f = forecast_2027(seed); c = K.candidates()
    P, U, days, pdt = f["P"], f["U"], f["days"], f["pdt"]
    q10, q50, q90 = P.T
    pi = K.exceed(U, P); A = 1 - (pdt + q50) / (f["Q"] * days)
    cap = np.where(pdt > f["thr"], cap_oh, cap_n); is_oh = pdt > f["thr"]
    V = K.value(c, pi, A, days, beta)
    X, _, z = K.ilp(V, cap); Xr, du, zr = K.ilp(V, cap, relax=True)
    tab = pd.DataFrame({
        "Bulan": BULAN, "PDT (MMscf)": pdt.round(2), "P10": q10.round(1), "P50": q50.round(1), "P90": q90.round(1),
        "π": pi.round(2),
        "Penanda": np.where(is_oh, "PDT-dominated", np.where(q50 > U, "Risiko Tinggi",
                            np.where(q90 > U, "Waspada Spike", "Aman"))),
        "Kategori": np.where(pi >= .5, "Hold/Reduce WO",
                             np.where((pi >= .25) | is_oh, "Normal/Selective WO", "Boost WO")),
        "Kapasitas": cap, "Pekerjaan": X.sum(0), "Shadow price (MMscf/slot)": np.maximum(du, 0).round(2)})
    per_job = pd.DataFrame({"Pekerjaan": c.job, "Jenis": c.type, "Uplift (MMscfd)": c.u,
                            "Bulan 2027": [BULAN[m] for m in X.argmax(1)]})
    integral = np.allclose(Xr, Xr.round()) and abs(z - zr) < 1e-3
    return tab, per_job, U, integral


# =====================================================================
# SIDEBAR
# =====================================================================
with st.sidebar:
    st.markdown("## 🛢️ SIGAP-WO")
    st.caption("Sistem Penjadwalan Rigless Workover Berbasis Peluang Gangguan")
    st.divider()
    seed = st.number_input("Seed data sintetis", 1, 999, 42, help="42 = realisasi yang dipakai di paper")
    beta = st.slider("β: kerentanan uplift terhadap gangguan", 0.0, 1.0, 0.7, 0.05,
                     help="0 = gangguan tidak merusak uplift, 1 = uplift hilang penuh di bulan gangguan berat")
    cap_n = st.slider("Kapasitas pekerjaan per bulan", 2, 10, 6)
    cap_oh = st.slider("Kapasitas di bulan overhaul", 0, 10, 3)
    if (seed, beta, cap_n, cap_oh) == (42, 0.7, 6, 3):
        st.success("Parameter sama dengan paper", icon="✅")
    else:
        st.info("Parameter berbeda dari paper", icon="🔧")
    st.divider()
    st.caption("UAS TM4032 Optimasi Operasi Migas · Kelompok 3 · Teknik Perminyakan ITB")

if 24 > cap_n * 9 + cap_oh * 3:
    st.error("Kapasitas total terlalu kecil untuk menampung 24 pekerjaan. Naikkan kapasitas.")
    st.stop()

with st.spinner("Melatih Quantile XGBoost dan menyusun jadwal..."):
    f = forecast_2026(seed)
    S = schedules_2026(seed, beta, cap_n, cap_oh)
p10, p50, p90 = f["P"].T
y, days = f["y"], f["days"]

# =====================================================================
# HEADER
# =====================================================================
st.title("SIGAP-WO")
st.markdown("**Penjadwalan rigless workover berbasis prediksi probabilistik Lost Production Opportunity** "
            "— Quantile XGBoost + Conformal Prediction (CQR) + Integer Linear Programming. "
            "Studi kasus: data sintetis Lapangan X (3 kompresor, 24 kandidat pekerjaan).")

qavg = {k: float(np.sum(p * days) / days.sum()) for k, p in S["prof"].items()}
base_q = float(np.sum(S["base_prof"] * days) / days.sum())
smape = K.smape(y, p50); cover = 100 * np.mean((y >= p10) & (y <= p90))
c1, c2, c3, c4 = st.columns(4)
c1.metric("Produksi rata-rata 2026 (Probabilistik)", f"{qavg['Probabilistik']:.2f} MMscfd",
          f"{qavg['Probabilistik'] - qavg['Konvensional']:+.2f} vs konvensional")
c2.metric("Uplift bersih 2026", f"{S['Z']['Probabilistik']:,.0f} MMscf",
          f"{S['Z']['Probabilistik'] - S['Z']['P50']:+.0f} vs jadwal P50")
c3.metric("sMAPE prediksi P50", f"{smape:.1f}%", f"{smape - K.smape(y, np.full(12, f['naive'])):+.1f} poin vs rata-rata",
          delta_color="inverse")
c4.metric("Cakupan P10–P90 (target 80%)", f"{cover:.0f}%")

tab_pred, tab_jadwal, tab_rob, tab_2027, tab_info = st.tabs(
    ["📈 Prediksi LPO", "🗓️ Jadwal 2026", "🎲 Uji Ketahanan", "📋 Rencana 2027", "ℹ️ Metode"])

# =====================================================================
# TAB 1: PREDIKSI
# =====================================================================
with tab_pred:
    df, o, n, U = f["df"], f["o"], f["n"], f["U"]
    h = df[df.t < n]
    fig = go.Figure()
    fig.add_bar(x=h.month, y=h.UPDT, name="UPDT-LPO", marker_color="#1f6f8b")
    fig.add_bar(x=h.month, y=h.PDT, name="PDT-LPO", marker_color="#cfd8dc")
    fig.add_hline(y=U, line_dash="dash", line_color="#c0392b", annotation_text=f"U* = {U:.1f}")
    fig.add_vrect(x0=h.month.iloc[o], x1=h.month.iloc[-1], fillcolor="#f5b041", opacity=0.12, line_width=0,
                  annotation_text="data uji 2026", annotation_position="top left")
    fig.update_layout(barmode="stack", height=330, title="LPO bulanan 2022–2026",
                      yaxis_title="MMscf/bulan", legend=dict(orientation="h", y=-0.2), margin=dict(t=50, b=10))
    st.plotly_chart(fig, width="stretch")

    col1, col2 = st.columns([3, 2])
    with col1:
        fig = go.Figure()
        fig.add_scatter(x=BULAN, y=p90, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=BULAN, y=p10, mode="lines", fill="tonexty", fillcolor="rgba(31,111,139,0.18)", line=dict(width=0),
                        name="P10–P90 (CQR)")
        fig.add_scatter(x=BULAN, y=p50, name="P50", line=dict(color="#1f6f8b", width=2.5))
        fig.add_scatter(x=BULAN, y=y, name="Aktual", mode="markers+lines",
                        line=dict(color="black", dash="dot"), marker=dict(size=8, symbol="square"))
        fig.add_scatter(x=BULAN, y=[f["naive"]] * 12, name="Rata-rata historis", line=dict(color="gray", dash="dash"))
        fig.add_hline(y=U, line_dash="dash", line_color="#c0392b", annotation_text="U*")
        fig.update_layout(height=380, title="Prediksi probabilistik UPDT-LPO 2026", yaxis_title="MMscf",
                          legend=dict(orientation="h", y=-0.2), margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    with col2:
        imp = f["imp"].sort_values()
        fig = go.Figure(go.Bar(x=imp.values, y=[NAMA_FITUR[i] for i in imp.index], orientation="h",
                               marker_color="#1f6f8b"))
        fig.update_layout(height=380, title="Kepentingan fitur (model P50)", xaxis_title="Gain",
                          margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")

    raw10, raw50, raw90 = f["P_raw"].T
    def met(nama, q50, q10=None, q90=None):
        r = {"Model": nama, "MAE": np.mean(np.abs(q50 - y)), "RMSE": np.sqrt(np.mean((q50 - y) ** 2)),
             "sMAPE (%)": K.smape(y, q50)}
        if q10 is not None:
            r["Cakupan P10–P90 (%)"] = 100 * np.mean((y >= q10) & (y <= q90))
            r["Pinball loss"] = np.mean([K.pinball(y, q10, .1), K.pinball(y, q50, .5), K.pinball(y, q90, .9)])
        return r
    st.markdown("**Kinerja model pada data uji 2026**")
    st.dataframe(pd.DataFrame([met("Rata-rata historis 12 bulan", np.full(12, f["naive"])),
                               met("Quantile XGBoost tanpa CQR", raw50, raw10, raw90),
                               met("Quantile XGBoost + CQR", p50, p10, p90)]).round(2),
                 hide_index=True, width="stretch")
    st.caption(f"Data latih {f['n_train']} bulan · koreksi CQR Q̂ = {f['off']:.2f} MMscf · "
               f"U* = persentil-75 UPDT 2022–2025 = {U:.2f} MMscf")

    st.markdown("**Risk Index per bulan** — π = peluang UPDT melewati U*")
    st.dataframe(pd.DataFrame({"Bulan": BULAN, "P10": p10, "P50": p50, "P90": p90, "π (probabilistik)": S["pi"],
                               "π (biner P50)": S["pi50"], "Aktual": y,
                               "Gangguan berat aktual": np.where(S["pit"] == 1, "Ya", "-")}).round(2),
                 hide_index=True, width="stretch")

# =====================================================================
# TAB 2: JADWAL 2026
# =====================================================================
with tab_jadwal:
    st.markdown("Empat jadwal dengan **jumlah pekerjaan sama (24)**, semuanya dinilai dengan gangguan **aktual** 2026.")
    rows = [{"Jadwal": "Tanpa workover", "Pekerjaan per bulan (Jan–Des)": "-", "Pekerjaan di bulan berat": "-",
             "Uplift bersih (MMscf)": "-", "Produksi rata-rata (MMscfd)": round(base_q, 2)}]
    for k, x in S["X"].items():
        rows.append({"Jadwal": k, "Pekerjaan per bulan (Jan–Des)": "-".join(map(str, x.sum(0))),
                     "Pekerjaan di bulan berat": int((x.sum(0) * S["pit"]).sum()),
                     "Uplift bersih (MMscf)": round(S["Z"][k]), "Produksi rata-rata (MMscfd)": round(qavg[k], 2)})
    st.dataframe(pd.DataFrame(rows).astype(str), hide_index=True, width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        for m in np.nonzero(S["pit"])[0]:
            fig.add_vrect(x0=m - 0.5, x1=m + 0.5, fillcolor="#c0392b", opacity=0.1, line_width=0)
        for k, x in S["X"].items():
            fig.add_bar(x=list(range(12)), y=x.sum(0), name=k, marker_color=WARNA[k])
        fig.add_scatter(x=list(range(12)), y=S["pi"], name="π (Risk Index)", line=dict(color="black"),
                        secondary_y=True)
        fig.update_layout(height=380, title="Alokasi pekerjaan (merah = bulan gangguan berat aktual)",
                          legend=dict(orientation="h", y=-0.2), margin=dict(t=50, b=10),
                          xaxis=dict(tickvals=list(range(12)), ticktext=BULAN))
        fig.update_yaxes(title_text="Jumlah pekerjaan", secondary_y=False)
        fig.update_yaxes(title_text="π", range=[0, 1.05], tickvals=[0, .25, .5, .75, 1], showgrid=False, secondary_y=True)
        st.plotly_chart(fig, width="stretch")
    with col2:
        fig = go.Figure()
        fig.add_scatter(x=BULAN, y=S["base_prof"], name="Tanpa workover", line=dict(color="#bbb", dash="dot"))
        for k, p in S["prof"].items():
            fig.add_scatter(x=BULAN, y=p, name=k, line=dict(color=WARNA[k], width=2.5 if k == "Probabilistik" else 1.5))
        fig.update_layout(height=380, title="Profil produksi gas 2026", yaxis_title="MMscfd",
                          legend=dict(orientation="h", y=-0.2), margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")

    with st.expander("Lihat bulan pelaksanaan tiap pekerjaan"):
        c = S["c"]
        st.dataframe(pd.DataFrame({"Pekerjaan": c.job, "Jenis": c.type, "Uplift (MMscfd)": c.u, "Peluang berhasil": c.p,
                                   "Siap mulai": [BULAN[e] for e in c.e],
                                   **{k: [BULAN[m] for m in x.argmax(1)] for k, x in S["X"].items()}}),
                     hide_index=True, width="stretch")

# =====================================================================
# TAB 3: UJI KETAHANAN
# =====================================================================
with tab_rob:
    st.markdown("Seluruh alur diulang pada banyak realisasi data (seed 1, 2, …) untuk melihat apakah keunggulan "
                "jadwal probabilistik konsisten. **Porsi EVPI** = bagian manfaat informasi sempurna yang tertangkap "
                "oleh informasi P10/P50/P90.")
    cA, cB = st.columns([1, 3])
    n_real = cA.select_slider("Jumlah realisasi", [10, 20, 30], 30)
    if cA.button("▶ Jalankan uji ketahanan", type="primary"):
        st.session_state["rob"] = (n_real, cap_n, cap_oh)
    if "rob" in st.session_state:
        nr, cn, co = st.session_state["rob"]
        betas = (0.4, 0.7, 1.0)
        rob = robustness(nr, betas, cn, co)
        res, box = [], go.Figure()
        for b in betas:
            gp = 100 * (rob[f"Probabilistik_{b}"] / rob[f"P50_{b}"] - 1)
            goo = 100 * (rob[f"Oracle_{b}"] / rob[f"P50_{b}"] - 1)
            evpi = 100 * (rob[f"Probabilistik_{b}"].sum() - rob[f"P50_{b}"].sum()) / \
                   (rob[f"Oracle_{b}"].sum() - rob[f"P50_{b}"].sum())
            res.append({"β": b,
                        "P50 vs Konvensional (%)": (100 * (rob[f"P50_{b}"] / rob[f"Konvensional_{b}"] - 1)).mean(),
                        "Probabilistik vs P50 (%)": gp.mean(), "Persentil-10 selisih (%)": gp.quantile(0.1),
                        "Prob tidak kalah (% realisasi)": 100 * (rob[f"Probabilistik_{b}"] >= rob[f"P50_{b}"] - 1e-6).mean(),
                        "Oracle vs P50 (%)": goo.mean(), "Porsi EVPI (%)": evpi})
            box.add_box(y=gp, name=f"β={b}", legendgroup="p", marker_color=WARNA["Probabilistik"],
                        offsetgroup="p", x=[f"β = {b}"] * len(gp), showlegend=b == betas[0], legendgrouptitle=None)
            box.add_box(y=goo, name="Oracle", legendgroup="o", marker_color=WARNA["Oracle"],
                        offsetgroup="o", x=[f"β = {b}"] * len(goo), showlegend=b == betas[0])
        box.data[0].name, box.data[1].name = "Probabilistik", "Oracle"
        box.add_hline(y=0, line_dash="dash")
        box.update_layout(boxmode="group", height=380, title="Selisih uplift terhadap jadwal P50",
                          yaxis_title="%", margin=dict(t=50, b=10))
        cB.plotly_chart(box, width="stretch")
        st.dataframe(pd.DataFrame(res).round(1), hide_index=True, width="stretch")
        st.caption(f"{nr} realisasi · Brier score rata-rata: probabilistik {rob.brier_prob.mean():.3f} "
                   f"vs biner P50 {rob.brier_p50.mean():.3f} (makin kecil makin baik)")
    else:
        cB.info("Klik tombol untuk menjalankan. 30 realisasi butuh sekitar setengah menit.")

# =====================================================================
# TAB 4: RENCANA 2027
# =====================================================================
with tab_2027:
    with st.spinner("Melatih ulang model dengan data 2022–2026..."):
        tab4, per_job, U2, integral = plan_2027(seed, beta, cap_n, cap_oh)
    sp = tab4["Shadow price (MMscf/slot)"]; im = int(sp.values.argmax())
    m1, m2, m3 = st.columns(3)
    m1.metric("Pekerjaan di semester 1", f"{int(tab4.Pekerjaan[:6].sum())} dari 24")
    m2.metric(f"Shadow price tertinggi ({BULAN[im]} 2027)", f"{sp.max():.2f} MMscf/slot")
    m3.metric("Relaksasi LP = ILP (totally unimodular)", "Ya" if integral else "Tidak")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=BULAN, y=tab4.Kapasitas, name="Kapasitas", marker_color="#e5e8e8")
    fig.add_bar(x=BULAN, y=tab4.Pekerjaan, name="Pekerjaan terjadwal", marker_color=WARNA["Probabilistik"])
    fig.add_scatter(x=BULAN, y=tab4["π"], name="π (Risk Index)", line=dict(color="#c0392b"), secondary_y=True)
    fig.update_layout(barmode="overlay", height=360, title=f"Rencana rigless workover 2027 (U* = {U2:.1f} MMscf)",
                      legend=dict(orientation="h", y=-0.2), margin=dict(t=50, b=10))
    fig.update_yaxes(title_text="Jumlah pekerjaan", secondary_y=False)
    fig.update_yaxes(title_text="π", range=[0, 1.05], tickvals=[0, .25, .5, .75, 1], showgrid=False, secondary_y=True)
    st.plotly_chart(fig, width="stretch")

    warna_kat = {"Boost WO": "background-color:#d4efdf", "Normal/Selective WO": "background-color:#fcf3cf",
                 "Hold/Reduce WO": "background-color:#f5b7b1"}
    st.dataframe(tab4.style.map(lambda v: warna_kat.get(v, ""), subset=["Kategori"])
                 .format({"PDT (MMscf)": "{:.2f}", "P10": "{:.1f}", "P50": "{:.1f}", "P90": "{:.1f}",
                          "π": "{:.2f}", "Shadow price (MMscf/slot)": "{:.2f}"}),
                 hide_index=True, width="stretch")
    st.caption("Kategori: Boost (π < 0,25) · Normal/Selective (0,25 ≤ π < 0,5 atau bulan overhaul) · "
               "Hold/Reduce (π ≥ 0,5). Shadow price = tambahan uplift bila kapasitas bulan itu ditambah satu slot.")
    d1, d2 = st.columns(2)
    d1.download_button("⬇ Unduh rencana bulanan (CSV)", tab4.to_csv(index=False).encode(), "rencana_2027.csv")
    d2.download_button("⬇ Unduh rencana per pekerjaan (CSV)", per_job.to_csv(index=False).encode(),
                       "rencana_2027_per_pekerjaan.csv")
    with st.expander("Lihat bulan pelaksanaan tiap pekerjaan"):
        st.dataframe(per_job, hide_index=True, width="stretch")

# =====================================================================
# TAB 5: METODE
# =====================================================================
with tab_info:
    st.markdown(r"""
### Alur kerja
1. **Data sintetis Lapangan X**: 60 bulan (2022–2026), 3 kompresor dengan jadwal overhaul, dan 24 kandidat rigless workover.
2. **Quantile XGBoost** memprediksi UPDT-LPO bulanan dalam bentuk P10, P50, dan P90 (pinball loss).
3. **Conformalized Quantile Regression (CQR)** melebarkan interval P10–P90 agar cakupannya mendekati 80%.
4. **Risk Index** $\pi_m = 1 - \hat F_m(U^*)$: peluang UPDT bulan $m$ melewati ambang gangguan berat $U^*$ (persentil-75 historis).
5. **Integer Linear Programming** memilih bulan pelaksanaan tiap pekerjaan:

$$V_{jm} = p_j(1-\beta\pi_m)\sum_{k=m}^{12} u_j(1-\delta)^{k-m} n_k A_k - q_{0,j}d_j$$

$$\max \sum_j\sum_m V_{jm}x_{jm} \quad \text{s.t.}\quad \sum_m x_{jm}=1,\;\; \sum_j x_{jm}\le C_m,\;\; x_{jm}=0 \text{ bila } m<e_j$$

6. **Evaluasi**: jadwal konvensional, P50 (biner), probabilistik, dan oracle dibandingkan pada gangguan aktual, lalu diuji pada 30 realisasi data.

### Cara membaca parameter di sidebar
- **β**: makin besar, makin rentan uplift sumur terhadap gangguan kompresor (misalnya liquid loading setelah cleanout).
- **Kapasitas**: jumlah maksimum pekerjaan rigless per bulan; dipotong di bulan overhaul karena personel terbagi.
- **Seed**: mengganti realisasi data sintetis. Seed 42 adalah yang dilaporkan di paper.

### Keterbatasan
Data sintetis lebih teratur daripada data lapangan, β diasumsikan sama untuk semua sumur, jadwal belum diperbarui
bulanan (rolling horizon), dan aspek ekonomi belum masuk fungsi tujuan.

### Tim
Abraham Gwen Bramanti · Azzikra Selky Saefana Putra · Dinda Amelia · Muhamad Azmi Priadi
— Kelompok 3, TM4032 Optimasi Operasi Migas, Teknik Perminyakan ITB.

**Paper acuan:** Yudha, A., dkk. (2026). *Scientific Contributions Oil and Gas*, 49(3), 537–565.
https://doi.org/10.29017/scog.v49i3.2150
""")

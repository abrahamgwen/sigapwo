"""Inti perhitungan SIGAP-WO (identik dengan uas_tm4032_clean.py)."""
import numpy as np
import pandas as pd
import xgboost as xgb
import pulp
from sklearn.model_selection import TimeSeriesSplit

UNITS = ["K-1", "K-2", "K-3"]
SHARE = np.array([0.45, 0.35, 0.20])
OH_PLAN = {"K-1": ["2022-08", "2023-10", "2024-12", "2026-02", "2027-05"],
           "K-2": ["2022-03", "2023-04", "2024-06", "2025-08", "2026-10"],
           "K-3": ["2022-11", "2024-02", "2025-04", "2026-06", "2027-09"]}
H0 = {"K-1": 7, "K-2": 10, "K-3": 4}
BETA, DEC, CAP_NORMAL, CAP_OH = 0.7, 0.03, 6, 3
BETAS_ROB = [0.4, 0.7, 1.0]
SEED_MAIN, SEED_CAND, SEEDS_ROB = 42, 7, range(1, 31)
F = ["lag1", "lag2", "roll3_mean", "roll3_max", "trip_roll3", "issue_ratio",
     "h_max", "h_w", "PDT", "dry"]
NAMA_FITUR = {"lag1": "UPDT-LPO 1 bulan sebelumnya", "lag2": "UPDT-LPO 2 bulan sebelumnya",
              "roll3_mean": "rata-rata UPDT-LPO 3 bulan", "roll3_max": "maksimum UPDT-LPO 3 bulan",
              "trip_roll3": "jumlah trip 3 bulan", "issue_ratio": "rasio isu berulang",
              "h_max": "umur terlama sejak overhaul", "h_w": "umur tertimbang sejak overhaul",
              "PDT": "PDT rencana", "dry": "musim kemarau"}


def generate(seed=42, start="2022-01", n_hist=60, n_fut=12):
    rng = np.random.default_rng(seed)
    months = pd.period_range(start, periods=n_hist + n_fut, freq="M")
    T = len(months)
    OH = {u: [months.get_loc(pd.Period(s, "M")) for s in v] for u, v in OH_PLAN.items()}
    Qpot = 55 * (1 - 0.005) ** np.arange(T)
    logz, rows = np.zeros(3), []
    for t, m in enumerate(months):
        dry = int(m.month in (7, 8, 9, 10)); s = 1.2 if dry else 1.0; days = m.days_in_month
        logz = 0.9 * logz + rng.normal(0, 0.15, 3)
        pdt = rng.uniform(0.8, 2.0); upd = 0.0
        trips = vib = lsp = ht = spk = 0; hs = []; oh_units = []
        for k, (u, sh) in enumerate(zip(UNITS, SHARE)):
            past = [o for o in OH[u] if o <= t]
            h = (t - past[-1]) if past else H0[u] + t
            hs.append(h)
            if t in OH[u]:
                pdt += rng.uniform(15, 25) * sh / 0.35; logz[k] = -0.2; oh_units.append(u)
            H = np.exp(0.15 * h + logz[k])
            upd += 0.010 * H * s * sh * Qpot[t] * days * (1 + rng.normal(0, 0.10))
            trips += rng.poisson(1.2 * H * s); vib += rng.poisson(1.5 * H)
            ht += rng.poisson(0.4 * H * (1 + dry)); lsp += rng.poisson(0.8 * s)
            if rng.random() < min(0.02 * H ** 1.5, 0.6):
                upd += rng.uniform(0.5, 1.5) * sh * Qpot[t] * 0.6; spk += 1; trips += 1
        rows.append(dict(month=str(m), t=t, dry=dry, Qpot=round(Qpot[t], 3), days=days,
                         PDT=round(pdt, 3), UPDT=round(max(upd, 0), 3), trips=trips, vib=vib,
                         lsp=lsp, hightemp=ht, spike=spk, h_K1=hs[0], h_K2=hs[1], h_K3=hs[2],
                         h_max=max(hs), overhaul=",".join(oh_units)))
    df = pd.DataFrame(rows)
    df.loc[df.t >= n_hist, ["UPDT", "trips", "vib", "lsp", "hightemp", "spike"]] = np.nan
    return df


def candidates(seed=SEED_CAND, n=24):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"job": [f"WO-{i + 1:02d}" for i in range(n)],
                         "type": r.choice(["Cleanout", "Reperforasi", "Ganti katup"], n, p=[.45, .35, .2]),
                         "u": r.uniform(0.25, 0.90, n).round(2),
                         "p": r.uniform(0.65, 0.90, n).round(2),
                         "dur": r.integers(2, 6, n),
                         "q0": r.uniform(0.3, 1.2, n).round(2),
                         "e": np.r_[np.zeros(10, int), r.integers(1, 6, n - 10)]})


def feats(df):
    d = df.copy()
    d["lag1"] = d.UPDT.shift(1); d["lag2"] = d.UPDT.shift(2)
    d["roll3_mean"] = d.UPDT.shift(1).rolling(3).mean()
    d["roll3_max"] = d.UPDT.shift(1).rolling(3).max()
    d["trip_roll3"] = d.trips.shift(1).rolling(3).sum()
    iss = d.vib + d.lsp
    d["issue_ratio"] = iss.shift(1).rolling(3).mean() / iss.shift(1).expanding(6).mean()
    d["h_w"] = 0.45 * d.h_K1 + 0.35 * d.h_K2 + 0.20 * d.h_K3
    return d


def fit(tr, a):
    m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=a, n_estimators=300,
                         max_depth=2, learning_rate=0.05, min_child_weight=2, subsample=0.8,
                         colsample_bytree=0.8, random_state=0, n_jobs=1)
    return m.fit(tr[F], tr.UPDT)


def cqr_offset(tr):                                                     # Pers. 3
    tr = tr.sort_values("t"); sc = []
    for a, b in TimeSeriesSplit(n_splits=4, test_size=6).split(tr):
        A, B = tr.iloc[a], tr.iloc[b]
        lo, hi = fit(A, .1).predict(B[F]), fit(A, .9).predict(B[F])
        sc += list(np.maximum(lo - B.UPDT.values, B.UPDT.values - hi))
    sc = np.array(sc); n = len(sc)
    return float(np.quantile(sc, min(1, np.ceil((n + 1) * 0.8) / n)))


def forecast(df, ms, origin, off, H=12):
    d = df.copy(); d.loc[d.t >= origin, ["UPDT", "trips", "vib", "lsp"]] = np.nan
    last = df.loc[df.t.between(origin - 3, origin - 1), ["trips", "vib", "lsp"]].mean().values
    out = []
    for t in range(origin, origin + H):
        f = feats(d).loc[d.t == t, F]
        pr = {a: float(ms[a].predict(f)[0]) for a in ms}
        p50 = max(pr[.5], 0)
        out.append((max(min(pr[.1] - off, p50), 0), p50, max(pr[.9] + off, p50)))
        d.loc[d.t == t, "UPDT"] = p50
        d.loc[d.t == t, ["trips", "vib", "lsp"]] = last
    return np.array(out)


def smape(y, p): return 100 * np.mean(2 * np.abs(p - y) / (np.abs(y) + np.abs(p)))   # Pers. 6


def pinball(y, q, a): return np.mean(np.maximum(a * (y - q), (a - 1) * (y - q)))     # Pers. 1


def cdf_pl(x, q10, q50, q90):
    if x <= q50:
        return float(np.clip(0.5 - (q50 - x) * 0.4 / max(q50 - q10, 1e-6), 0, 1))
    return float(np.clip(0.5 + (x - q50) * 0.4 / max(q90 - q50, 1e-6), 0, 1))


def exceed(U, P): return np.array([1 - cdf_pl(U, *r) for r in P])        # Pers. 7


def value(c, pi, A, days, beta=BETA):                                    # Pers. 8
    M = len(pi); V = np.zeros((len(c), M))
    for j, r in c.iterrows():
        for m in range(M):
            if m < r.e:
                V[j, m] = -1e6; continue
            vol = sum(r.u * (1 - DEC) ** (k - m) * days[k] * A[k] for k in range(m, M))
            V[j, m] = r.p * (1 - beta * pi[m]) * vol - r.q0 * r.dur
    return V


def ilp(V, cap, relax=False):                                            # Pers. 9
    J, M = V.shape
    pr = pulp.LpProblem("wo", pulp.LpMaximize)
    x = pulp.LpVariable.dicts("x", (range(J), range(M)), 0, 1,
                              cat="Continuous" if relax else "Binary")
    pr += pulp.lpSum(V[j, m] * x[j][m] for j in range(J) for m in range(M))
    for j in range(J):
        pr += pulp.lpSum(x[j][m] for m in range(M)) == 1
    for m in range(M):
        pr += pulp.lpSum(x[j][m] for j in range(J)) <= cap[m], f"cap_{m}"
    pr.solve(pulp.PULP_CBC_CMD(msg=0))
    X = np.array([[x[j][m].value() for m in range(M)] for j in range(J)])
    duals = [pr.constraints[f"cap_{m}"].pi for m in range(M)] if relax else None
    return (X if relax else X.round().astype(int)), duals, pulp.value(pr.objective)


def even(c, M):
    X = np.zeros((len(c), M), int); per = int(np.ceil(len(c) / M)); load = np.zeros(M, int)
    for j in c.sort_values(["e", "u"], ascending=[True, False]).index:
        m = c.e[j]
        while load[m] >= per: m += 1
        X[j, m] = 1; load[m] += 1
    return X


def profile(X, c, pit, At, days, Q, pdt, y, beta=BETA):
    M = len(days); up = np.zeros(M); dfr = np.zeros(M)
    for j, m in zip(*np.nonzero(X)):
        r = c.loc[j]
        for k in range(m, M):
            up[k] += r.p * (1 - beta * pit[m]) * r.u * (1 - DEC) ** (k - m) * days[k] * At[k]
        dfr[m] += r.q0 * r.dur
    return (Q * days - pdt - y + up - dfr) / days

#!/usr/bin/env python3
"""
Monte Carlo simulation of the 2027 PGE Ekstraliga season (10 000 iterations).

Input : sklady_meczowe_prognoza_2027.xlsx  (sheet 'Szczegóły')
Output: wyniki_symulacji_2027.csv
        prognoza_2027.png
        ryzyko_kontuzji_2027.csv
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent
XLSX = BASE / "sklady_meczowe_prognoza_2027.xlsx"
OUT_CSV = BASE / "wyniki_symulacji_2027.csv"
OUT_PNG = BASE / "prognoza_2027.png"
OUT_INJURY_CSV = BASE / "ryzyko_kontuzji_2027.csv"

N_SEASONS = 10_000
RNG_SEED = 2027

# ---- Feature switches (A/B) ----
USE_INJURIES = True
USE_MATCH_FORM = True
USE_TACTICAL_RESERVE = True
USE_THETA_CALIBRATION = True
USE_TRACK_HTA = True

W26, W25, K_PRIOR = 1.0, 0.65, 25.0
TARGET_AVG = 1.50  # scale R_i so league mean maps to ~1.50 (no-bonus scale)

# Match-day form
SIGMA_FORM = 0.15

# Tactical reserve (RT)
RT_MARGIN = 6.0
RT_MIN_THETA_GAIN = 0.15
RT_MAX_PER_RIDER = 1

# Theta calibration (SoS)
CALIB_ITERS = 5
CALIB_SIMS = 500
CALIB_LR = 0.4

# Home-track advantage / noise
HTA_DEFAULT = 0.20  # fallback when USE_TRACK_HTA=False
TRACK_NOISE_DEFAULT = 1.00
TRACK_NOISE_BYD = 1.10
TRACK_HTA: dict[str, float] = {
    "TOR": 0.24,
    "GRU": 0.24,
    "WRO": 0.20,
    "GOR": 0.20,
    "ZIE": 0.18,
    "LES": 0.20,
    "BYD": 0.18,
    "LUB": 0.06,  # base; actual LUB uses learning curve hta_lub()
}
TRACK_HTA_FILE = BASE / "track_hta.json"  # optional override

# Injury model
P0_INJURY = 0.025
ALPHA_PRIOR, BETA_PRIOR = 1.0, 39.0  # N_prior=40, p0=0.025
D_VALUES = np.array([1, 2, 3, 4, 14], dtype=np.int16)
D_PROBS = np.array([0.45, 0.20, 0.12, 0.08, 0.15], dtype=np.float64)
H_EXPECTED = {
    "Senior 1": 80.0,
    "Senior 2": 80.0,
    "Senior 3": 80.0,
    "Senior 4": 80.0,
    "U24 / Kevlar": 65.0,
    "Junior 1": 55.0,
    "Junior 2": 55.0,
    "Junior rez.": 55.0,
}
RESERVE_SLOT = 7  # index in 8-rider roster arrays
N_ROSTER = 8  # 7 starters + junior rez.

MU_BY_POS = {
    "Senior 1": 1.80,
    "Senior 2": 1.80,
    "Senior 3": 1.80,
    "Senior 4": 1.80,
    "U24 / Kevlar": 1.50,
    "Junior 1": 1.15,
    "Junior 2": 1.15,
    "Junior rez.": 0.70,
}

POS_ORDER = [
    "Senior 1",
    "Senior 2",
    "Senior 3",
    "Senior 4",
    "U24 / Kevlar",
    "Junior 1",
    "Junior 2",
]

# Start numbers: home 9-15, away 1-7
# Slot order in lineup arrays: S1,S2,S3,S4,U24,J1,J2  -> indices 0..6
HOME_NUMS = np.array([9, 10, 11, 12, 13, 14, 15], dtype=np.int16)
AWAY_NUMS = np.array([1, 2, 3, 4, 5, 6, 7], dtype=np.int16)
NUM_TO_SLOT = {int(n): i for i, n in enumerate(HOME_NUMS)}
NUM_TO_SLOT.update({int(n): i for i, n in enumerate(AWAY_NUMS)})

# Official-style PGE Ekstraliga fixed heats 1–13 (rider numbers)
HEATS_1_13 = np.array(
    [
        [9, 1, 10, 2],
        [7, 15, 6, 14],
        [12, 4, 13, 5],
        [14, 10, 15, 11],
        [1, 12, 2, 13],
        [5, 9, 3, 11],
        [7, 10, 5, 9],
        [3, 13, 4, 14],
        [9, 2, 10, 1],
        [6, 11, 7, 12],
        [4, 9, 5, 10],
        [2, 15, 3, 14],
        [12, 3, 11, 4],
    ],
    dtype=np.int16,
)

TEAM_ORDER = ["TOR", "WRO", "LUB", "ZIE", "BYD", "GOR", "GRU", "LES"]


def load_track_hta(path: Path | None = None) -> dict[str, float]:
    """Load TRACK_HTA from JSON or CSV (columns: code,hta). Updates global TRACK_HTA."""
    global TRACK_HTA
    path = path or TRACK_HTA_FILE
    if path is not None and Path(path).exists():
        path = Path(path)
        try:
            if path.suffix.lower() == ".json":
                data = json.loads(path.read_text(encoding="utf-8"))
                TRACK_HTA.update({str(k): float(v) for k, v in data.items()})
            else:
                df = pd.read_csv(path)
                cols = {c.lower(): c for c in df.columns}
                code_c = cols.get("code") or cols.get("kod") or list(df.columns)[0]
                hta_c = cols.get("hta") or cols.get("value") or list(df.columns)[1]
                for _, row in df.iterrows():
                    TRACK_HTA[str(row[code_c])] = float(row[hta_c])
            print(f"Załadowano TRACK_HTA z {path}")
        except Exception as exc:  # noqa: BLE001
            print(f"Uwaga: nie udało się wczytać {path}: {exc}")
    return dict(TRACK_HTA)

def hta_for(team_code: str, lub_home_match_no: int = 0) -> float:
    """Per-track HTA; LUB uses learning curve when lub_home_match_no>0."""
    if not USE_TRACK_HTA:
        if team_code == "LUB" and lub_home_match_no > 0:
            return hta_lub(lub_home_match_no)
        return HTA_DEFAULT
    if team_code == "LUB" and lub_home_match_no > 0:
        return hta_lub(lub_home_match_no)
    return float(TRACK_HTA.get(team_code, HTA_DEFAULT))


def track_noise_for(team_code: str) -> float:
    if team_code == "BYD":
        return TRACK_NOISE_BYD
    return TRACK_NOISE_DEFAULT


# ---------------------------------------------------------------------------
# Injury probabilities
# ---------------------------------------------------------------------------
def compute_injury_probabilities(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate per-round injury probability p_injury for each rider in Szczegóły.

    Primary: Beta-Binomial shrinkage on injuries_*/rounds_* columns when present.
    Fallback: absences inferred from H25/H26 vs position-expected heats.
    """
    out = df.copy()
    has_inj_cols = all(
        c in out.columns
        for c in ("injuries_25", "injuries_26", "rounds_25", "rounds_26")
    )

    p = np.empty(len(out), dtype=np.float64)
    mode = np.empty(len(out), dtype=object)

    if has_inj_cols:
        inj25 = pd.to_numeric(out["injuries_25"], errors="coerce").fillna(0.0).to_numpy()
        inj26 = pd.to_numeric(out["injuries_26"], errors="coerce").fillna(0.0).to_numpy()
        rnd25 = pd.to_numeric(out["rounds_25"], errors="coerce").fillna(0.0).to_numpy()
        rnd26 = pd.to_numeric(out["rounds_26"], errors="coerce").fillna(0.0).to_numpy()
        num = W26 * inj26 + W25 * inj25 + ALPHA_PRIOR
        den = W26 * rnd26 + W25 * rnd25 + ALPHA_PRIOR + BETA_PRIOR
        p[:] = num / den
        mode[:] = "beta_binomial"
    else:
        h25 = pd.to_numeric(out["H25"], errors="coerce").to_numpy()
        h26 = pd.to_numeric(out["H26"], errors="coerce").to_numpy()
        for i, pos in enumerate(out["Pozycja"].tolist()):
            hexp = H_EXPECTED.get(str(pos), 55.0)
            a26 = 1.0 if not np.isfinite(h26[i]) else float(min(h26[i] / hexp, 1.0))
            a25 = 1.0 if not np.isfinite(h25[i]) else float(min(h25[i] / hexp, 1.0))
            avail = (W26 * a26 + W25 * a25) / (W26 + W25)
            m_hist = float(np.clip(1.0 + 0.8 * (0.85 - avail), 0.85, 1.45))
            p[i] = float(np.clip(P0_INJURY * m_hist, 0.015, 0.060))
            mode[i] = "heats_fallback"

    out["p_injury"] = p
    out["p_injury_season"] = 1.0 - (1.0 - out["p_injury"]) ** 14
    out["injury_mode"] = mode

    export_cols = [
        "Kod",
        "Drużyna",
        "Pozycja",
        "Zawodnik",
        "p_injury",
        "p_injury_season",
        "injury_mode",
    ]
    out[export_cols].to_csv(OUT_INJURY_CSV, index=False, encoding="utf-8-sig")
    print(f"Zapisano ryzyka kontuzji: {OUT_INJURY_CSV}")
    return out


def print_injury_extremes(inj_df: pd.DataFrame) -> None:
    cols = ["Kod", "Pozycja", "Zawodnik", "p_injury", "p_injury_season"]
    top = inj_df.sort_values("p_injury", ascending=False).head(10)
    bot = inj_df.sort_values("p_injury", ascending=True).head(10)
    print("\n=== Top 10 najbardziej podatnych na kontuzje ===")
    print(top[cols].to_string(index=False))
    print("\n=== Top 10 najmniej podatnych na kontuzje ===")
    print(bot[cols].to_string(index=False))


# ---------------------------------------------------------------------------
# 1. Load & recompute Empirical-Bayes ratings
# ---------------------------------------------------------------------------
def load_lineups(
    path: Path,
) -> tuple[dict[str, str], np.ndarray, np.ndarray, np.ndarray, list[list[str]], pd.DataFrame]:
    """
    Return:
      team_names,
      theta_roster[8,8]  (slots 0..6 starters, 7 = junior rez.),
      r_raw_starters[8,7],
      p_injury[8,8],
      rider_names[8][8],
      injury_df
    """
    df = pd.read_excel(path, sheet_name="Szczegóły")
    df["H25"] = pd.to_numeric(df["H25"], errors="coerce")
    df["x25"] = pd.to_numeric(df["x25"], errors="coerce").fillna(0.0)
    df["H26"] = pd.to_numeric(df["H26"], errors="coerce")
    df["x26"] = pd.to_numeric(df["x26"], errors="coerce").fillna(0.0)

    inj_df = compute_injury_probabilities(df)
    print_injury_extremes(inj_df)

    h25 = df["H25"].fillna(0.0)
    h26 = df["H26"].fillna(0.0)

    # Empirical Bayes with position-specific prior
    mu = df["Pozycja"].map(MU_BY_POS).astype(float)
    num = W26 * h26 * df["x26"] + W25 * h25 * df["x25"] + K_PRIOR * mu
    den = W26 * h26 + W25 * h25 + K_PRIOR
    df["R_i"] = num / den
    df["p_injury"] = inj_df["p_injury"].to_numpy()

    # GRU kevlar from juniors with fatigue penalty
    j1 = df.loc[(df["Kod"] == "GRU") & (df["Pozycja"] == "Junior 1"), "R_i"].iloc[0]
    j2 = df.loc[(df["Kod"] == "GRU") & (df["Pozycja"] == "Junior 2"), "R_i"].iloc[0]
    kev = 0.90 * 0.5 * (j1 + j2)
    df.loc[(df["Kod"] == "GRU") & (df["Pozycja"] == "U24 / Kevlar"), "R_i"] = kev

    starters = df[df["W średniej składu"] == "TAK"].copy()
    assert len(starters) == 56, f"expected 56 starters, got {len(starters)}"

    league_avg = float(starters["R_i"].mean())
    df["R_raw"] = np.clip(df["R_i"] * (TARGET_AVG / league_avg), 0.05, 2.95)
    df["theta"] = np.log(df["R_raw"] / (3.0 - df["R_raw"]))

    team_names = (
        starters.drop_duplicates("Kod")
        .set_index("Kod")["Drużyna"]
        .reindex(TEAM_ORDER)
        .to_dict()
    )

    theta = np.zeros((8, N_ROSTER), dtype=np.float64)
    r_raw = np.zeros((8, 7), dtype=np.float64)
    p_inj = np.zeros((8, N_ROSTER), dtype=np.float64)
    riders = [[""] * N_ROSTER for _ in range(8)]

    pos_all = POS_ORDER + ["Junior rez."]
    for ti, code in enumerate(TEAM_ORDER):
        sub = df[df["Kod"] == code]
        for si, pos in enumerate(pos_all):
            row = sub[sub["Pozycja"] == pos].iloc[0]
            theta[ti, si] = float(row["theta"])
            p_inj[ti, si] = float(row["p_injury"])
            riders[ti][si] = str(row["Zawodnik"])
            if si < 7:
                r_raw[ti, si] = float(row["R_raw"])

    print("=== Ratingi (Empirical Bayes → R_raw → theta) ===")
    print(f"league_avg(R_i)={league_avg:.3f}  scale→{TARGET_AVG}")
    for ti, code in enumerate(TEAM_ORDER):
        print(f"\n{code} — {team_names[code]}")
        for si, pos in enumerate(POS_ORDER):
            print(
                f"  {pos:12s} {riders[ti][si][:32]:32s} "
                f"R_raw={r_raw[ti, si]:.3f}  theta={theta[ti, si]:+.3f}  "
                f"p_inj={p_inj[ti, si]:.3f}"
            )
        print(
            f"  {'Junior rez.':12s} {riders[ti][7][:32]:32s} "
            f"theta={theta[ti, 7]:+.3f}  p_inj={p_inj[ti, 7]:.3f}"
        )

    return team_names, theta, r_raw, p_inj, riders, inj_df


# ---------------------------------------------------------------------------
# 2. Home-track advantage & fixtures
# ---------------------------------------------------------------------------
def hta_lub(t: int) -> float:
    """Lublin learning-curve HTA for t-th home match (t=1..7)."""
    return 0.06 + 0.12 * (1.0 - np.exp(-0.35 * (t - 1)))


def build_fixtures() -> list[tuple[int, int, int]]:
    """
    Return list of (home_idx, away_idx, lub_home_match_no).
    Round-robin double: each pair home & away.
    """
    rounds = build_fixture_rounds()
    return [fx for rnd in rounds for fx in rnd]


def build_fixture_rounds() -> list[list[tuple[int, int, int]]]:
    """14 rounds × 4 matches, circle method; each team once per round."""
    n = len(TEAM_ORDER)
    lub = TEAM_ORDER.index("LUB") if "LUB" in TEAM_ORDER else -1
    arr = list(range(n))
    first_half: list[list[tuple[int, int]]] = []
    for r in range(n - 1):
        pairs = []
        for i in range(n // 2):
            t1, t2 = arr[i], arr[n - 1 - i]
            if r % 2 == 0:
                pairs.append((t1, t2))
            else:
                pairs.append((t2, t1))
        first_half.append(pairs)
        arr = [arr[0], arr[-1], *arr[1:-1]]

    second_half = [[(a, h) for (h, a) in rnd] for rnd in first_half]
    raw_rounds = first_half + second_half
    assert len(raw_rounds) == 14

    lub_home_count = 0
    rounds: list[list[tuple[int, int, int]]] = []
    for rnd in raw_rounds:
        out_rnd = []
        for h, a in rnd:
            lub_t = 0
            if h == lub:
                lub_home_count += 1
                lub_t = lub_home_count
            out_rnd.append((h, a, lub_t))
        rounds.append(out_rnd)
    if lub >= 0:
        assert lub_home_count == 7
    assert sum(len(r) for r in rounds) == 56
    return rounds


# ---------------------------------------------------------------------------
# 3. Match simulator (vectorized over seasons)
# ---------------------------------------------------------------------------
def _rider_indices_for_heat(heat_nums: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map 4 start numbers → (team_side 0=home/1=away, slot 0..6)."""
    sides = np.empty(4, dtype=np.int16)
    slots = np.empty(4, dtype=np.int16)
    for k, num in enumerate(heat_nums):
        num = int(num)
        if num >= 9:
            sides[k] = 0
            slots[k] = NUM_TO_SLOT[num]
        else:
            sides[k] = 1
            slots[k] = NUM_TO_SLOT[num]
    return sides, slots


# Precompute fixed-heat side/slot maps
_FIXED_SIDES = np.stack([_rider_indices_for_heat(h)[0] for h in HEATS_1_13])  # (13,4)
_FIXED_SLOTS = np.stack([_rider_indices_for_heat(h)[1] for h in HEATS_1_13])  # (13,4)

_HEATS_HOME_SLOT: list[list[tuple[int, int]]] = [[] for _ in range(7)]
_HEATS_AWAY_SLOT: list[list[tuple[int, int]]] = [[] for _ in range(7)]
for h in range(13):
    for g in range(4):
        slot = int(_FIXED_SLOTS[h, g])
        if int(_FIXED_SIDES[h, g]) == 0:
            _HEATS_HOME_SLOT[slot].append((h, g))
        else:
            _HEATS_AWAY_SLOT[slot].append((h, g))


def _apply_match_form(
    theta_home: np.ndarray,
    theta_away: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if not USE_MATCH_FORM:
        return theta_home, theta_away
    th = theta_home.copy()
    ta = theta_away.copy()
    th += rng.normal(0.0, SIGMA_FORM, size=th.shape)
    ta += rng.normal(0.0, SIGMA_FORM, size=ta.shape)
    return th, ta


def _rt_substitute_side(
    n: int,
    need_rt: np.ndarray,
    gate_idx: list[int],
    slots_row: np.ndarray,
    theta_side: np.ndarray,
    rt_used: np.ndarray,
    unavailable_mask: np.ndarray | None,
) -> np.ndarray:
    """
    For matches where need_rt[i], replace weakest gate rider with best eligible teammate.
    slots_row: (n, 4) current heat slots; returns updated slots_row.
    """
    if not need_rt.any() or not gate_idx:
        return slots_row
    out = slots_row.copy()
    n_slots = theta_side.shape[1]
    usable = min(7, n_slots)
    for i in np.where(need_rt)[0]:
        gate_slots = [int(out[i, g]) for g in gate_idx]
        # weakest among current side riders in this heat (prefer starter slots)
        weak_g = min(gate_idx, key=lambda g: float(theta_side[i, int(out[i, g])]))
        weak_slot = int(out[i, weak_g])
        weak_th = float(theta_side[i, weak_slot])
        occupied = set(gate_slots)
        best_slot, best_th = None, weak_th
        for cand in range(usable):
            if cand in occupied:
                continue
            if rt_used[i, cand] >= RT_MAX_PER_RIDER:
                continue
            if unavailable_mask is not None and unavailable_mask[i, cand]:
                continue
            th = float(theta_side[i, cand])
            if th <= -7.5:  # muted / injured ghost
                continue
            if th > best_th:
                best_th, best_slot = th, cand
        if best_slot is not None and best_th > weak_th + RT_MIN_THETA_GAIN:
            out[i, weak_g] = best_slot
            rt_used[i, best_slot] += 1
    return out


def simulate_matches_batch(
    theta_home: np.ndarray,
    theta_away: np.ndarray,
    track_noise: np.ndarray,
    rng: np.random.Generator,
    home_slot_map: np.ndarray | None = None,
    away_slot_map: np.ndarray | None = None,
    unavailable_home: np.ndarray | None = None,
    unavailable_away: np.ndarray | None = None,
    use_match_form: bool | None = None,
    use_rt: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate many matches in parallel.

    theta_home, theta_away : (N, 7) or (N, 8) if maps use reserve slot 7
    home_slot_map, away_slot_map : optional (N, 13, 4) int slot indices
    Returns home_pts, away_pts : (N,)
    """
    if use_match_form is None:
        use_match_form = USE_MATCH_FORM
    if use_rt is None:
        use_rt = USE_TACTICAL_RESERVE

    n = theta_home.shape[0]
    noise = np.asarray(track_noise, dtype=np.float64)
    if noise.ndim == 0:
        noise = np.full(n, float(noise))

    if use_match_form:
        theta_home, theta_away = _apply_match_form(theta_home, theta_away, rng)
    else:
        theta_home = np.asarray(theta_home, dtype=np.float64)
        theta_away = np.asarray(theta_away, dtype=np.float64)

    home_pts = np.zeros(n, dtype=np.float64)
    away_pts = np.zeros(n, dtype=np.float64)
    n_slots = theta_home.shape[1]
    rider_home = np.zeros((n, n_slots), dtype=np.float64)
    rider_away = np.zeros((n, n_slots), dtype=np.float64)
    rt_used_h = np.zeros((n, n_slots), dtype=np.int16)
    rt_used_a = np.zeros((n, n_slots), dtype=np.int16)

    def slots_for_heat(h: int) -> np.ndarray:
        if home_slot_map is None and away_slot_map is None:
            return np.broadcast_to(_FIXED_SLOTS[h][None, :], (n, 4)).copy()
        use = np.empty((n, 4), dtype=np.int16)
        for k in range(4):
            if int(_FIXED_SIDES[h, k]) == 0:
                use[:, k] = (
                    home_slot_map[:, h, k]
                    if home_slot_map is not None
                    else np.full(n, int(_FIXED_SLOTS[h, k]), dtype=np.int16)
                )
            else:
                use[:, k] = (
                    away_slot_map[:, h, k]
                    if away_slot_map is not None
                    else np.full(n, int(_FIXED_SLOTS[h, k]), dtype=np.int16)
                )
        return use

    for h in range(13):
        sides = _FIXED_SIDES[h]
        use_slots = slots_for_heat(h)

        # Tactical reserve from heat 4 onward (1-based) → index >= 3
        if use_rt and h >= 3:
            home_gates = [k for k in range(4) if int(sides[k]) == 0]
            away_gates = [k for k in range(4) if int(sides[k]) == 1]
            margin = home_pts - away_pts
            use_slots = _rt_substitute_side(
                n,
                margin <= -RT_MARGIN,
                home_gates,
                use_slots,
                theta_home,
                rt_used_h,
                unavailable_home,
            )
            use_slots = _rt_substitute_side(
                n,
                margin >= RT_MARGIN,
                away_gates,
                use_slots,
                theta_away,
                rt_used_a,
                unavailable_away,
            )

        thetas4 = np.empty((n, 4), dtype=np.float64)
        for k in range(4):
            sk = use_slots[:, k]
            if sides[k] == 0:
                thetas4[:, k] = theta_home[np.arange(n), sk]
            else:
                thetas4[:, k] = theta_away[np.arange(n), sk]

        gumbel = rng.gumbel(0.0, 1.0, size=(n, 4)) * noise[:, None]
        scores = thetas4 + gumbel
        order = np.argsort(-scores, axis=1)
        pts = np.empty((n, 4), dtype=np.float64)
        pts[np.arange(n)[:, None], order] = np.array([3.0, 2.0, 1.0, 0.0])

        for k in range(4):
            if sides[k] == 0:
                home_pts += pts[:, k]
                rider_home[np.arange(n), use_slots[:, k]] += pts[:, k]
            else:
                away_pts += pts[:, k]
                rider_away[np.arange(n), use_slots[:, k]] += pts[:, k]

    # Nominated heats: only among first 7 roster slots
    rh = rider_home[:, :7]
    ra = rider_away[:, :7]
    order_h = np.argsort(-rh, axis=1)
    order_a = np.argsort(-ra, axis=1)

    for heat_rank in (1, 0):
        if heat_rank == 1:
            hi = order_h[:, 2:4]
            ai = order_a[:, 2:4]
        else:
            hi = order_h[:, 0:2]
            ai = order_a[:, 0:2]

        thetas4 = np.stack(
            [
                theta_home[np.arange(n), hi[:, 0]],
                theta_away[np.arange(n), ai[:, 0]],
                theta_home[np.arange(n), hi[:, 1]],
                theta_away[np.arange(n), ai[:, 1]],
            ],
            axis=1,
        )
        gumbel = rng.gumbel(0.0, 1.0, size=(n, 4)) * noise[:, None]
        scores = thetas4 + gumbel
        order = np.argsort(-scores, axis=1)
        pts = np.empty((n, 4), dtype=np.float64)
        pts[np.arange(n)[:, None], order] = np.array([3.0, 2.0, 1.0, 0.0])

        home_pts += pts[:, 0] + pts[:, 2]
        away_pts += pts[:, 1] + pts[:, 3]

    return home_pts, away_pts


def simulate_matches_batch_with_rider_avgs(
    theta_home: np.ndarray,
    theta_away: np.ndarray,
    track_noise: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Like simulate_matches_batch but also returns rider points & heat counts (for calibration)."""
    # Lightweight path: reuse batch then approximate 4 heats each in heats 1–13.
    # For calibration we accumulate via a dedicated loop without RT/form noise options overridden outside.
    n = theta_home.shape[0]
    noise = np.asarray(track_noise, dtype=np.float64)
    if noise.ndim == 0:
        noise = np.full(n, float(noise))
    home_pts = np.zeros(n, dtype=np.float64)
    away_pts = np.zeros(n, dtype=np.float64)
    n_slots = min(7, theta_home.shape[1])
    rh = np.zeros((n, n_slots), dtype=np.float64)
    ra = np.zeros((n, n_slots), dtype=np.float64)
    hh = np.zeros((n, n_slots), dtype=np.float64)
    ha = np.zeros((n, n_slots), dtype=np.float64)

    for h in range(13):
        sides = _FIXED_SIDES[h]
        slots = _FIXED_SLOTS[h]
        thetas4 = np.empty((n, 4), dtype=np.float64)
        use_slots = np.empty((n, 4), dtype=np.int16)
        for k in range(4):
            sk = int(slots[k])
            use_slots[:, k] = sk
            thetas4[:, k] = theta_home[:, sk] if sides[k] == 0 else theta_away[:, sk]
        gumbel = rng.gumbel(0.0, 1.0, size=(n, 4)) * noise[:, None]
        scores = thetas4 + gumbel
        order = np.argsort(-scores, axis=1)
        pts = np.empty((n, 4), dtype=np.float64)
        pts[np.arange(n)[:, None], order] = np.array([3.0, 2.0, 1.0, 0.0])
        for k in range(4):
            sk = int(use_slots[0, k])  # same for all when no map
            if sides[k] == 0:
                home_pts += pts[:, k]
                rh[:, sk] += pts[:, k]
                hh[:, sk] += 1.0
            else:
                away_pts += pts[:, k]
                ra[:, sk] += pts[:, k]
                ha[:, sk] += 1.0
    return home_pts, away_pts, rh, ra, hh, ha


# ---------------------------------------------------------------------------
# Injury process + substitution maps
# ---------------------------------------------------------------------------
def _top3_mask(r_raw: np.ndarray) -> np.ndarray:
    """r_raw (8,7) → bool (8,7) top-3 by raw rating within team."""
    mask = np.zeros_like(r_raw, dtype=bool)
    for ti in range(r_raw.shape[0]):
        top = np.argsort(-r_raw[ti])[:3]
        mask[ti, top] = True
    return mask


def roll_injuries(
    unavail: np.ndarray,
    zz_flag: np.ndarray,
    p_injury: np.ndarray,
    rng: np.random.Generator,
) -> None:
    """
    In-place: for healthy riders, maybe injure; set duration & zz eligibility.
    unavail, zz_flag: (S, 8, 8); p_injury: (8, 8)
    """
    healthy = unavail == 0
    p = np.broadcast_to(p_injury[None, :, :], unavail.shape)
    hit = healthy & (rng.random(unavail.shape) < p)
    if not hit.any():
        return
    n_hit = int(hit.sum())
    durations = rng.choice(D_VALUES, size=n_hit, p=D_PROBS)
    unavail[hit] = durations
    zz_flag[hit] = durations >= 2


def tick_injuries(unavail: np.ndarray, zz_flag: np.ndarray) -> None:
    """After a round / playoff leg: decrement absences."""
    active = unavail > 0
    unavail[active] -= 1
    cleared = unavail == 0
    zz_flag[cleared] = False


def apply_theta_with_injuries(
    theta_roster: np.ndarray,
    unavail: np.ndarray,
    zz_flag: np.ndarray,
    top3: np.ndarray,
    team_idx: np.ndarray,
    home: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    theta_roster: (8,8)
    unavail/zz: (S,8,8)
    team_idx: (S,) team indices for this match side
    Returns theta_side (S,8), slot_map (S,13,4)
    """
    s = team_idx.shape[0]
    theta = theta_roster[team_idx]  # (S,8)
    un = unavail[np.arange(s), team_idx]  # (S,8)
    zz = zz_flag[np.arange(s), team_idx]
    heats = _HEATS_HOME_SLOT if home else _HEATS_AWAY_SLOT

    slot_map = np.broadcast_to(_FIXED_SLOTS[None, :, :], (s, 13, 4)).copy()
    side_val = 0 if home else 1
    is_gru = np.array([TEAM_ORDER[int(t)] == "GRU" for t in team_idx], dtype=bool)

    # GRU kevlar hole
    gru_idx = np.where(is_gru)[0]
    for i in gru_idx:
        if un[i, 5] > 0 or un[i, 6] > 0:
            for h, g in heats[4]:
                slot_map[i, h, g] = RESERVE_SLOT

    for si in range(7):
        out = un[:, si] > 0
        if not out.any():
            continue
        top = top3[team_idx, si]  # (S,)
        zz_ok = out & zz[:, si] & top
        no_zz = out & ~zz_ok

        if no_zz.any():
            for h, g in heats[si]:
                slot_map[no_zz, h, g] = RESERVE_SLOT

        if zz_ok.any():
            for i in np.where(zz_ok)[0]:
                healthy = [t for t in range(7) if un[i, t] == 0 and t != si]
                # prefer higher r_raw — approximate by original slot order via theta
                healthy.sort(key=lambda t: -float(theta[i, t]))
                used_extra: set[int] = set()
                for h, g in heats[si]:
                    occupied = {
                        int(slot_map[i, h, gg])
                        for gg in range(4)
                        if int(_FIXED_SIDES[h, gg]) == side_val
                    }
                    pick = None
                    for cand in healthy:
                        if cand in used_extra or cand in occupied:
                            continue
                        pick = cand
                        break
                    slot_map[i, h, g] = RESERVE_SLOT if pick is None else pick
                    if pick is not None:
                        used_extra.add(pick)

    # If reserve also unavailable, heat becomes a ghost with very low theta:
    # clone theta and set reserve very low when out
    theta_out = theta.copy()
    rez_out = un[:, RESERVE_SLOT] > 0
    if rez_out.any():
        theta_out[rez_out, RESERVE_SLOT] = -8.0

    # Injured starter slots that somehow still appear → already remapped.
    # Also mute theta of unavailable starters so nominated heats skip them.
    for si in range(7):
        bad = un[:, si] > 0
        if bad.any():
            theta_out[bad, si] = -8.0

    return theta_out, slot_map


# ---------------------------------------------------------------------------
# 4. Theta calibration (Strength of Schedule)
# ---------------------------------------------------------------------------
def calibrate_thetas(
    thetas_init: np.ndarray,
    target_avgs: np.ndarray,
    n_iters: int = CALIB_ITERS,
    sims_per_iter: int = CALIB_SIMS,
    lr: float = CALIB_LR,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Iteratively adjust theta so simulated heat averages match target_avgs.

    thetas_init: (8,7) or (8,8) — only first 7 calibrated
    target_avgs: (8,7) on the same scale as R_raw / heat average
    """
    rng = rng or np.random.default_rng(RNG_SEED + 99)
    theta = thetas_init.copy()
    fixtures = build_fixtures()
    n_matches = len(fixtures)
    home_idx = np.array([h for h, _, _ in fixtures], dtype=np.int16)
    away_idx = np.array([a for _, a, _ in fixtures], dtype=np.int16)
    lub_t = np.array([t for _, _, t in fixtures], dtype=np.int16)

    def sim_avgs(th: np.ndarray) -> np.ndarray:
        th7 = th[:, :7]
        pts = np.zeros((8, 7), dtype=np.float64)
        heats = np.zeros((8, 7), dtype=np.float64)
        for _ in range(sims_per_iter):
            # vectorize all matches in one season as batch of n_matches
            th_h = th7[home_idx].copy()
            th_a = th7[away_idx].copy()
            nz = np.empty(n_matches, dtype=np.float64)
            for m in range(n_matches):
                code = TEAM_ORDER[int(home_idx[m])]
                th_h[m] = th_h[m] + hta_for(code, int(lub_t[m]))
                nz[m] = track_noise_for(code)
            # rider-avg helper ignores match-form / RT (clean calibration signal)
            _, _, rh, ra, hh, ha = simulate_matches_batch_with_rider_avgs(
                th_h, th_a, nz, rng
            )
            for m in range(n_matches):
                h, a = int(home_idx[m]), int(away_idx[m])
                pts[h] += rh[m]
                pts[a] += ra[m]
                heats[h] += hh[m]
                heats[a] += ha[m]
        return pts / np.maximum(heats, 1.0)

    err0 = None
    for it in range(n_iters):
        sim_avg = sim_avgs(theta)
        err = np.max(np.abs(target_avgs - sim_avg))
        if it == 0:
            err0 = err
            print(f"Kalibracja theta: błąd startowy max|Δavg|={err0:.4f}")
        delta = lr * (target_avgs - sim_avg)
        theta[:, :7] = theta[:, :7] + delta
        print(f"  iter {it + 1}/{n_iters}: max|Δavg|={err:.4f}")
    sim_avg = sim_avgs(theta)
    err1 = float(np.max(np.abs(target_avgs - sim_avg)))
    print(f"Kalibracja theta: błąd końcowy max|Δavg|={err1:.4f} (start {err0:.4f})")
    return theta


# ---------------------------------------------------------------------------
# 4b. Season simulation
# ---------------------------------------------------------------------------
def simulate_seasons(
    theta_base: np.ndarray,
    fixtures: list[tuple[int, int, int]],
    n_seasons: int,
    rng: np.random.Generator,
    p_injury: np.ndarray | None = None,
    r_raw: np.ndarray | None = None,
    use_injuries: bool | None = None,
) -> dict[str, np.ndarray]:
    """
    Run n_seasons full seasons.

    theta_base: (8,7) without injuries path, or (8,8) with reserve when injuries on.
    """
    if use_injuries is None:
        use_injuries = USE_INJURIES

    if use_injuries:
        assert p_injury is not None and r_raw is not None
        assert theta_base.shape == (8, 8)
        return _simulate_seasons_with_injuries(
            theta_base, p_injury, r_raw, n_seasons, rng
        )

    # ---- original fast path (no injuries); accept (8,7) or (8,8)[:7] ----
    if theta_base.shape[1] == 8:
        theta_base = theta_base[:, :7]

    n_matches = len(fixtures)
    th_home = np.zeros((n_matches, 7), dtype=np.float64)
    th_away = np.zeros((n_matches, 7), dtype=np.float64)
    noise = np.zeros(n_matches, dtype=np.float64)
    home_idx = np.empty(n_matches, dtype=np.int16)
    away_idx = np.empty(n_matches, dtype=np.int16)

    for m, (h, a, lub_t) in enumerate(fixtures):
        home_idx[m] = h
        away_idx[m] = a
        code = TEAM_ORDER[h]
        th_home[m] = theta_base[h] + hta_for(code, lub_t)
        th_away[m] = theta_base[a]
        noise[m] = track_noise_for(code)

    # Expand match-by-match so match-form / RT stay independent per season×match
    print(f"Symulacja {n_seasons} symulacji × {n_matches} meczów = {n_seasons * n_matches:,} meczów…")
    hp = np.empty((n_seasons, n_matches), dtype=np.float64)
    ap = np.empty((n_seasons, n_matches), dtype=np.float64)
    for m in range(n_matches):
        th_h = np.broadcast_to(th_home[m][None, :], (n_seasons, 7)).copy()
        th_a = np.broadcast_to(th_away[m][None, :], (n_seasons, 7)).copy()
        nz = np.full(n_seasons, noise[m], dtype=np.float64)
        hp[:, m], ap[:, m] = simulate_matches_batch(th_h, th_a, nz, rng)

    return _finalize_season_from_match_points(
        hp, ap, home_idx, away_idx, theta_base, n_seasons, rng
    )


def _simulate_seasons_with_injuries(
    theta_roster: np.ndarray,
    p_injury: np.ndarray,
    r_raw: np.ndarray,
    n_seasons: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    n_teams = 8
    top3 = _top3_mask(r_raw)
    rounds = build_fixture_rounds()

    unavail = np.zeros((n_seasons, n_teams, N_ROSTER), dtype=np.int16)
    zz_flag = np.zeros((n_seasons, n_teams, N_ROSTER), dtype=bool)

    rs_pts = np.zeros((n_seasons, n_teams), dtype=np.float64)
    race_for = np.zeros((n_seasons, n_teams), dtype=np.float64)
    race_against = np.zeros((n_seasons, n_teams), dtype=np.float64)
    pair_home_pts = np.zeros((n_seasons, n_teams, n_teams), dtype=np.float64)
    pair_away_pts = np.zeros((n_seasons, n_teams, n_teams), dtype=np.float64)

    print(
        f"Symulacja Z KONTUZJAMI: {n_seasons} × 56 meczów "
        f"(14 kolejek, USE_INJURIES=True)…"
    )

    for rnd in rounds:
        roll_injuries(unavail, zz_flag, p_injury, rng)

        for h, a, lub_t in rnd:
            th_h, map_h = apply_theta_with_injuries(
                theta_roster, unavail, zz_flag, top3, np.full(n_seasons, h), home=True
            )
            th_a, map_a = apply_theta_with_injuries(
                theta_roster, unavail, zz_flag, top3, np.full(n_seasons, a), home=False
            )
            code = TEAM_ORDER[h] if h < len(TEAM_ORDER) else ""
            th_h = th_h.copy()
            th_h[:, :7] = th_h[:, :7] + hta_for(code, lub_t)
            nz = np.full(n_seasons, track_noise_for(code), dtype=np.float64)
            # unavailable masks for RT (slots with muted theta / injury)
            un_h = unavail[:, h, :] > 0
            un_a = unavail[:, a, :] > 0
            hp, ap = simulate_matches_batch(
                th_h,
                th_a,
                nz,
                rng,
                map_h,
                map_a,
                unavailable_home=un_h,
                unavailable_away=un_a,
            )

            hw = hp > ap
            aw = ap > hp
            dr = hp == ap
            rs_pts[:, h] += 2.0 * hw + 1.0 * dr
            rs_pts[:, a] += 2.0 * aw + 1.0 * dr
            race_for[:, h] += hp
            race_for[:, a] += ap
            race_against[:, h] += ap
            race_against[:, a] += hp
            pair_home_pts[:, h, a] = hp
            pair_away_pts[:, h, a] = ap

        tick_injuries(unavail, zz_flag)

    for i in range(n_teams):
        for j in range(i + 1, n_teams):
            agg_i = pair_home_pts[:, i, j] + pair_away_pts[:, j, i]
            agg_j = pair_away_pts[:, i, j] + pair_home_pts[:, j, i]
            rs_pts[:, i] += (agg_i > agg_j).astype(np.float64)
            rs_pts[:, j] += (agg_j > agg_i).astype(np.float64)

    race_diff = race_for - race_against
    rank_key = rs_pts * 1e9 + race_diff * 1e3 + race_for
    rs_order = np.argsort(-rank_key, axis=1)

    # Playoffs: roll injuries before each two-leg series block
    return _playoffs_with_optional_injuries(
        theta_roster,
        rs_order,
        rs_pts,
        n_seasons,
        rng,
        unavail,
        zz_flag,
        p_injury,
        r_raw,
        use_injuries=True,
    )


def _finalize_season_from_match_points(
    hp: np.ndarray,
    ap: np.ndarray,
    home_idx: np.ndarray,
    away_idx: np.ndarray,
    theta_base: np.ndarray,
    n_seasons: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    n_teams = 8
    n_matches = len(home_idx)
    rs_pts = np.zeros((n_seasons, n_teams), dtype=np.float64)
    race_for = np.zeros((n_seasons, n_teams), dtype=np.float64)
    race_against = np.zeros((n_seasons, n_teams), dtype=np.float64)

    for m in range(n_matches):
        h, a = int(home_idx[m]), int(away_idx[m])
        h_score, a_score = hp[:, m], ap[:, m]
        hw, aw, dr = h_score > a_score, a_score > h_score, h_score == a_score
        rs_pts[:, h] += 2.0 * hw + 1.0 * dr
        rs_pts[:, a] += 2.0 * aw + 1.0 * dr
        race_for[:, h] += h_score
        race_for[:, a] += a_score
        race_against[:, h] += a_score
        race_against[:, a] += h_score

    for i in range(n_teams):
        for j in range(i + 1, n_teams):
            m_ij = m_ji = None
            for m in range(n_matches):
                if home_idx[m] == i and away_idx[m] == j:
                    m_ij = m
                elif home_idx[m] == j and away_idx[m] == i:
                    m_ji = m
            agg_i = hp[:, m_ij] + ap[:, m_ji]
            agg_j = ap[:, m_ij] + hp[:, m_ji]
            rs_pts[:, i] += (agg_i > agg_j).astype(np.float64)
            rs_pts[:, j] += (agg_j > agg_i).astype(np.float64)

    race_diff = race_for - race_against
    rank_key = rs_pts * 1e9 + race_diff * 1e3 + race_for
    rs_order = np.argsort(-rank_key, axis=1)

    theta_po = theta_base if theta_base.shape[1] == 7 else theta_base[:, :7]
    return _playoffs_with_optional_injuries(
        theta_po,
        rs_order,
        rs_pts,
        n_seasons,
        rng,
        None,
        None,
        None,
        None,
        use_injuries=False,
    )


def _playoffs_with_optional_injuries(
    theta_base: np.ndarray,
    rs_order: np.ndarray,
    rs_pts: np.ndarray,
    n_seasons: int,
    rng: np.random.Generator,
    unavail: np.ndarray | None,
    zz_flag: np.ndarray | None,
    p_injury: np.ndarray | None,
    r_raw: np.ndarray | None,
    use_injuries: bool,
) -> dict[str, np.ndarray]:
    n_teams = 8
    final_place = np.empty((n_seasons, n_teams), dtype=np.int16)
    top3 = _top3_mask(r_raw) if (use_injuries and r_raw is not None) else None

    def match_lineups(home_teams: np.ndarray, away_teams: np.ndarray, lub_t: int):
        n = home_teams.shape[0]
        if not use_injuries:
            th_h = theta_base[home_teams].copy()
            th_a = theta_base[away_teams].copy()
            nz = np.empty(n, dtype=np.float64)
            for i in range(n):
                code = TEAM_ORDER[int(home_teams[i])]
                th_h[i, :7] = th_h[i, :7] + hta_for(code, lub_t)
                nz[i] = track_noise_for(code)
            return th_h, th_a, nz, None, None, None, None

        assert unavail is not None and zz_flag is not None and top3 is not None
        th_h, map_h = apply_theta_with_injuries(
            theta_base, unavail, zz_flag, top3, home_teams, home=True
        )
        th_a, map_a = apply_theta_with_injuries(
            theta_base, unavail, zz_flag, top3, away_teams, home=False
        )
        th_h = th_h.copy()
        nz = np.empty(n, dtype=np.float64)
        for i in range(n):
            code = TEAM_ORDER[int(home_teams[i])]
            th_h[i, :7] = th_h[i, :7] + hta_for(code, lub_t)
            nz[i] = track_noise_for(code)
        un_h = unavail[np.arange(n), home_teams] > 0
        un_a = unavail[np.arange(n), away_teams] > 0
        return th_h, th_a, nz, map_h, map_a, un_h, un_a

    def two_leg(team_a: np.ndarray, team_b: np.ndarray, seed_offset: int):
        if use_injuries:
            assert unavail is not None and zz_flag is not None and p_injury is not None
            roll_injuries(unavail, zz_flag, p_injury, rng)

        th_h1, th_a1, nz1, map_h1, map_a1, un_h1, un_a1 = match_lineups(team_b, team_a, 4)
        rng1 = np.random.default_rng(RNG_SEED + seed_offset)
        h1, a1 = simulate_matches_batch(
            th_h1, th_a1, nz1, rng1, map_h1, map_a1, un_h1, un_a1
        )
        if use_injuries:
            tick_injuries(unavail, zz_flag)
            roll_injuries(unavail, zz_flag, p_injury, rng)

        th_h2, th_a2, nz2, map_h2, map_a2, un_h2, un_a2 = match_lineups(team_a, team_b, 5)
        rng2 = np.random.default_rng(RNG_SEED + seed_offset + 17)
        h2, a2 = simulate_matches_batch(
            th_h2, th_a2, nz2, rng2, map_h2, map_a2, un_h2, un_a2
        )
        if use_injuries:
            tick_injuries(unavail, zz_flag)

        agg_a = a1 + h2
        agg_b = h1 + a2
        a_wins = (agg_a > agg_b) | (agg_a == agg_b)
        return np.where(a_wins, team_a, team_b), np.where(a_wins, team_b, team_a)

    s1, s2, s3, s4 = rs_order[:, 0], rs_order[:, 1], rs_order[:, 2], rs_order[:, 3]
    s5, s6, s7, s8 = rs_order[:, 4], rs_order[:, 5], rs_order[:, 6], rs_order[:, 7]

    w14, l14 = two_leg(s1, s4, 100)
    w23, l23 = two_leg(s2, s3, 200)

    rs_rank = np.empty((n_seasons, n_teams), dtype=np.int16)
    rs_rank[np.arange(n_seasons)[:, None], rs_order] = np.arange(8)

    def better_seed(ta, tb):
        a_better = rs_rank[np.arange(n_seasons), ta] < rs_rank[np.arange(n_seasons), tb]
        return np.where(a_better, ta, tb), np.where(a_better, tb, ta)

    f_a, f_b = better_seed(w14, w23)
    gold, silver = two_leg(f_a, f_b, 300)
    t_a, t_b = better_seed(l14, l23)
    bronze, fourth = two_leg(t_a, t_b, 400)
    w58, l58 = two_leg(s5, s8, 500)
    w67, l67 = two_leg(s6, s7, 600)
    d_a, d_b = better_seed(l58, l67)
    seventh, eighth = two_leg(d_a, d_b, 700)
    p5, p6 = better_seed(w58, w67)

    final_place[np.arange(n_seasons), gold] = 1
    final_place[np.arange(n_seasons), silver] = 2
    final_place[np.arange(n_seasons), bronze] = 3
    final_place[np.arange(n_seasons), fourth] = 4
    final_place[np.arange(n_seasons), p5] = 5
    final_place[np.arange(n_seasons), p6] = 6
    final_place[np.arange(n_seasons), seventh] = 7
    final_place[np.arange(n_seasons), eighth] = 8

    return {
        "rs_points": rs_pts,
        "final_place": final_place,
        "gold": (final_place == 1).astype(np.float64),
        "medal": (final_place <= 3).astype(np.float64),
        "playoff": (final_place <= 4).astype(np.float64),
        "barez": (final_place == 7).astype(np.float64),
        "relegated": (final_place == 8).astype(np.float64),
    }


# ---------------------------------------------------------------------------
# 5. Results table + heatmap
# ---------------------------------------------------------------------------
def export_results(
    team_names: dict[str, str],
    results: dict[str, np.ndarray],
) -> pd.DataFrame:
    rows = []
    for ti, code in enumerate(TEAM_ORDER):
        rows.append(
            {
                "Kod": code,
                "Drużyna": team_names[code],
                "Śr. pkt runda zasadnicza": round(float(results["rs_points"][:, ti].mean()), 2),
                "% Play-off (Top 4)": round(100 * float(results["playoff"][:, ti].mean()), 1),
                "% Złoto": round(100 * float(results["gold"][:, ti].mean()), 1),
                "% Medal (Top 3)": round(100 * float(results["medal"][:, ti].mean()), 1),
                "% Baraż (7.)": round(100 * float(results["barez"][:, ti].mean()), 1),
                "% Spadek (8.)": round(100 * float(results["relegated"][:, ti].mean()), 1),
            }
        )
    out = pd.DataFrame(rows).sort_values(
        "Śr. pkt runda zasadnicza", ascending=False
    ).reset_index(drop=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    return out


def plot_heatmap(team_names: dict[str, str], final_place: np.ndarray) -> None:
    """Heatmap: P(place=1..8) for each team."""
    mat = np.zeros((8, 8), dtype=np.float64)
    for ti in range(8):
        for place in range(1, 9):
            mat[ti, place - 1] = (final_place[:, ti] == place).mean() * 100.0

    order = np.argsort(-mat[:, 0])
    mat = mat[order]
    labels = [f"{TEAM_ORDER[i]}\n{team_names[TEAM_ORDER[i]].split()[-1]}" for i in order]

    plt.figure(figsize=(10, 6.5))
    sns.heatmap(
        mat,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        xticklabels=[str(p) for p in range(1, 9)],
        yticklabels=labels,
        vmin=0,
        vmax=max(40, mat.max()),
        cbar_kws={"label": "% szans"},
    )
    plt.xlabel("Miejsce końcowe")
    plt.ylabel("Drużyna")
    inj = "z kontuzjami" if USE_INJURIES else "bez kontuzji"
    plt.title(f"PGE Ekstraliga 2027 - prognoza Monte Carlo (10 000, {inj})")
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=160)
    plt.close()
    print(f"Zapisano wykres: {OUT_PNG}")


# ---------------------------------------------------------------------------
# Verification helpers
# ---------------------------------------------------------------------------
def measure_mean_match_margin(
    theta: np.ndarray,
    fixtures: list[tuple[int, int, int]],
    n_reps: int,
    rng: np.random.Generator,
    use_rt: bool,
) -> float:
    """Mean absolute race-point margin over fixtures × n_reps (no injuries)."""
    th7 = theta[:, :7]
    margins: list[float] = []
    for h, a, lub_t in fixtures:
        code = TEAM_ORDER[h]
        th_h = np.broadcast_to(
            (th7[h] + hta_for(code, lub_t))[None, :], (n_reps, 7)
        ).copy()
        th_a = np.broadcast_to(th7[a][None, :], (n_reps, 7)).copy()
        nz = np.full(n_reps, track_noise_for(code), dtype=np.float64)
        hp, ap = simulate_matches_batch(
            th_h, th_a, nz, rng, use_match_form=USE_MATCH_FORM, use_rt=use_rt
        )
        margins.append(float(np.mean(np.abs(hp - ap))))
    return float(np.mean(margins))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 64)
    print("PGE Ekstraliga 2027 - symulacja Monte Carlo")
    print(
        f"USE_INJURIES={USE_INJURIES}  FORM={USE_MATCH_FORM}  "
        f"RT={USE_TACTICAL_RESERVE}  CALIB={USE_THETA_CALIBRATION}  "
        f"TRACK_HTA={USE_TRACK_HTA}"
    )
    print("=" * 64)

    load_track_hta()
    team_names, theta, r_raw, p_inj, _riders, _inj_df = load_lineups(XLSX)
    fixtures = build_fixtures()
    rng = np.random.default_rng(RNG_SEED)

    # --- SoS calibration ---
    calib_err_note = "wyłączona"
    if USE_THETA_CALIBRATION:
        print("\n=== Kalibracja theta (Strength of Schedule) ===")
        theta = calibrate_thetas(
            theta,
            r_raw,
            n_iters=CALIB_ITERS,
            sims_per_iter=CALIB_SIMS,
            lr=CALIB_LR,
            rng=np.random.default_rng(RNG_SEED + 7),
        )
        calib_err_note = "patrz log powyżej"

    # --- A/B: mean match margin ± RT ---
    print("\n=== Weryfikacja: średnia |różnica pkt| (RT off vs on) ===")
    n_margin_reps = 200
    rng_m = np.random.default_rng(RNG_SEED + 11)
    margin_off = measure_mean_match_margin(
        theta, fixtures, n_margin_reps, rng_m, use_rt=False
    )
    rng_m = np.random.default_rng(RNG_SEED + 11)
    margin_on = measure_mean_match_margin(
        theta, fixtures, n_margin_reps, rng_m, use_rt=True
    )
    print(f"  bez RT : {margin_off:.3f}")
    print(f"  z RT   : {margin_on:.3f}  (Δ={margin_on - margin_off:+.3f})")

    # --- Full Monte Carlo ---
    t0 = time.perf_counter()
    results = simulate_seasons(
        theta,
        fixtures,
        N_SEASONS,
        rng,
        p_injury=p_inj,
        r_raw=r_raw,
        use_injuries=USE_INJURIES,
    )
    dt = time.perf_counter() - t0
    print(f"\nCzas {N_SEASONS} sezonów: {dt:.2f} s")
    print(f"Kalibracja theta: {calib_err_note}")
    print(f"Śr. |margin| bez RT={margin_off:.3f}, z RT={margin_on:.3f}")

    table = export_results(team_names, results)
    print("\n=== Tabela zbiorcza ===")
    print(table.to_string(index=False))
    print(f"\nZapisano CSV: {OUT_CSV}")

    plot_heatmap(team_names, results["final_place"])
    print("Gotowe.")


if __name__ == "__main__":
    main()
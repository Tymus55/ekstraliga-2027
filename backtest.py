#!/usr/bin/env python3
"""
Match-level backtest for the PGE Ekstraliga Monte Carlo heat simulator.

Input CSV columns (required):
  home_team, away_team, home_pts, away_pts

Team codes: TOR/WRO/LUB/ZIE/BYD/GOR/GRU/LES (or full Polish names).

Example:
  python backtest.py --matches matches_hist.csv --sims 1000
  python backtest.py --matches matches_hist.csv --optimize --metric rmse
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

import simulate_ekstraliga_2027 as sim

BASE = Path(__file__).resolve().parent

# Loose name → club code
_NAME_TO_CODE = {
    "TOR": "TOR",
    "TORUŃ": "TOR",
    "TORUN": "TOR",
    "KS APATOR TORUŃ": "TOR",
    "APATOR": "TOR",
    "WRO": "WRO",
    "WROCŁAW": "WRO",
    "WROCLAW": "WRO",
    "BETARD SPARTA WROCŁAW": "WRO",
    "SPARTA": "WRO",
    "LUB": "LUB",
    "LUBLIN": "LUB",
    "MOTOR LUBLIN": "LUB",
    "MOTOR": "LUB",
    "ZIE": "ZIE",
    "ZIELONA GÓRA": "ZIE",
    "ZIELONA GORA": "ZIE",
    "FALUBAZ": "ZIE",
    "BYD": "BYD",
    "BYDGOSZCZ": "BYD",
    "POLONIA BYDGOSZCZ": "BYD",
    "POLONIA": "BYD",
    "GOR": "GOR",
    "GORZÓW": "GOR",
    "GORZOW": "GOR",
    "STAL GORZÓW": "GOR",
    "STAL": "GOR",
    "GRU": "GRU",
    "GRUDZIĄDZ": "GRU",
    "GRUDZIADZ": "GRU",
    "GKM": "GRU",
    "LES": "LES",
    "LESZNO": "LES",
    "FOGO UNIA LESZNO": "LES",
    "UNIA": "LES",
}


def resolve_team(raw: str) -> str:
    key = str(raw).strip().upper()
    if key in _NAME_TO_CODE:
        return _NAME_TO_CODE[key]
    for needle, code in _NAME_TO_CODE.items():
        if needle in key:
            return code
    raise KeyError(f"Nieznana drużyna: {raw!r}")


def load_matches(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    need = ["home_team", "away_team", "home_pts", "away_pts"]
    rename = {}
    for n in need:
        if n not in cols:
            # Polish aliases
            alts = {
                "home_team": ["gospodarz", "home", "host"],
                "away_team": ["gość", "gosc", "away", "visitor"],
                "home_pts": ["pkt_home", "home_score", "wynik_gosp"],
                "away_pts": ["pkt_away", "away_score", "wynik_gosc"],
            }
            found = None
            for a in alts.get(n, []):
                if a in cols:
                    found = cols[a]
                    break
            if found is None:
                raise ValueError(f"Brak kolumny {n} w {path}")
            rename[found] = n
        else:
            rename[cols[n]] = n
    out = df.rename(columns=rename)[need].copy()
    out["home_code"] = out["home_team"].map(resolve_team)
    out["away_code"] = out["away_team"].map(resolve_team)
    out["home_pts"] = pd.to_numeric(out["home_pts"], errors="coerce")
    out["away_pts"] = pd.to_numeric(out["away_pts"], errors="coerce")
    out = out.dropna(subset=["home_pts", "away_pts"]).reset_index(drop=True)
    return out


def _code_index(code: str) -> int:
    return sim.TEAM_ORDER.index(code)


def simulate_match_distribution(
    theta: np.ndarray,
    home_code: str,
    away_code: str,
    n_sims: int,
    rng: np.random.Generator,
    lub_home_match_no: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (home_pts, away_pts) arrays of length n_sims."""
    hi, ai = _code_index(home_code), _code_index(away_code)
    th7 = theta[:, :7]
    th_h = np.broadcast_to(
        (th7[hi] + sim.hta_for(home_code, lub_home_match_no))[None, :],
        (n_sims, 7),
    ).copy()
    th_a = np.broadcast_to(th7[ai][None, :], (n_sims, 7)).copy()
    nz = np.full(n_sims, sim.track_noise_for(home_code), dtype=np.float64)
    return sim.simulate_matches_batch(th_h, th_a, nz, rng)


def evaluate_matches(
    matches: pd.DataFrame,
    theta: np.ndarray,
    n_sims: int = 1000,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """
    For each historical match, run n_sims Monte Carlo reps and aggregate:
      Brier (home win), RMSE/MAE of margin, log-loss (H/D/A ternary).
    """
    rng = rng or np.random.default_rng(sim.RNG_SEED)
    eps = 1e-12
    brier_sum = 0.0
    logloss_sum = 0.0
    pred_margins: list[float] = []
    act_margins: list[float] = []
    n = len(matches)

    for _, row in matches.iterrows():
        hp, ap = simulate_match_distribution(
            theta,
            row["home_code"],
            row["away_code"],
            n_sims,
            rng,
        )
        p_home = float(np.mean(hp > ap))
        p_away = float(np.mean(ap > hp))
        p_draw = float(np.mean(hp == ap))
        s = p_home + p_away + p_draw
        p_home, p_away, p_draw = p_home / s, p_away / s, p_draw / s

        actual_h = float(row["home_pts"])
        actual_a = float(row["away_pts"])
        y_home = 1.0 if actual_h > actual_a else 0.0
        brier_sum += (p_home - y_home) ** 2

        if actual_h > actual_a:
            logloss_sum += -math.log(max(p_home, eps))
        elif actual_a > actual_h:
            logloss_sum += -math.log(max(p_away, eps))
        else:
            logloss_sum += -math.log(max(p_draw, eps))

        pred_margins.append(float(np.mean(hp - ap)))
        act_margins.append(actual_h - actual_a)

    pred = np.asarray(pred_margins, dtype=np.float64)
    act = np.asarray(act_margins, dtype=np.float64)
    err = pred - act
    return {
        "n_matches": float(n),
        "brier": brier_sum / max(n, 1),
        "log_loss": logloss_sum / max(n, 1),
        "rmse": float(np.sqrt(np.mean(err**2))) if n else 0.0,
        "mae": float(np.mean(np.abs(err))) if n else 0.0,
        "mean_pred_margin": float(np.mean(pred)) if n else 0.0,
    }


def optimize_params(
    matches: pd.DataFrame,
    theta: np.ndarray,
    n_sims: int = 400,
    metric: str = "rmse",
    seed: int = 2027,
) -> dict[str, float]:
    """
    Fit HTA_base, SIGMA_FORM, track_noise (default / BYD scale) via scipy.optimize.
    Minimizes RMSE or Brier on the match set.
    """
    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise SystemExit(
            "scipy jest wymagane do --optimize (pip install scipy)"
        ) from exc

    metric = metric.lower()
    if metric not in {"rmse", "brier", "mae", "log_loss"}:
        raise ValueError(f"Nieznana metryka: {metric}")

    # Snapshot globals we will mutate
    hta0 = float(sim.HTA_DEFAULT)
    form0 = float(sim.SIGMA_FORM)
    noise0 = float(sim.TRACK_NOISE_DEFAULT)
    byd0 = float(sim.TRACK_NOISE_BYD)
    track_hta0 = dict(sim.TRACK_HTA)

    x0 = np.array([hta0, form0, noise0], dtype=np.float64)
    bounds = [(0.05, 0.40), (0.0, 0.50), (0.70, 1.40)]

    def apply_x(x: np.ndarray) -> None:
        hta, form, noise = float(x[0]), float(x[1]), float(x[2])
        sim.HTA_DEFAULT = hta
        sim.SIGMA_FORM = form
        sim.TRACK_NOISE_DEFAULT = noise
        # keep BYD premium relative to default
        sim.TRACK_NOISE_BYD = noise * (byd0 / max(noise0, 1e-9))
        # shift all TRACK_HTA by (hta - hta0) so per-track structure stays
        delta = hta - hta0
        for k in list(sim.TRACK_HTA.keys()):
            if k == "LUB":
                continue
            sim.TRACK_HTA[k] = track_hta0.get(k, hta0) + delta

    def objective(x: np.ndarray) -> float:
        apply_x(x)
        rng = np.random.default_rng(seed)
        m = evaluate_matches(matches, theta, n_sims=n_sims, rng=rng)
        return float(m[metric])

    print(f"Optymalizacja ({metric}) start x0={x0} …")
    res = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 40, "ftol": 1e-4},
    )
    apply_x(res.x)
    final = evaluate_matches(
        matches, theta, n_sims=n_sims, rng=np.random.default_rng(seed)
    )
    out = {
        "HTA_base": float(res.x[0]),
        "SIGMA_FORM": float(res.x[1]),
        "track_noise": float(res.x[2]),
        "TRACK_NOISE_BYD": float(sim.TRACK_NOISE_BYD),
        "success": float(res.success),
        **{f"final_{k}": v for k, v in final.items() if k != "n_matches"},
    }

    # restore unless caller wants to keep — we leave optimized values applied
    print("Optymalne parametry:")
    for k, v in out.items():
        print(f"  {k}: {v}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Backtest meczowy PGE Ekstraliga MC")
    ap.add_argument(
        "--matches",
        type=Path,
        required=True,
        help="CSV: home_team,away_team,home_pts,away_pts",
    )
    ap.add_argument("--sims", type=int, default=1000, help="Powtórzeń MC na mecz")
    ap.add_argument("--xlsx", type=Path, default=sim.XLSX, help="Składy → theta")
    ap.add_argument("--optimize", action="store_true", help="Dobór HTA/FORM/noise")
    ap.add_argument(
        "--metric",
        default="rmse",
        choices=["rmse", "brier", "mae", "log_loss"],
        help="Metryka do optymalizacji",
    )
    ap.add_argument("--seed", type=int, default=sim.RNG_SEED)
    args = ap.parse_args()

    sim.load_track_hta()
    # Injuries / RT optional noise off for clean match scoring backtest defaults
    # (form stays on — it's a calibrated variance term)
    print("Ładowanie składów → theta…")
    _names, theta, _r, _p, _riders, _inj = sim.load_lineups(args.xlsx)
    matches = load_matches(args.matches)
    print(f"Mecze w backteście: {len(matches)}")

    if args.optimize:
        optimize_params(
            matches,
            theta,
            n_sims=min(args.sims, 500),
            metric=args.metric,
            seed=args.seed,
        )
    else:
        metrics = evaluate_matches(
            matches,
            theta,
            n_sims=args.sims,
            rng=np.random.default_rng(args.seed),
        )
        print("\n=== Metryki backtestu ===")
        for k, v in metrics.items():
            print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()

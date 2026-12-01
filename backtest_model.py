#!/usr/bin/env python3
"""
Backtest the Ekstraliga Monte Carlo model on seasons 2015–2026.

Data: Polish Speedway Database (speedway.com.pl) — Ekstraliga + 1 liga.
For season Y: lineups = riders who actually rode in Y; ratings from Y-1 / Y-2.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import simulate_ekstraliga_2027 as sim
from simulate_ekstraliga_2027 import (
    HTA_DEFAULT,
    H_EXPECTED,
    K_PRIOR,
    MU_BY_POS,
    N_ROSTER,
    P0_INJURY,
    TARGET_AVG,
    TRACK_NOISE_BYD,
    TRACK_NOISE_DEFAULT,
    W25,
    W26,
    hta_lub,
    simulate_matches_batch,
)

OUT = Path(__file__).resolve().parent
CACHE = OUT / "historical"
CACHE.mkdir(exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (compatible; ekstraliga-backtest/1.0)"}
PROMO = 0.78
N_SEASONS = 3_000
RNG_SEED = 2027
MIN_RIDES_LINEUP = 20
USE_INJURIES = True
YEARS_LEAGUE = list(range(2013, 2027))  # priors need 2013–14
BACKTEST_YEARS = list(range(2015, 2027))

POS_ORDER = [
    "Senior 1",
    "Senior 2",
    "Senior 3",
    "Senior 4",
    "U24 / Kevlar",
    "Junior 1",
    "Junior 2",
]


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=45) as resp:
        return resp.read().decode("utf-8", "ignore")


def _fnum(v) -> float | None:
    if v is None:
        return None
    s = str(v).strip().replace(",", ".").replace("+", "")
    if s in {"", "-", "–"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _clean_team(name: str) -> str:
    name = re.sub(
        r"\b(CHAMPION|NEWCOMER|RELEGATED|PROMOTED|MISTRZ|BENIAMINEK|SPADEK)\b",
        "",
        name,
        flags=re.I,
    )
    return " ".join(name.split())


def _parse_rider_label(text: str) -> str:
    # "Laguta A. Laguta Artem" → "Laguta Artem" if duplicated; else full text
    text = " ".join(text.split())
    m = re.match(r"^.+?\.\s+(.+)$", text)
    return m.group(1) if m else text


def parse_league_page(html: str, year: int, league: str) -> dict:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    tables = soup.select("table")

    final = []
    if tables:
        for tr in tables[0].select("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            if len(cells) >= 2 and cells[0].isdigit():
                note = cells[2] if len(cells) > 2 else ""
                final.append(
                    {
                        "place": int(cells[0]),
                        "team": _clean_team(cells[1]),
                        "note": note,
                        "gold": "GOLD" in note.upper() or "ZŁOT" in note.upper(),
                        "silver": "SILVER" in note.upper() or "SREBR" in note.upper(),
                        "bronze": "BRONZE" in note.upper() or "BRĄZ" in note.upper(),
                        "relegated": "RELEGAT" in note.upper() or "SPADEK" in note.upper(),
                    }
                )

    rs = []
    if len(tables) > 1:
        for tr in tables[1].select("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            if len(cells) >= 8 and cells[0].isdigit():
                rs.append(
                    {
                        "rs_place": int(cells[0]),
                        "team": _clean_team(cells[1]),
                        "M": _fnum(cells[2]),
                        "W": _fnum(cells[3]),
                        "D": _fnum(cells[4]),
                        "L": _fnum(cells[5]),
                        "B": _fnum(cells[6]),
                        "Pts": _fnum(cells[7]),
                        "diff": _fnum(cells[8]) if len(cells) > 8 else None,
                    }
                )

    riders = []
    for t in tables:
        rows = t.select("tr")
        if not rows:
            continue
        head = [c.get_text(" ", strip=True) for c in rows[0].find_all(["th", "td"])]
        if "Avg" not in head:
            continue
        for tr in rows[1:]:
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            if len(cells) < 16:
                continue
            # ranked rows: idx, name, team, age, M, R, ..., Pts, BP, Avg
            # unranked: '', name, team, ...
            if cells[0].isdigit():
                name_i, team_i, age_i = 1, 2, 3
                m_i, r_i, pts_i, bp_i, avg_i = 4, 5, 14, 15, 16
            else:
                name_i, team_i, age_i = 1, 2, 3
                m_i, r_i, pts_i, bp_i, avg_i = 4, 5, 14, 15, 16
            a = tr.find("a")
            href = a["href"] if a and a.has_attr("href") else ""
            slug = href.rstrip("/").split("/")[-1] if href else ""
            name = _parse_rider_label(cells[name_i])
            avg = _fnum(cells[avg_i] if len(cells) > avg_i else None)
            rides = _fnum(cells[r_i] if len(cells) > r_i else None)
            if not name or avg is None:
                continue
            riders.append(
                {
                    "year": year,
                    "league": league,
                    "slug": slug or name.casefold(),
                    "rider": name,
                    "team": _clean_team(cells[team_i]),
                    "age": _fnum(cells[age_i]),
                    "M": _fnum(cells[m_i]),
                    "R": rides or 0.0,
                    "Pts": _fnum(cells[pts_i]) or 0.0,
                    "BP": _fnum(cells[bp_i]) or 0.0,
                    "Avg": avg,
                }
            )
        break

    return {"year": year, "league": league, "final": final, "rs": rs, "riders": riders}


def load_or_scrape() -> tuple[pd.DataFrame, dict]:
    riders_path = CACHE / "riders_2013_2026.csv"
    meta_path = CACHE / "seasons_meta.json"

    if riders_path.exists() and meta_path.exists():
        print(f"Cache: {riders_path}")
        return pd.read_csv(riders_path), json.loads(meta_path.read_text(encoding="utf-8"))

    all_riders = []
    meta: dict[str, dict] = {}
    for year in YEARS_LEAGUE:
        for league, slug in (("Ekstraliga", "ekstraliga"), ("1 liga", "1-liga")):
            key = f"{league}:{year}"
            url = f"https://speedway.com.pl/leagues/{slug}/{year}/"
            print(f"Fetch {url}")
            html = fetch(url)
            parsed = parse_league_page(html, year, league)
            all_riders.extend(parsed["riders"])
            meta[key] = {
                "final": parsed["final"],
                "rs": parsed["rs"],
                "n_riders": len(parsed["riders"]),
            }
            time.sleep(0.35)

    df = pd.DataFrame(all_riders)
    df.to_csv(riders_path, index=False, encoding="utf-8-sig")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(df)} rider-seasons")
    return df, meta


def prior_rating(row_prev: dict | None, row_prev2: dict | None, pos: str) -> float:
    """Empirical Bayes using up to two prior seasons; 1 liga avgs scaled by PROMO."""
    mu = MU_BY_POS[pos]
    h1 = x1 = h2 = x2 = 0.0
    if row_prev is not None:
        h1 = float(row_prev["R"] or 0)
        x1 = float(row_prev["Avg"] or 0)
        if row_prev["league"] == "1 liga":
            x1 *= PROMO
    if row_prev2 is not None:
        h2 = float(row_prev2["R"] or 0)
        x2 = float(row_prev2["Avg"] or 0)
        if row_prev2["league"] == "1 liga":
            x2 *= PROMO
    # map: prev = "26", prev2 = "25"
    num = W26 * h1 * x1 + W25 * h2 * x2 + K_PRIOR * mu
    den = W26 * h1 + W25 * h2 + K_PRIOR
    return float(num / den)


def _p_injury_heats(h25: float | None, h26: float | None, pos: str) -> float:
    hexp = H_EXPECTED.get(pos, 55.0)
    a26 = 1.0 if h26 is None else float(min(h26 / hexp, 1.0))
    a25 = 1.0 if h25 is None else float(min(h25 / hexp, 1.0))
    avail = (W26 * a26 + W25 * a25) / (W26 + W25)
    m_hist = float(np.clip(1.0 + 0.8 * (0.85 - avail), 0.85, 1.45))
    return float(np.clip(P0_INJURY * m_hist, 0.015, 0.060))


def _map_team_codes(teams: list[str]) -> list[str]:
    """Map historical club names → simulator TEAM_ORDER codes (GRU/BYD/LUB special)."""
    fillers = ["TOR", "WRO", "ZIE", "GOR", "LES", "CZE", "RYB", "OST", "TAR", "PILA"]
    codes: list[str] = []
    used: set[str] = set()
    fi = 0
    for t in teams:
        if "Grudziądz" in t:
            c = "GRU"
        elif "Bydgoszcz" in t:
            c = "BYD"
        elif "Lublin" in t:
            c = "LUB"
        else:
            while fillers[fi] in used:
                fi += 1
            c = fillers[fi]
            fi += 1
        codes.append(c)
        used.add(c)
    return codes


def build_lineup_ratings(
    season_riders: pd.DataFrame,
    hist: pd.DataFrame,
    year: int,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, list[list[str]]]:
    """Return teams, theta[8,8], r_raw[8,7], p_injury[8,8], rider names."""
    teams = []
    for t in season_riders["team"].tolist():
        if t not in teams:
            teams.append(t)
    assert len(teams) == 8, f"{year}: expected 8 teams, got {teams}"

    def best_row(y: int, slug: str) -> dict | None:
        sub = hist[(hist["year"] == y) & (hist["slug"] == slug)]
        if sub.empty:
            return None
        ek = sub[sub["league"] == "Ekstraliga"]
        row = (ek if not ek.empty else sub).sort_values("R", ascending=False).iloc[0]
        return row.to_dict()

    def heats_from_prior(slug: str) -> tuple[float | None, float | None]:
        p1, p2 = best_row(year - 1, slug), best_row(year - 2, slug)
        h26 = float(p1["R"]) if p1 is not None else None
        h25 = float(p2["R"]) if p2 is not None else None
        return h25, h26

    theta = np.zeros((8, N_ROSTER), dtype=np.float64)
    r_raw = np.zeros((8, 7), dtype=np.float64)
    p_inj = np.zeros((8, N_ROSTER), dtype=np.float64)
    names: list[list[str]] = []
    r_i_all = np.zeros((8, N_ROSTER), dtype=np.float64)

    for ti, team in enumerate(teams):
        sub = season_riders[season_riders["team"] == team].copy()
        sub = sub[sub["R"] >= MIN_RIDES_LINEUP].sort_values(
            ["Avg", "R"], ascending=[False, False]
        )
        if len(sub) < 8:
            sub = season_riders[season_riders["team"] == team].sort_values(
                ["R", "Avg"], ascending=[False, False]
            ).head(14)

        seniors, u24s, juniors, rest = [], [], [], []
        for _, r in sub.iterrows():
            age = r["age"] if pd.notna(r["age"]) else 28
            if age <= 21:
                juniors.append(r)
            elif age <= 24:
                u24s.append(r)
            elif age >= 25:
                seniors.append(r)
            else:
                rest.append(r)

        slots: list = [None] * N_ROSTER
        used: set[str] = set()
        pool_s = seniors + rest + u24s + juniors
        for si in range(4):
            for cand in pool_s:
                if cand["slug"] not in used:
                    slots[si] = cand
                    used.add(cand["slug"])
                    break
        for cand in u24s + seniors + juniors + rest:
            if cand["slug"] not in used:
                slots[4] = cand
                used.add(cand["slug"])
                break
        for si in (5, 6):
            for cand in juniors + u24s + rest + seniors:
                if cand["slug"] not in used:
                    slots[si] = cand
                    used.add(cand["slug"])
                    break
        for cand in juniors + u24s + rest + seniors:
            if cand["slug"] not in used:
                slots[7] = cand
                used.add(cand["slug"])
                break

        for si in range(N_ROSTER):
            if slots[si] is None:
                for _, cand in sub.iterrows():
                    if cand["slug"] not in used:
                        slots[si] = cand
                        used.add(cand["slug"])
                        break
        # synthetic reserve if still missing
        if slots[7] is None:
            slots[7] = slots[6]

        assert all(s is not None for s in slots[:7]), f"incomplete lineup {year} {team}"

        pos_all = POS_ORDER + ["Junior rez."]
        team_names_riders = []
        for si, pos in enumerate(pos_all):
            rider = slots[si]
            prev = best_row(year - 1, rider["slug"])
            prev2 = best_row(year - 2, rider["slug"])
            r_i = prior_rating(prev, prev2, pos)
            r_i_all[ti, si] = r_i
            h25, h26 = heats_from_prior(rider["slug"])
            p_inj[ti, si] = _p_injury_heats(h25, h26, pos)
            team_names_riders.append(str(rider["rider"]))
            if si < 7:
                r_raw[ti, si] = r_i
        names.append(team_names_riders)

    # GRU-style kevlar if Grudziądz present: fatigue blend of J1/J2 into U24
    for ti, team in enumerate(teams):
        if "Grudziądz" in team:
            r_i_all[ti, 4] = 0.90 * 0.5 * (r_i_all[ti, 5] + r_i_all[ti, 6])
            r_raw[ti, 4] = r_i_all[ti, 4]

    league_avg = float(r_raw.mean())
    r_scaled = np.clip(r_i_all * (TARGET_AVG / league_avg), 0.05, 2.95)
    theta = np.log(r_scaled / (3.0 - r_scaled))
    r_raw = np.clip(r_raw * (TARGET_AVG / league_avg), 0.05, 2.95)
    return teams, theta, r_raw, p_inj, names


def build_fixtures(teams: list[str]) -> list[tuple[int, int, int]]:
    lub = next((i for i, t in enumerate(teams) if "Lublin" in t), None)
    fixtures = []
    lub_home = 0
    n = len(teams)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            lub_t = 0
            if lub is not None and i == lub:
                lub_home += 1
                lub_t = lub_home
            fixtures.append((i, j, lub_t))
    return fixtures


def simulate_seasons_generic(
    teams: list[str],
    theta_base: np.ndarray,
    fixtures: list[tuple[int, int, int]],
    n_seasons: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    n_teams = len(teams)
    n_matches = len(fixtures)
    byd = next((i for i, t in enumerate(teams) if "Bydgoszcz" in t), -1)
    lub = next((i for i, t in enumerate(teams) if "Lublin" in t), -1)

    th_home = np.zeros((n_matches, 7), dtype=np.float64)
    th_away = np.zeros((n_matches, 7), dtype=np.float64)
    noise = np.zeros(n_matches, dtype=np.float64)
    home_idx = np.empty(n_matches, dtype=np.int16)
    away_idx = np.empty(n_matches, dtype=np.int16)

    for m, (h, a, lub_t) in enumerate(fixtures):
        home_idx[m] = h
        away_idx[m] = a
        th_home[m] = theta_base[h]
        th_away[m] = theta_base[a]
        if lub is not None and h == lub and lub_t > 0:
            th_home[m] = th_home[m] + hta_lub(lub_t)
        else:
            th_home[m] = th_home[m] + HTA_DEFAULT
        noise[m] = TRACK_NOISE_BYD if h == byd else TRACK_NOISE_DEFAULT

    N = n_seasons * n_matches
    th_h = np.broadcast_to(th_home[None, :, :], (n_seasons, n_matches, 7)).reshape(N, 7).copy()
    th_a = np.broadcast_to(th_away[None, :, :], (n_seasons, n_matches, 7)).reshape(N, 7).copy()
    nz = np.broadcast_to(noise[None, :], (n_seasons, n_matches)).reshape(N)

    hp, ap = simulate_matches_batch(th_h, th_a, nz, rng)
    hp = hp.reshape(n_seasons, n_matches)
    ap = ap.reshape(n_seasons, n_matches)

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

    # Simplified playoffs like 2027 model (top4 / bottom4) — format varied historically
    final_place = np.empty((n_seasons, n_teams), dtype=np.int16)

    def two_leg(team_a, team_b, seed_offset):
        th_h1 = theta_base[team_b] + HTA_DEFAULT
        th_a1 = theta_base[team_a]
        nz1 = np.where(team_b == byd, TRACK_NOISE_BYD, TRACK_NOISE_DEFAULT).astype(np.float64)
        th_h1 = th_h1.copy()
        if lub >= 0:
            th_h1[team_b == lub] = theta_base[lub] + hta_lub(4)
        rng1 = np.random.default_rng(RNG_SEED + seed_offset)
        h1, a1 = simulate_matches_batch(th_h1, th_a1, nz1, rng1)

        th_h2 = theta_base[team_a] + HTA_DEFAULT
        th_a2 = theta_base[team_b]
        nz2 = np.where(team_a == byd, TRACK_NOISE_BYD, TRACK_NOISE_DEFAULT).astype(np.float64)
        th_h2 = th_h2.copy()
        if lub >= 0:
            th_h2[team_a == lub] = theta_base[lub] + hta_lub(5)
        rng2 = np.random.default_rng(RNG_SEED + seed_offset + 17)
        h2, a2 = simulate_matches_batch(th_h2, th_a2, nz2, rng2)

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
        "mean_rs": rs_pts.mean(axis=0),
        "p_gold": (final_place == 1).mean(axis=0),
        "p_medal": (final_place <= 3).mean(axis=0),
        "p_playoff": (final_place <= 4).mean(axis=0),
        "p_relegated": (final_place == 8).mean(axis=0),
        "mean_place": final_place.mean(axis=0),
    }


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = pd.Series(a).rank()
    rb = pd.Series(b).rank()
    return float(ra.corr(rb))


def _eval_year(
    year: int,
    teams: list[str],
    res: dict[str, np.ndarray],
    meta_final: list[dict],
    meta_rs: list[dict],
) -> dict:
    final_map = {r["team"]: r for r in meta_final}
    rs_map = {r["team"]: r for r in meta_rs}
    actual_final = np.array([final_map[t]["place"] for t in teams], dtype=float)
    actual_rs_pts = np.array(
        [rs_map[t]["Pts"] if t in rs_map else np.nan for t in teams], dtype=float
    )
    champ = next(t for t, r in final_map.items() if r["place"] == 1)
    releg = [t for t, r in final_map.items() if r.get("relegated") or r["place"] == 8]
    ci = teams.index(champ)
    p_champ = float(res["p_gold"][ci])

    actual_top4 = {t for t, r in final_map.items() if r["place"] <= 4}
    pred_top4 = {teams[i] for i in np.argsort(res["mean_place"])[:4]}
    actual_rs_top4 = {t for t, r in rs_map.items() if r["rs_place"] <= 4}
    pred_rs_top4 = {teams[i] for i in np.argsort(-res["mean_rs"])[:4]}

    y_gold = (actual_final == 1).astype(float)
    y_rel = (actual_final == 8).astype(float)
    pred_champ = teams[int(np.argmax(res["p_gold"]))]
    pred_rel = teams[int(np.argmax(res["p_relegated"]))]

    return {
        "year": year,
        "injuries": int(USE_INJURIES),
        "champion": champ,
        "p_gold_actual_champ": round(p_champ, 3),
        "pred_champion": pred_champ,
        "champ_hit": int(pred_champ == champ),
        "spearman_rs_pts": round(spearman(res["mean_rs"], actual_rs_pts), 3),
        "spearman_final": round(spearman(res["mean_place"], actual_final), 3),
        "rs_top4_hit": len(actual_rs_top4 & pred_rs_top4),
        "final_top4_hit": len(actual_top4 & pred_top4),
        "brier_gold": round(float(np.mean((res["p_gold"] - y_gold) ** 2)), 4),
        "brier_releg": round(float(np.mean((res["p_relegated"] - y_rel) ** 2)), 4),
        "pred_relegated": pred_rel,
        "actual_relegated": ", ".join(releg) if releg else teams[int(np.argmax(actual_final))],
        "releg_hit": int(pred_rel in (releg or [teams[int(np.argmax(actual_final))]])),
        "_teams": teams,
        "_res": res,
        "_actual_final": actual_final,
        "_actual_rs_pts": actual_rs_pts,
        "_rs_map": rs_map,
    }


def run_backtest() -> pd.DataFrame:
    hist, meta = load_or_scrape()
    rows = []
    original_team_order = list(sim.TEAM_ORDER)

    for year in BACKTEST_YEARS:
        key = f"Ekstraliga:{year}"
        if key not in meta or not meta[key]["final"]:
            print(f"SKIP {year}: no final table")
            continue

        season = hist[(hist["year"] == year) & (hist["league"] == "Ekstraliga")].copy()
        if season.empty:
            print(f"SKIP {year}: no riders")
            continue

        teams, theta, r_raw, p_inj, _names = build_lineup_ratings(season, hist, year)
        codes = _map_team_codes(teams)
        sim.TEAM_ORDER = codes
        rng = np.random.default_rng(RNG_SEED + year)
        mode = "Z KONTUZJAMI" if USE_INJURIES else "BEZ kontuzji"
        print(f"\n=== Backtest {year} ({N_SEASONS} seasons, {mode}) ===")
        t0 = time.perf_counter()
        if USE_INJURIES:
            raw = sim._simulate_seasons_with_injuries(
                theta, p_inj, r_raw, N_SEASONS, rng
            )
            res = {
                "rs_points": raw["rs_points"],
                "final_place": raw["final_place"],
                "mean_rs": raw["rs_points"].mean(axis=0),
                "p_gold": raw["gold"].mean(axis=0),
                "p_medal": raw["medal"].mean(axis=0),
                "p_playoff": raw["playoff"].mean(axis=0),
                "p_relegated": raw["relegated"].mean(axis=0),
                "mean_place": raw["final_place"].mean(axis=0),
            }
        else:
            fixtures = build_fixtures(teams)
            res = simulate_seasons_generic(
                teams, theta[:, :7], fixtures, N_SEASONS, rng
            )
        print(f"  done in {time.perf_counter() - t0:.1f}s")

        row = _eval_year(year, teams, res, meta[key]["final"], meta[key]["rs"])
        print(
            f"  champ {row['champion']}: P(gold)={row['p_gold_actual_champ']:.1%}  "
            f"pred={row['pred_champion']}  ρ_RS={row['spearman_rs_pts']:.2f}  "
            f"ρ_final={row['spearman_final']:.2f}  "
            f"top4 RS {row['rs_top4_hit']}/4  final {row['final_top4_hit']}/4"
        )

        detail = []
        rs_map = row.pop("_rs_map")
        actual_final = row.pop("_actual_final")
        actual_rs_pts = row.pop("_actual_rs_pts")
        row.pop("_teams")
        row.pop("_res")
        for i, t in enumerate(teams):
            detail.append(
                {
                    "year": year,
                    "team": t,
                    "actual_final": int(actual_final[i]),
                    "actual_rs": rs_map[t]["rs_place"] if t in rs_map else None,
                    "actual_rs_pts": actual_rs_pts[i],
                    "mean_rs_pred": round(float(res["mean_rs"][i]), 2),
                    "mean_place_pred": round(float(res["mean_place"][i]), 2),
                    "p_gold": round(float(res["p_gold"][i]), 3),
                    "p_medal": round(float(res["p_medal"][i]), 3),
                    "p_playoff": round(float(res["p_playoff"][i]), 3),
                    "p_relegated": round(float(res["p_relegated"][i]), 3),
                }
            )
        pd.DataFrame(detail).to_csv(
            CACHE / f"backtest_detail_{year}.csv", index=False, encoding="utf-8-sig"
        )
        rows.append(row)

    sim.TEAM_ORDER = original_team_order
    out = pd.DataFrame(rows)
    out_path = OUT / (
        "backtest_results_injuries.csv" if USE_INJURIES else "backtest_results.csv"
    )
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    out.to_csv(OUT / "backtest_results.csv", index=False, encoding="utf-8-sig")
    print(f"\nZapisano: {out_path}")
    return out


def summarize(df: pd.DataFrame) -> None:
    print("\n" + "=" * 64)
    inj = "Z KONTUZJAMI" if USE_INJURIES else "BEZ kontuzji"
    print(f"BACKTEST SUMMARY 2015–2026 ({inj})")
    print("=" * 64)
    print(df.to_string(index=False))
    print()
    n = len(df)
    print(f"Seasons: {n}")
    print(f"Champion hit rate:     {df['champ_hit'].mean():.1%}  ({df['champ_hit'].sum()}/{n})")
    print(f"Relegation hit rate:   {df['releg_hit'].mean():.1%}  ({df['releg_hit'].sum()}/{n})")
    print(f"Mean Spearman RS pts:  {df['spearman_rs_pts'].mean():.3f}")
    print(f"Mean Spearman final:   {df['spearman_final'].mean():.3f}")
    print(f"Mean RS top4 overlap:  {df['rs_top4_hit'].mean():.2f} / 4")
    print(f"Mean final top4 hit:   {df['final_top4_hit'].mean():.2f} / 4")
    print(f"Mean P(gold|champ):    {df['p_gold_actual_champ'].mean():.1%}")
    print(f"Mean Brier gold:       {df['brier_gold'].mean():.4f}  (random≈0.109)")
    print(f"Mean Brier releg:      {df['brier_releg'].mean():.4f}")
    # baseline: uniform gold brier = (1-1/8)^2/8 + 7*(0-1/8)^2/8 wait
    # one-hot vs uniform 1/8: mean (p-y)^2 = 7*(1/8)^2 + (1-1/8)^2 all averaged over 8 = ...
    print(
        "\nNote: playoffs historically sometimes had quarterfinals; "
        "sim uses fixed top4/bottom4 bracket like the 2027 model."
    )


if __name__ == "__main__":
    df = run_backtest()
    summarize(df)

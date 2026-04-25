import hashlib
import logging
import sqlite3
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st
from nba_api.stats.endpoints import leaguedashteamstats
from streamlit_autorefresh import st_autorefresh


APP_TITLE = "NBA SHARP FUND V14"
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "nba_v13_pro.db"
LOG_PATH = BASE_DIR / "nba_sharp.log"
SPORT_KEY = "basketball_nba"
DEFAULT_MIN_SCORE = 60
AUTO_REFRESH_MS = 600000
API_TIMEOUT_SECONDS = 20
SCORES_LOOKBACK_DAYS = 3
LOCAL_TZ = ZoneInfo("Europe/Berlin")

BOOKMAKER_PRIORITY = ["pinnacle", "betfair_ex", "unibet", "bet365", "draftkings", "fanduel"]
FEATURED_MARKETS = "h2h,spreads,totals"
TEAM_TOTALS_MARKET = "team_totals"

MONEYLINE = "Moneyline"
SPREADS = "Spreads"
TOTALS = "Totals"
TEAM_TOTALS = "Team Totals"

LEAGUE_AVG_RATING = 114.5
LEAGUE_AVG_PACE = 99.2
LEAGUE_AVG_TOTAL = 228.0
HOME_COURT_RATING_BONUS = 1.8
PACE_REGRESSION = 0.18
TOTAL_REGRESSION = 0.16
MONEYLINE_MARGIN_SCALE = 6.8
SPREAD_SCALE = 3.8
GAME_TOTAL_SCALE = 4.6
TEAM_TOTAL_SCALE = 3.3

DEFAULT_MARKET_ANCHOR_WEIGHT = 0.28
DEFAULT_NO_BET_EDGE = 1.2
DEFAULT_NO_BET_LINE_BUFFER = 1.0
DEFAULT_SPREAD_ANCHOR_WEIGHT = 0.20
DEFAULT_SPREAD_NO_BET_EDGE = 1.0
DEFAULT_SPREAD_NO_BET_BUFFER = 0.75
DEFAULT_TEAM_TOTAL_ANCHOR_WEIGHT = 0.24
DEFAULT_TEAM_TOTAL_NO_BET_EDGE = 1.0
DEFAULT_TEAM_TOTAL_NO_BET_BUFFER = 0.75
DEFAULT_OVER_BIAS_CORRECTION = 2.0
HISTORICAL_OVER_BIAS_FACTOR = 12.0
MAX_OVER_BIAS_CORRECTION = 6.0

TEAM_ALIASES = {
    "la lakers": "los angeles lakers",
    "los angeles lakers": "los angeles lakers",
    "la clippers": "los angeles clippers",
    "los angeles clippers": "los angeles clippers",
    "ny knicks": "new york knicks",
    "new york knicks": "new york knicks",
    "okc thunder": "oklahoma city thunder",
    "oklahoma city thunder": "oklahoma city thunder",
    "phoenix suns": "phoenix suns",
    "golden state warriors": "golden state warriors",
    "brooklyn nets": "brooklyn nets",
    "portland trail blazers": "portland trail blazers",
    "new orleans pelicans": "new orleans pelicans",
    "san antonio spurs": "san antonio spurs",
}


def get_logger(name: str = "nba_sharp") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    log_file = Path(LOG_PATH)
    file_handler = RotatingFileHandler(log_file, maxBytes=500_000, backupCount=3, encoding="utf-8")
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


LOGGER = get_logger(__name__)


class OddsApiError(RuntimeError):
    pass


def normalize_team_name(name: str) -> str:
    normalized = " ".join(name.lower().replace(".", "").split())
    return TEAM_ALIASES.get(normalized, normalized)


def get_current_nba_season(today: datetime | None = None) -> str:
    now = today or datetime.now(LOCAL_TZ)
    start_year = now.year if now.month >= 10 else now.year - 1
    end_year = (start_year + 1) % 100
    return f"{start_year}-{end_year:02d}"


def make_target_id(event_id: str, market_type: str, suffix: str) -> str:
    raw = f"{event_id}|{market_type}|{suffix}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def remove_vig_proportional(odds_1: float, odds_2: float) -> float:
    p1, p2 = 1 / odds_1, 1 / odds_2
    total = p1 + p2
    return (p1 / total) * 100


def get_calibrated_score(real_edge: float, market_type: str = MONEYLINE) -> int:
    midpoint_map = {
        MONEYLINE: 2.5,
        SPREADS: 1.75,
        TOTALS: 1.5,
        TEAM_TOTALS: 1.25,
    }
    k = 0.6
    midpoint = midpoint_map.get(market_type, 2.0)
    score = 100 * (1 / (1 + np.exp(-k * (real_edge - midpoint))))
    return int(score)


def calculate_kelly_v13(prob: float, odds: float, bankroll: float, fraction: float = 0.05) -> float:
    if odds <= 1:
        return 0.0

    b = odds - 1
    p = prob / 100
    q = 1 - p
    kelly_fraction = (b * p - q) / b
    return min(max(0.0, bankroll * kelly_fraction * fraction), bankroll * 0.03)


def logistic_probability(edge_value: float, scale: float) -> float:
    return float(100 * (1 / (1 + np.exp(-(edge_value / scale)))))


def clamp_probability(probability: float) -> float:
    return float(np.clip(probability, 1.0, 99.0))


def format_line_value(line: float | None) -> str:
    if line is None or pd.isna(line):
        return ""
    return f"{line:+.1f}"


def apply_market_anchor(model_value: float, market_line: float | None, anchor_weight: float) -> float:
    if market_line is None or pd.isna(market_line):
        return float(model_value)
    weight = float(np.clip(anchor_weight, 0.0, 1.0))
    return float((model_value * (1 - weight)) + (market_line * weight))


def apply_over_bias_correction(over_probability: float, correction_pp: float) -> float:
    return clamp_probability(over_probability - max(0.0, correction_pp))


def derive_historical_over_bias_correction(history: pd.DataFrame, market_types: tuple[str, ...]) -> float:
    if history.empty or "market_type" not in history.columns or "pick" not in history.columns:
        return 0.0

    relevant = history[
        history["market_type"].isin(market_types) & history["pick"].isin(["Over", "Under"])
    ].copy()
    if relevant.empty:
        return 0.0

    over_share = float((relevant["pick"] == "Over").mean())
    if over_share <= 0.50:
        return 0.0

    return min((over_share - 0.50) * HISTORICAL_OVER_BIAS_FACTOR, MAX_OVER_BIAS_CORRECTION / 2)


def calculate_spread_clv(entry_line: float | None, closing_line: float | None) -> float | None:
    if entry_line is None or closing_line is None or pd.isna(entry_line) or pd.isna(closing_line):
        return None
    return round(entry_line - closing_line, 2)


def estimate_game_projection(home_stats: pd.Series, away_stats: pd.Series) -> dict:
    raw_pace = (home_stats["PACE"] + away_stats["PACE"]) / 2
    pace_adj = (raw_pace * (1 - PACE_REGRESSION)) + (LEAGUE_AVG_PACE * PACE_REGRESSION)

    home_off_edge = home_stats["OFF_RATING"] - LEAGUE_AVG_RATING
    away_off_edge = away_stats["OFF_RATING"] - LEAGUE_AVG_RATING
    home_def_edge = home_stats["DEF_RATING"] - LEAGUE_AVG_RATING
    away_def_edge = away_stats["DEF_RATING"] - LEAGUE_AVG_RATING

    home_expected_rating = (
        LEAGUE_AVG_RATING
        + (0.58 * home_off_edge)
        + (0.42 * away_def_edge)
        + HOME_COURT_RATING_BONUS
    )
    away_expected_rating = LEAGUE_AVG_RATING + (0.58 * away_off_edge) + (0.42 * home_def_edge)

    projected_home_points = home_expected_rating * (pace_adj / 100)
    projected_away_points = away_expected_rating * (pace_adj / 100)
    raw_total = projected_home_points + projected_away_points
    projected_total = (raw_total * (1 - TOTAL_REGRESSION)) + (LEAGUE_AVG_TOTAL * TOTAL_REGRESSION)

    total_adjustment = projected_total - raw_total
    projected_home_points += total_adjustment / 2
    projected_away_points += total_adjustment / 2

    projected_margin = projected_home_points - projected_away_points
    home_win_prob = logistic_probability(projected_margin, MONEYLINE_MARGIN_SCALE)

    return {
        "pace": round(pace_adj, 2),
        "projected_home_points": round(projected_home_points, 2),
        "projected_away_points": round(projected_away_points, 2),
        "projected_total": round(projected_total, 2),
        "projected_margin": round(projected_margin, 2),
        "model_home_prob": round(home_win_prob, 2),
        "model_away_prob": round(100 - home_win_prob, 2),
    }


def evaluate_binary_totals_market(
    *,
    projected_points: float,
    line: float,
    market_over_prob: float,
    over_odds: float,
    under_odds: float,
    market_type: str,
    bookmaker: str | None,
    suffix_prefix: str,
    scale: float,
    anchor_weight: float,
    no_bet_edge_threshold: float,
    no_bet_line_buffer: float,
    over_bias_correction: float,
    team_name: str | None = None,
) -> tuple[dict | None, dict]:
    raw_projection = float(projected_points)
    anchored_projection = apply_market_anchor(raw_projection, line, anchor_weight)
    line_gap = anchored_projection - line

    raw_over_prob = logistic_probability(line_gap, scale)
    corrected_over_prob = apply_over_bias_correction(raw_over_prob, over_bias_correction)
    corrected_under_prob = 100 - corrected_over_prob
    market_under_prob = 100 - market_over_prob

    candidates = [
        {
            "team_name": team_name,
            "pick": "Over",
            "market_type": market_type,
            "prob": corrected_over_prob,
            "odds": over_odds,
            "edge": corrected_over_prob - market_over_prob,
            "line": line,
            "model_value": anchored_projection,
            "raw_projection": raw_projection,
            "anchored_projection": anchored_projection,
            "line_gap": line_gap,
            "model_over_prob": corrected_over_prob,
            "model_under_prob": corrected_under_prob,
            "market_over_prob": market_over_prob,
            "market_under_prob": market_under_prob,
            "over_bias_correction": over_bias_correction,
            "suffix": f"{suffix_prefix}_over_{line}",
            "bookmaker": bookmaker,
        },
        {
            "team_name": team_name,
            "pick": "Under",
            "market_type": market_type,
            "prob": corrected_under_prob,
            "odds": under_odds,
            "edge": corrected_under_prob - market_under_prob,
            "line": line,
            "model_value": anchored_projection,
            "raw_projection": raw_projection,
            "anchored_projection": anchored_projection,
            "line_gap": line_gap,
            "model_over_prob": corrected_over_prob,
            "model_under_prob": corrected_under_prob,
            "market_over_prob": market_over_prob,
            "market_under_prob": market_under_prob,
            "over_bias_correction": over_bias_correction,
            "suffix": f"{suffix_prefix}_under_{line}",
            "bookmaker": bookmaker,
        },
    ]
    best_candidate = max(candidates, key=lambda item: item["edge"])

    no_bet_reason = None
    if abs(line_gap) < no_bet_line_buffer:
        no_bet_reason = "inside_no_bet_buffer"
    elif best_candidate["edge"] < no_bet_edge_threshold:
        no_bet_reason = "edge_below_threshold"

    decision = {
        "market_type": market_type,
        "team_name": team_name,
        "decision": "No Bet" if no_bet_reason else best_candidate["pick"],
        "reason": no_bet_reason or "actionable",
        "best_edge": round(best_candidate["edge"], 2),
        "line": round(line, 2),
        "raw_projection": round(raw_projection, 2),
        "anchored_projection": round(anchored_projection, 2),
        "line_gap": round(line_gap, 2),
        "raw_over_prob": round(raw_over_prob, 2),
        "corrected_over_prob": round(corrected_over_prob, 2),
        "corrected_under_prob": round(corrected_under_prob, 2),
        "market_over_prob": round(market_over_prob, 2),
        "market_under_prob": round(market_under_prob, 2),
        "over_bias_correction": round(over_bias_correction, 2),
    }

    if no_bet_reason:
        return None, decision

    return best_candidate, decision


def evaluate_spread_market(
    *,
    projected_margin: float,
    home_line: float,
    away_line: float,
    market_home_prob: float,
    home_odds: float,
    away_odds: float,
    event: dict,
    anchor_weight: float,
    no_bet_edge_threshold: float,
    no_bet_line_buffer: float,
) -> tuple[dict | None, dict]:
    raw_projection = float(projected_margin)
    market_margin = float(-home_line)
    anchored_projection = apply_market_anchor(raw_projection, market_margin, anchor_weight)
    home_cover_gap = anchored_projection + home_line

    model_home_cover_prob = logistic_probability(home_cover_gap, SPREAD_SCALE)
    model_away_cover_prob = 100 - model_home_cover_prob
    market_away_prob = 100 - market_home_prob

    candidates = [
        {
            "team_name": event["home"],
            "pick": event["home"],
            "market_type": SPREADS,
            "prob": model_home_cover_prob,
            "odds": home_odds,
            "edge": model_home_cover_prob - market_home_prob,
            "line": home_line,
            "model_value": anchored_projection,
            "raw_projection": raw_projection,
            "anchored_projection": anchored_projection,
            "line_gap": home_cover_gap,
            "suffix": f"spread_{normalize_team_name(event['home'])}_{home_line}",
            "bookmaker": event.get("spreads_bookie"),
        },
        {
            "team_name": event["away"],
            "pick": event["away"],
            "market_type": SPREADS,
            "prob": model_away_cover_prob,
            "odds": away_odds,
            "edge": model_away_cover_prob - market_away_prob,
            "line": away_line,
            "model_value": anchored_projection,
            "raw_projection": raw_projection,
            "anchored_projection": anchored_projection,
            "line_gap": -home_cover_gap,
            "suffix": f"spread_{normalize_team_name(event['away'])}_{away_line}",
            "bookmaker": event.get("spreads_bookie"),
        },
    ]
    best_candidate = max(candidates, key=lambda item: item["edge"])

    no_bet_reason = None
    if abs(home_cover_gap) < no_bet_line_buffer:
        no_bet_reason = "inside_no_bet_buffer"
    elif best_candidate["edge"] < no_bet_edge_threshold:
        no_bet_reason = "edge_below_threshold"

    decision = {
        "market_type": SPREADS,
        "team_name": best_candidate["team_name"] if not no_bet_reason else None,
        "decision": "No Bet" if no_bet_reason else best_candidate["pick"],
        "reason": no_bet_reason or "actionable",
        "best_edge": round(best_candidate["edge"], 2),
        "line": round(best_candidate["line"], 2),
        "raw_projection": round(raw_projection, 2),
        "anchored_projection": round(anchored_projection, 2),
        "line_gap": round(best_candidate["line_gap"], 2),
        "raw_home_cover_prob": round(model_home_cover_prob, 2),
        "spread_side": (
            "No Bet"
            if no_bet_reason
            else "Home"
            if best_candidate["team_name"] == event["home"]
            else "Away"
        ),
    }

    if no_bet_reason:
        return None, decision

    return best_candidate, decision


def choose_moneyline_target(event: dict, projection: dict) -> dict | None:
    model_home_prob = projection["model_home_prob"]
    model_away_prob = projection["model_away_prob"]
    market_home_prob = event.get("mkt_home_prob")
    if market_home_prob is None or pd.isna(market_home_prob):
        return None

    market_away_prob = 100 - market_home_prob
    candidates = [
        {
            "team_name": event["home"],
            "pick": event["home"],
            "market_type": MONEYLINE,
            "prob": model_home_prob,
            "odds": event["h_odds"],
            "edge": model_home_prob - market_home_prob,
            "line": np.nan,
            "model_value": model_home_prob,
            "suffix": f"ml_{event['home']}",
            "bookmaker": event.get("moneyline_bookie"),
        },
        {
            "team_name": event["away"],
            "pick": event["away"],
            "market_type": MONEYLINE,
            "prob": model_away_prob,
            "odds": event["a_odds"],
            "edge": model_away_prob - market_away_prob,
            "line": np.nan,
            "model_value": model_away_prob,
            "suffix": f"ml_{event['away']}",
            "bookmaker": event.get("moneyline_bookie"),
        },
    ]
    best_candidate = max(candidates, key=lambda item: item["edge"])
    return best_candidate if best_candidate["edge"] > 0 else None


def choose_spread_target(
    event: dict,
    projection: dict,
    anchor_weight: float,
    no_bet_edge_threshold: float,
    no_bet_line_buffer: float,
) -> tuple[dict | None, dict | None]:
    values = [
        event.get("home_spread"),
        event.get("away_spread"),
        event.get("home_spread_odds"),
        event.get("away_spread_odds"),
        event.get("mkt_home_spread_prob"),
    ]
    if any(pd.isna(value) for value in values):
        return None, None

    return evaluate_spread_market(
        projected_margin=projection["projected_margin"],
        home_line=event["home_spread"],
        away_line=event["away_spread"],
        market_home_prob=event["mkt_home_spread_prob"],
        home_odds=event["home_spread_odds"],
        away_odds=event["away_spread_odds"],
        event=event,
        anchor_weight=anchor_weight,
        no_bet_edge_threshold=no_bet_edge_threshold,
        no_bet_line_buffer=no_bet_line_buffer,
    )


def choose_totals_target(
    event: dict,
    projection: dict,
    anchor_weight: float,
    no_bet_edge_threshold: float,
    no_bet_line_buffer: float,
    over_bias_correction: float,
) -> tuple[dict | None, dict | None]:
    total_line = event.get("total_line")
    over_odds = event.get("over_odds")
    under_odds = event.get("under_odds")
    market_over_prob = event.get("mkt_over_prob")

    if any(pd.isna(value) for value in [total_line, over_odds, under_odds, market_over_prob]):
        return None, None

    return evaluate_binary_totals_market(
        projected_points=projection["projected_total"],
        line=total_line,
        market_over_prob=market_over_prob,
        over_odds=over_odds,
        under_odds=under_odds,
        market_type=TOTALS,
        bookmaker=event.get("totals_bookie"),
        suffix_prefix="totals",
        scale=GAME_TOTAL_SCALE,
        anchor_weight=anchor_weight,
        no_bet_edge_threshold=no_bet_edge_threshold,
        no_bet_line_buffer=no_bet_line_buffer,
        over_bias_correction=over_bias_correction,
    )


def choose_team_total_targets(
    event: dict,
    projection: dict,
    anchor_weight: float,
    no_bet_edge_threshold: float,
    no_bet_line_buffer: float,
    over_bias_correction: float,
) -> list[dict]:
    team_total_quotes = event.get("team_totals") or {}
    evaluations: list[dict] = []
    team_projection_map = {
        normalize_team_name(event["home"]): projection["projected_home_points"],
        normalize_team_name(event["away"]): projection["projected_away_points"],
    }
    team_name_map = {
        normalize_team_name(event["home"]): event["home"],
        normalize_team_name(event["away"]): event["away"],
    }

    for team_key, quote in team_total_quotes.items():
        projected_team_total = team_projection_map.get(team_key)
        if projected_team_total is None:
            continue

        line = quote.get("line")
        over_odds = quote.get("over_odds")
        under_odds = quote.get("under_odds")
        market_over_prob = quote.get("mkt_over_prob")
        if any(pd.isna(value) for value in [line, over_odds, under_odds, market_over_prob]):
            continue

        candidate, decision = evaluate_binary_totals_market(
            projected_points=projected_team_total,
            line=line,
            market_over_prob=market_over_prob,
            over_odds=over_odds,
            under_odds=under_odds,
            market_type=TEAM_TOTALS,
            bookmaker=quote.get("bookmaker"),
            suffix_prefix=f"team_total_{team_key}",
            scale=TEAM_TOTAL_SCALE,
            anchor_weight=anchor_weight,
            no_bet_edge_threshold=no_bet_edge_threshold,
            no_bet_line_buffer=max(0.5, no_bet_line_buffer * 0.75),
            over_bias_correction=over_bias_correction,
            team_name=team_name_map[team_key],
        )
        evaluations.append({"candidate": candidate, "decision": decision})

    return evaluations


def build_target_record(event: dict, candidate: dict, bankroll: float, min_score: int) -> dict | None:
    score = get_calibrated_score(candidate["edge"], candidate["market_type"])
    if score < min_score:
        return None

    stake = calculate_kelly_v13(candidate["prob"], candidate["odds"], bankroll)
    target_id = make_target_id(event["event_id"], candidate["market_type"], candidate["suffix"])
    return {
        "ID": target_id,
        "EventID": event["event_id"],
        "Market": candidate["market_type"],
        "Mec": event["game"],
        "Tip": candidate["pick"],
        "TeamName": candidate["team_name"],
        "Kvota": candidate["odds"],
        "Line": candidate["line"],
        "Projection": round(candidate["model_value"], 2),
        "RawProjection": round(candidate.get("raw_projection", candidate["model_value"]), 2),
        "AnchoredProjection": round(candidate.get("anchored_projection", candidate["model_value"]), 2),
        "LineGap": round(candidate.get("line_gap", np.nan), 2),
        "BiasCorrection": round(candidate.get("over_bias_correction", 0.0), 2),
        "ModelOverProb": round(candidate.get("model_over_prob", np.nan), 2),
        "ModelUnderProb": round(candidate.get("model_under_prob", np.nan), 2),
        "MarketOverProb": round(candidate.get("market_over_prob", np.nan), 2),
        "MarketUnderProb": round(candidate.get("market_under_prob", np.nan), 2),
        "Edge": round(candidate["edge"], 2),
        "Score": score,
        "Stake": round(stake, 2),
        "Start": event["start_local"].strftime("%H:%M"),
        "Timestamp": datetime.now(LOCAL_TZ).strftime("%d.%m.%Y %H:%M:%S"),
        "Bookmaker": candidate["bookmaker"],
        "Prob": round(candidate["prob"], 2),
    }


def format_target_label(target: dict) -> str:
    if target["Market"] == MONEYLINE:
        return target["Tip"]
    if target["Market"] == SPREADS:
        return f"{target['TeamName']} {format_line_value(target['Line'])}"
    if target["Market"] == TOTALS:
        return f"{target['Tip']} {target['Line']}"
    return f"{target['TeamName']} {target['Tip']} {target['Line']}"


def calculate_price_clv(entry_odds: float | None, closing_odds: float | None) -> float | None:
    if (
        entry_odds is None
        or closing_odds is None
        or pd.isna(entry_odds)
        or pd.isna(closing_odds)
        or entry_odds <= 0
        or closing_odds <= 0
    ):
        return None
    return round(((entry_odds - closing_odds) / entry_odds) * 100, 2)


def calculate_line_clv(entry_line: float | None, closing_line: float | None, pick: str) -> float | None:
    if entry_line is None or closing_line is None or pd.isna(entry_line) or pd.isna(closing_line):
        return None
    direction = 1 if pick.lower() == "over" else -1
    return round((closing_line - entry_line) * direction, 2)


def calculate_settled_profit(result_status: str, stake: float | None, entry_odds: float | None) -> float | None:
    if stake is None or entry_odds is None or pd.isna(stake) or pd.isna(entry_odds):
        return None
    if result_status == "win":
        return round(stake * (entry_odds - 1), 2)
    if result_status == "loss":
        return round(-stake, 2)
    if result_status == "push":
        return 0.0
    return None


def grade_bet_result(
    market_type: str,
    pick: str,
    team_name: str | None,
    line: float | None,
    home_team: str,
    away_team: str,
    home_score: int,
    away_score: int,
) -> dict:
    final_total = home_score + away_score

    if market_type == MONEYLINE:
        if home_score == away_score:
            return {"result_status": "push", "team_score": None, "final_total": final_total}
        winning_team = home_team if home_score > away_score else away_team
        result_status = "win" if team_name == winning_team else "loss"
        return {"result_status": result_status, "team_score": None, "final_total": final_total}

    if market_type == SPREADS:
        if line is None or pd.isna(line) or not team_name:
            return {"result_status": "pending", "team_score": None, "final_total": final_total}
        if team_name == home_team:
            team_score = home_score
            opp_score = away_score
        elif team_name == away_team:
            team_score = away_score
            opp_score = home_score
        else:
            return {"result_status": "pending", "team_score": None, "final_total": final_total}

        spread_result = (team_score - opp_score) + line
        if spread_result == 0:
            result_status = "push"
        elif spread_result > 0:
            result_status = "win"
        else:
            result_status = "loss"
        return {"result_status": result_status, "team_score": team_score, "final_total": final_total}

    if market_type == TOTALS:
        if line is None or pd.isna(line):
            return {"result_status": "pending", "team_score": None, "final_total": final_total}
        if final_total == line:
            result_status = "push"
        elif pick == "Over":
            result_status = "win" if final_total > line else "loss"
        else:
            result_status = "win" if final_total < line else "loss"
        return {"result_status": result_status, "team_score": None, "final_total": final_total}

    if market_type == TEAM_TOTALS:
        if line is None or pd.isna(line) or not team_name:
            return {"result_status": "pending", "team_score": None, "final_total": final_total}
        if team_name == home_team:
            team_score = home_score
        elif team_name == away_team:
            team_score = away_score
        else:
            team_score = None
        if team_score is None:
            return {"result_status": "pending", "team_score": None, "final_total": final_total}
        if team_score == line:
            result_status = "push"
        elif pick == "Over":
            result_status = "win" if team_score > line else "loss"
        else:
            result_status = "win" if team_score < line else "loss"
        return {"result_status": result_status, "team_score": team_score, "final_total": final_total}

    return {"result_status": "pending", "team_score": None, "final_total": final_total}


@st.cache_resource
def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    init_db(conn)
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS bets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id TEXT UNIQUE,
            event_id TEXT,
            game TEXT,
            market_type TEXT,
            pick TEXT,
            team_name TEXT,
            line REAL,
            model_value REAL,
            entry_odds REAL,
            closing_odds REAL,
            closing_line REAL,
            clv_percent REAL,
            clv_value REAL,
            edge REAL,
            stake REAL,
            score INTEGER,
            bookmaker TEXT,
            timestamp TEXT,
            last_synced TEXT,
            result_status TEXT,
            home_score INTEGER,
            away_score INTEGER,
            final_total REAL,
            settled_profit REAL,
            settled_at TEXT
        )
        """
    )

    existing_columns = {row[1] for row in cursor.execute("PRAGMA table_info(bets)").fetchall()}
    required_columns = {
        "event_id": "TEXT",
        "market_type": "TEXT",
        "pick": "TEXT",
        "team_name": "TEXT",
        "line": "REAL",
        "model_value": "REAL",
        "closing_line": "REAL",
        "clv_value": "REAL",
        "bookmaker": "TEXT",
        "last_synced": "TEXT",
        "result_status": "TEXT",
        "home_score": "INTEGER",
        "away_score": "INTEGER",
        "final_total": "REAL",
        "settled_profit": "REAL",
        "settled_at": "TEXT",
    }
    for column_name, column_type in required_columns.items():
        if column_name not in existing_columns:
            cursor.execute(f"ALTER TABLE bets ADD COLUMN {column_name} {column_type}")

    cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_bets_game_id ON bets(game_id)")
    conn.commit()


def clear_bets(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM bets")
    conn.commit()


def has_market_history(conn: sqlite3.Connection, market_type: str) -> bool:
    row = conn.execute("SELECT 1 FROM bets WHERE market_type = ? LIMIT 1", (market_type,)).fetchone()
    return row is not None


def insert_bet(conn: sqlite3.Connection, target: dict) -> bool:
    cursor = conn.execute(
        """
        INSERT OR IGNORE INTO bets
        (
            game_id, event_id, game, market_type, pick, team_name, line, model_value,
            entry_odds, edge, stake, score, bookmaker, timestamp
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            target["ID"],
            target["EventID"],
            target["Mec"],
            target["Market"],
            target["Tip"],
            target["TeamName"],
            target["Line"],
            target["Projection"],
            target["Kvota"],
            target["Edge"],
            target["Stake"],
            target["Score"],
            target["Bookmaker"],
            target["Timestamp"],
        ),
    )
    conn.commit()
    return cursor.rowcount > 0


def fetch_history(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM bets ORDER BY id DESC", conn)


def sync_clv(
    conn: sqlite3.Connection,
    featured_events: list[dict],
    team_totals_by_event: dict[str, dict] | None = None,
) -> int:
    team_totals_by_event = team_totals_by_event or {}
    rows = conn.execute(
        """
        SELECT game_id, event_id, market_type, pick, team_name, line, entry_odds
        FROM bets
        """
    ).fetchall()
    if not rows:
        return 0

    featured_by_id = {event["event_id"]: event for event in featured_events}
    updates = []

    for row in rows:
        event = featured_by_id.get(row["event_id"])
        if not event:
            continue

        closing_odds = None
        closing_line = None
        clv_percent = None
        clv_value = None

        if row["market_type"] == MONEYLINE:
            if row["team_name"] == event["home"]:
                closing_odds = event.get("h_odds")
            elif row["team_name"] == event["away"]:
                closing_odds = event.get("a_odds")
            clv_percent = calculate_price_clv(row["entry_odds"], closing_odds)

        elif row["market_type"] == SPREADS:
            if row["team_name"] == event["home"]:
                closing_odds = event.get("home_spread_odds")
                closing_line = event.get("home_spread")
            elif row["team_name"] == event["away"]:
                closing_odds = event.get("away_spread_odds")
                closing_line = event.get("away_spread")
            clv_percent = calculate_price_clv(row["entry_odds"], closing_odds)
            clv_value = calculate_spread_clv(row["line"], closing_line)

        elif row["market_type"] == TOTALS:
            closing_line = event.get("total_line")
            if row["pick"] == "Over":
                closing_odds = event.get("over_odds")
            elif row["pick"] == "Under":
                closing_odds = event.get("under_odds")
            clv_percent = calculate_price_clv(row["entry_odds"], closing_odds)
            clv_value = calculate_line_clv(row["line"], closing_line, row["pick"])

        elif row["market_type"] == TEAM_TOTALS:
            team_quotes = team_totals_by_event.get(row["event_id"], {})
            quote = team_quotes.get(normalize_team_name(row["team_name"])) if row["team_name"] else None
            if quote:
                closing_line = quote.get("line")
                if row["pick"] == "Over":
                    closing_odds = quote.get("over_odds")
                elif row["pick"] == "Under":
                    closing_odds = quote.get("under_odds")
                clv_percent = calculate_price_clv(row["entry_odds"], closing_odds)
                clv_value = calculate_line_clv(row["line"], closing_line, row["pick"])

        updates.append(
            (
                closing_odds,
                closing_line,
                clv_percent,
                clv_value,
                datetime.now(LOCAL_TZ).strftime("%d.%m.%Y %H:%M:%S"),
                row["game_id"],
            )
        )

    conn.executemany(
        """
        UPDATE bets
        SET closing_odds = ?, closing_line = ?, clv_percent = ?, clv_value = ?, last_synced = ?
        WHERE game_id = ?
        """,
        updates,
    )
    conn.commit()
    LOGGER.info("Synced CLV snapshot for %s bets", len(updates))
    return len(updates)


def sync_results(conn: sqlite3.Connection, scored_events: list[dict]) -> int:
    rows = conn.execute(
        """
        SELECT game_id, event_id, market_type, pick, team_name, line, stake, entry_odds, result_status
        FROM bets
        WHERE result_status IS NULL OR result_status = 'pending'
        """
    ).fetchall()
    if not rows:
        return 0

    scored_by_id = {event["event_id"]: event for event in scored_events}
    updates = []

    for row in rows:
        scored_event = scored_by_id.get(row["event_id"])
        if not scored_event:
            continue

        grading = grade_bet_result(
            market_type=row["market_type"],
            pick=row["pick"],
            team_name=row["team_name"],
            line=row["line"],
            home_team=scored_event["home_team"],
            away_team=scored_event["away_team"],
            home_score=scored_event["home_score"],
            away_score=scored_event["away_score"],
        )
        updates.append(
            (
                grading["result_status"],
                scored_event["home_score"],
                scored_event["away_score"],
                grading["final_total"],
                calculate_settled_profit(grading["result_status"], row["stake"], row["entry_odds"]),
                datetime.now(LOCAL_TZ).strftime("%d.%m.%Y %H:%M:%S"),
                row["game_id"],
            )
        )

    conn.executemany(
        """
        UPDATE bets
        SET result_status = ?, home_score = ?, away_score = ?, final_total = ?, settled_profit = ?, settled_at = ?
        WHERE game_id = ?
        """,
        updates,
    )
    conn.commit()
    LOGGER.info("Synced results for %s bets", len(updates))
    return len(updates)


def _request_json(url: str, params: dict) -> dict | list:
    response = requests.get(url, params=params, timeout=API_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=3600, show_spinner=False)
def get_advanced_nba_stats():
    try:
        season = get_current_nba_season()
        raw = leaguedashteamstats.LeagueDashTeamStats(
            measure_type_detailed_defense="Advanced",
            season=season,
        )
        df = raw.get_data_frames()[0].copy()
        df["team_key"] = df["TEAM_NAME"].apply(normalize_team_name)
        return df[["TEAM_ID", "TEAM_NAME", "OFF_RATING", "DEF_RATING", "PACE", "team_key"]]
    except Exception as exc:
        LOGGER.exception("Failed to load advanced NBA stats")
        raise OddsApiError("Napredne NBA statistike nisu dostupne.") from exc


@st.cache_data(ttl=300, show_spinner=False)
def get_featured_odds(api_key: str, region: str):
    url = f"https://api.the-odds-api.com/v4/sports/{SPORT_KEY}/odds/"
    params = {
        "apiKey": api_key,
        "regions": region,
        "markets": FEATURED_MARKETS,
        "oddsFormat": "decimal",
    }

    try:
        payload = _request_json(url, params)
        now_utc = datetime.now(timezone.utc)
        events = []

        for match in payload:
            commence_time = datetime.strptime(match["commence_time"], "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=timezone.utc
            )
            if (now_utc - commence_time).total_seconds() > 9000:
                continue

            event = {
                "event_id": match["id"],
                "game": f"{match['home_team']} vs {match['away_team']}",
                "home": match["home_team"],
                "away": match["away_team"],
                "home_key": normalize_team_name(match["home_team"]),
                "away_key": normalize_team_name(match["away_team"]),
                "start_local": commence_time.astimezone(LOCAL_TZ),
                "moneyline_bookie": None,
                "spreads_bookie": None,
                "totals_bookie": None,
                "h_odds": np.nan,
                "a_odds": np.nan,
                "mkt_home_prob": np.nan,
                "home_spread": np.nan,
                "away_spread": np.nan,
                "home_spread_odds": np.nan,
                "away_spread_odds": np.nan,
                "mkt_home_spread_prob": np.nan,
                "total_line": np.nan,
                "over_odds": np.nan,
                "under_odds": np.nan,
                "mkt_over_prob": np.nan,
                "team_totals": {},
            }

            bookmakers = {
                bookmaker["key"]: bookmaker
                for bookmaker in match.get("bookmakers", [])
                if bookmaker.get("markets")
            }

            for bookie_key in BOOKMAKER_PRIORITY:
                bookmaker = bookmakers.get(bookie_key)
                if not bookmaker:
                    continue

                markets = bookmaker.get("markets", [])

                moneyline_market = next((market for market in markets if market.get("key") == "h2h"), None)
                if moneyline_market and np.isnan(event["h_odds"]):
                    try:
                        home_outcome = next(
                            outcome for outcome in moneyline_market["outcomes"] if outcome["name"] == event["home"]
                        )
                        away_outcome = next(
                            outcome for outcome in moneyline_market["outcomes"] if outcome["name"] == event["away"]
                        )
                        event["h_odds"] = home_outcome["price"]
                        event["a_odds"] = away_outcome["price"]
                        event["mkt_home_prob"] = remove_vig_proportional(home_outcome["price"], away_outcome["price"])
                        event["moneyline_bookie"] = bookie_key
                    except StopIteration:
                        LOGGER.info("Moneyline outcomes missing for %s at %s", event["game"], bookie_key)

                spreads_market = next((market for market in markets if market.get("key") == "spreads"), None)
                if spreads_market and np.isnan(event["home_spread"]):
                    try:
                        home_outcome = next(
                            outcome for outcome in spreads_market["outcomes"] if outcome["name"] == event["home"]
                        )
                        away_outcome = next(
                            outcome for outcome in spreads_market["outcomes"] if outcome["name"] == event["away"]
                        )
                        home_line = home_outcome.get("point")
                        away_line = away_outcome.get("point")
                        if home_line is not None and away_line is not None:
                            event["home_spread"] = home_line
                            event["away_spread"] = away_line
                            event["home_spread_odds"] = home_outcome["price"]
                            event["away_spread_odds"] = away_outcome["price"]
                            event["mkt_home_spread_prob"] = remove_vig_proportional(
                                home_outcome["price"], away_outcome["price"]
                            )
                            event["spreads_bookie"] = bookie_key
                    except StopIteration:
                        LOGGER.info("Spreads outcomes missing for %s at %s", event["game"], bookie_key)

                totals_market = next((market for market in markets if market.get("key") == "totals"), None)
                if totals_market and np.isnan(event["total_line"]):
                    try:
                        over_outcome = next(
                            outcome for outcome in totals_market["outcomes"] if outcome["name"] == "Over"
                        )
                        under_outcome = next(
                            outcome for outcome in totals_market["outcomes"] if outcome["name"] == "Under"
                        )
                        total_line = (
                            over_outcome.get("point")
                            if over_outcome.get("point") is not None
                            else under_outcome.get("point")
                        )
                        if total_line is not None:
                            event["total_line"] = total_line
                            event["over_odds"] = over_outcome["price"]
                            event["under_odds"] = under_outcome["price"]
                            event["mkt_over_prob"] = remove_vig_proportional(
                                over_outcome["price"], under_outcome["price"]
                            )
                            event["totals_bookie"] = bookie_key
                    except StopIteration:
                        LOGGER.info("Totals outcomes missing for %s at %s", event["game"], bookie_key)

            if not np.isnan(event["h_odds"]) or not np.isnan(event["home_spread"]) or not np.isnan(event["total_line"]):
                events.append(event)

        return events
    except requests.HTTPError as exc:
        LOGGER.exception("Featured odds request failed")
        raise OddsApiError("Odds API je odbio zahtjev. Provjeri API key i region.") from exc
    except Exception as exc:
        LOGGER.exception("Featured odds parsing failed")
        raise OddsApiError("Ne mogu dohvatiti ili parsirati featured markete.") from exc


@st.cache_data(ttl=300, show_spinner=False)
def get_team_totals_for_event(api_key: str, event_id: str, region: str) -> dict:
    url = f"https://api.the-odds-api.com/v4/sports/{SPORT_KEY}/events/{event_id}/odds"
    params = {
        "apiKey": api_key,
        "regions": region,
        "markets": TEAM_TOTALS_MARKET,
        "oddsFormat": "decimal",
    }

    try:
        payload = _request_json(url, params)
        bookmakers = {
            bookmaker["key"]: bookmaker
            for bookmaker in payload.get("bookmakers", [])
            if bookmaker.get("markets")
        }
        quotes = {}

        for bookie_key in BOOKMAKER_PRIORITY:
            bookmaker = bookmakers.get(bookie_key)
            if not bookmaker:
                continue

            team_totals_market = next(
                (market for market in bookmaker.get("markets", []) if market.get("key") == TEAM_TOTALS_MARKET),
                None,
            )
            if not team_totals_market:
                continue

            for outcome in team_totals_market.get("outcomes", []):
                team_label = outcome.get("description")
                pick_name = outcome.get("name")
                line = outcome.get("point")
                price = outcome.get("price")
                if not team_label or pick_name not in {"Over", "Under"} or line is None:
                    continue

                team_key = normalize_team_name(team_label)
                team_quote = quotes.setdefault(
                    team_key,
                    {
                        "team_name": team_label,
                        "line": line,
                        "over_odds": np.nan,
                        "under_odds": np.nan,
                        "mkt_over_prob": np.nan,
                        "bookmaker": bookie_key,
                    },
                )
                team_quote["line"] = line
                team_quote["bookmaker"] = bookie_key
                if pick_name == "Over":
                    team_quote["over_odds"] = price
                else:
                    team_quote["under_odds"] = price

            complete_quotes = {}
            for team_key, team_quote in quotes.items():
                if not np.isnan(team_quote["over_odds"]) and not np.isnan(team_quote["under_odds"]):
                    team_quote["mkt_over_prob"] = remove_vig_proportional(
                        team_quote["over_odds"], team_quote["under_odds"]
                    )
                    complete_quotes[team_key] = team_quote
            if complete_quotes:
                return complete_quotes

        return {}
    except requests.HTTPError as exc:
        LOGGER.warning("Team totals request failed for event %s: %s", event_id, exc)
        return {}
    except Exception:
        LOGGER.exception("Team totals parsing failed for event %s", event_id)
        return {}


@st.cache_data(ttl=180, show_spinner=False)
def get_recent_scores(api_key: str, days_from: int = SCORES_LOOKBACK_DAYS) -> list[dict]:
    url = f"https://api.the-odds-api.com/v4/sports/{SPORT_KEY}/scores/"
    params = {
        "apiKey": api_key,
        "daysFrom": days_from,
        "dateFormat": "iso",
    }

    try:
        payload = _request_json(url, params)
        results = []
        for event in payload:
            if not event.get("completed"):
                continue

            score_map = {}
            for score in event.get("scores", []):
                try:
                    score_map[score["name"]] = int(score["score"])
                except (KeyError, TypeError, ValueError):
                    continue

            home_team = event.get("home_team")
            away_team = event.get("away_team")
            if home_team not in score_map or away_team not in score_map:
                continue

            results.append(
                {
                    "event_id": event["id"],
                    "home_team": home_team,
                    "away_team": away_team,
                    "home_score": score_map[home_team],
                    "away_score": score_map[away_team],
                    "completed": True,
                    "last_update": event.get("last_update"),
                }
            )
        return results
    except requests.HTTPError as exc:
        LOGGER.warning("Scores request failed: %s", exc)
        return []
    except Exception:
        LOGGER.exception("Scores parsing failed")
        return []


def load_team_stats(stats_df: pd.DataFrame, team_key: str):
    team_stats = stats_df[stats_df["team_key"] == team_key]
    if team_stats.empty:
        return None
    return team_stats.iloc[0]


def enrich_team_totals(api_key: str, region: str, events: list[dict], enabled: bool) -> tuple[dict, int]:
    if not enabled:
        return {}, 0

    team_totals_by_event = {}
    available_count = 0
    for event in events:
        quotes = get_team_totals_for_event(api_key, event["event_id"], region)
        if quotes:
            event["team_totals"] = quotes
            team_totals_by_event[event["event_id"]] = quotes
            available_count += 1
    return team_totals_by_event, available_count


def render_target_card(conn, target: dict) -> None:
    st.metric(
        f"{target['Mec']} ({target['Start']})",
        f"Score: {target['Score']}/100",
        delta=f"{target['Edge']}% edge",
    )
    st.caption(f"Market: {target['Market']}")
    st.markdown(f"**BET:** {format_target_label(target)} @ **{target['Kvota']}**")
    if target["Market"] == MONEYLINE:
        st.caption(f"Model win prob: {target['Projection']}%")
    elif target["Market"] == SPREADS:
        st.caption(
            f"Raw margin: {target['RawProjection']} | Anchored margin: {target['AnchoredProjection']} | Line: {format_line_value(target['Line'])}"
        )
        st.caption(f"Cover gap: {target['LineGap']}")
    else:
        st.caption(
            f"Raw: {target['RawProjection']} | Anchored: {target['AnchoredProjection']} | Line: {target['Line']}"
        )
        st.caption(f"Line gap: {target['LineGap']} | Over-bias correction: {target['BiasCorrection']} pp")
        if not pd.isna(target.get("ModelOverProb", np.nan)):
            st.caption(
                "Model O/U: "
                f"{target['ModelOverProb']:.2f}% / {target['ModelUnderProb']:.2f}% | "
                "Market O/U: "
                f"{target['MarketOverProb']:.2f}% / {target['MarketUnderProb']:.2f}%"
            )
    st.caption(f"Bookmaker: {target['Bookmaker']}")
    st.error(f"ULOG: {target['Stake']} EUR")
    if st.button("LOCK & TRACK", key=target["ID"]):
        inserted = insert_bet(conn, target)
        if inserted:
            st.session_state["lock_message"] = ("success", f"Oklada spremljena: {format_target_label(target)}")
            st.rerun()
        else:
            st.session_state["lock_message"] = ("info", "Ova oklada je vec spremljena.")
            st.rerun()


def render_history(history: pd.DataFrame) -> None:
    if history.empty:
        st.write("Nema spremljenih oklada u bazi.")
        return

    display_history = history.copy()
    display_history["selection"] = display_history.apply(
        lambda row: (
            row["team_name"]
            if row["market_type"] == MONEYLINE
            else f"{row['team_name']} {format_line_value(row['line'])}"
            if row["market_type"] == SPREADS
            else f"{row['pick']} {row['line']}"
            if row["market_type"] == TOTALS
            else f"{row['team_name']} {row['pick']} {row['line']}"
        ),
        axis=1,
    )

    st.dataframe(
        display_history[
            [
                "timestamp",
                "market_type",
                "game",
                "selection",
                "model_value",
                "entry_odds",
                "closing_odds",
                "closing_line",
                "clv_percent",
                "clv_value",
                "result_status",
                "home_score",
                "away_score",
                "final_total",
                "settled_profit",
                "settled_at",
                "edge",
                "stake",
                "score",
                "last_synced",
            ]
        ],
        use_container_width=True,
    )


def render_performance_metrics(history: pd.DataFrame) -> None:
    if history.empty:
        return

    st.sidebar.metric("Avg Portfolio Edge", f"{history['edge'].mean():.2f}%")
    st.sidebar.metric("Tracked Bets", int(history.shape[0]))
    positive_clv = history["clv_value"].dropna()
    avg_clv_line = positive_clv.mean() if not positive_clv.empty else 0.0
    st.sidebar.metric("Avg Line CLV", f"{avg_clv_line:.2f}")

    settled = history[history["result_status"].isin(["win", "loss", "push"])].copy()
    if settled.empty:
        st.sidebar.metric("Hit Rate", "0.0%")
        st.sidebar.metric("ROI", "0.0%")
        st.sidebar.metric("Realized PnL", "0.00 EUR")
        return

    wins = int((settled["result_status"] == "win").sum())
    losses = int((settled["result_status"] == "loss").sum())
    pushes = int((settled["result_status"] == "push").sum())
    decision_count = wins + losses
    hit_rate = (wins / decision_count * 100) if decision_count else 0.0
    total_profit = settled["settled_profit"].fillna(0).sum()
    total_stake = settled["stake"].fillna(0).sum()
    roi = (total_profit / total_stake * 100) if total_stake else 0.0

    st.sidebar.metric("Hit Rate", f"{hit_rate:.1f}%")
    st.sidebar.metric("ROI", f"{roi:.1f}%")
    st.sidebar.metric("Realized PnL", f"{total_profit:.2f} EUR")
    st.caption(f"Settled record: {wins}-{losses}-{pushes}")


def render_distribution_dashboard(decisions: list[dict], history: pd.DataFrame) -> None:
    decision_df = pd.DataFrame(decisions)
    if decision_df.empty:
        st.subheader("Distribucija Odluka")
        st.info("Nema dovoljno odluka za prikaz distribucije.")
        return

    st.subheader("Over/Under Distribucija")
    relevant = decision_df[decision_df["market_type"].isin([TOTALS, TEAM_TOTALS])].copy()
    if relevant.empty:
        st.info("Distribucija ce se prikazati kada budu dostupni totals ili team totals marketi.")
    else:
        counts = relevant["decision"].value_counts()
        actionable = int(counts.get("Over", 0) + counts.get("Under", 0))
        over_share = (counts.get("Over", 0) / actionable * 100) if actionable else 0.0

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Over", int(counts.get("Over", 0)))
        col2.metric("Under", int(counts.get("Under", 0)))
        col3.metric("No Bet", int(counts.get("No Bet", 0)))
        col4.metric("Over Share", f"{over_share:.1f}%")

        by_market = (
            relevant.groupby(["market_type", "decision"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=["Over", "Under", "No Bet"], fill_value=0)
        )
        st.bar_chart(by_market)

        summary = by_market.reset_index()
        summary["Actionable"] = summary["Over"] + summary["Under"]
        summary["Over Share %"] = np.where(
            summary["Actionable"] > 0,
            (summary["Over"] / summary["Actionable"] * 100).round(1),
            0.0,
        )
        st.dataframe(summary, use_container_width=True)

        if not history.empty and {"market_type", "pick"}.issubset(history.columns):
            history_dist = history[
                history["market_type"].isin([TOTALS, TEAM_TOTALS]) & history["pick"].isin(["Over", "Under"])
            ].copy()
            if not history_dist.empty:
                st.caption("Povijesna distribucija spremljenih totals pickova")
                tracked = (
                    history_dist.groupby(["market_type", "pick"])
                    .size()
                    .unstack(fill_value=0)
                    .reindex(columns=["Over", "Under"], fill_value=0)
                )
                st.dataframe(tracked.reset_index(), use_container_width=True)

    spread_relevant = decision_df[decision_df["market_type"] == SPREADS].copy()
    if not spread_relevant.empty:
        st.divider()
        st.subheader("Hendikep Distribucija")
        spread_counts = spread_relevant["spread_side"].value_counts()
        col1, col2, col3 = st.columns(3)
        col1.metric("Home Cover", int(spread_counts.get("Home", 0)))
        col2.metric("Away Cover", int(spread_counts.get("Away", 0)))
        col3.metric("No Bet", int(spread_counts.get("No Bet", 0)))

        by_market = (
            spread_relevant.groupby(["market_type", "spread_side"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=["Home", "Away", "No Bet"], fill_value=0)
        )
        st.bar_chart(by_market)

        spread_table = spread_relevant[
            ["game", "decision", "reason", "line", "raw_projection", "anchored_projection", "line_gap", "best_edge"]
        ].copy()
        spread_table = spread_table.rename(
            columns={
                "decision": "Pick",
                "reason": "Reason",
                "line": "Spread",
                "raw_projection": "Raw Margin",
                "anchored_projection": "Anchored Margin",
                "line_gap": "Cover Gap",
                "best_edge": "Edge",
            }
        )
        st.dataframe(spread_table, use_container_width=True)


def render_decision_diagnostics(decisions: list[dict]) -> None:
    st.subheader("Decision Diagnostics")

    decision_df = pd.DataFrame(decisions)
    if decision_df.empty:
        st.info("Nema odluka za dijagnostiku.")
        return

    diagnostic_columns = [
        "game",
        "market_type",
        "decision",
        "reason",
        "team_name",
        "line",
        "raw_projection",
        "anchored_projection",
        "line_gap",
        "best_edge",
    ]
    optional_columns = [
        "raw_over_prob",
        "corrected_over_prob",
        "corrected_under_prob",
        "market_over_prob",
        "market_under_prob",
        "over_bias_correction",
        "raw_home_cover_prob",
        "spread_side",
    ]
    selected_columns = [column for column in diagnostic_columns + optional_columns if column in decision_df.columns]

    ordered = decision_df[selected_columns].copy()
    if "best_edge" in ordered.columns:
        ordered = ordered.sort_values(by=["market_type", "best_edge"], ascending=[True, False])

    st.dataframe(ordered, use_container_width=True)

    reason_summary = (
        decision_df.groupby(["market_type", "reason"])
        .size()
        .reset_index(name="count")
        .sort_values(by=["market_type", "count"], ascending=[True, False])
    )
    st.caption("Razlozi za odluke i no-bet filtriranje")
    st.dataframe(reason_summary, use_container_width=True)


st.set_page_config(page_title=APP_TITLE, layout="wide")
st_autorefresh(interval=AUTO_REFRESH_MS, key="nba_pro_sync")

conn = get_connection()

try:
    history = fetch_history(conn)
except Exception:
    LOGGER.exception("Failed to preload history")
    history = pd.DataFrame()

historical_over_bias = derive_historical_over_bias_correction(history, (TOTALS, TEAM_TOTALS))

st.title(APP_TITLE)
st.caption(f"Zadnje osvjezavanje: {datetime.now(LOCAL_TZ).strftime('%d.%m.%Y %H:%M:%S')}")
if "lock_message" in st.session_state:
    level, message = st.session_state.pop("lock_message")
    if level == "success":
        st.success(message)
    else:
        st.info(message)

with st.sidebar:
    st.header("Postavke")
    api_key = st.text_input("Odds-API Key", type="password")
    bankroll = st.number_input("Bankroll (EUR)", min_value=0.0, value=1000.0, step=100.0)
    min_score = st.slider("Min Calibrated Score", 0, 100, DEFAULT_MIN_SCORE)
    region = st.selectbox("Region", options=["eu", "us", "us2", "uk", "au"], index=0)
    enabled_markets = st.multiselect(
        "Trzista",
        options=[MONEYLINE, SPREADS, TOTALS, TEAM_TOTALS],
        default=[MONEYLINE, SPREADS, TOTALS, TEAM_TOTALS],
    )
    st.caption("Spreads tuning")
    spread_anchor_weight = st.slider("Spread Anchor Weight", 0.0, 0.8, DEFAULT_SPREAD_ANCHOR_WEIGHT, 0.02)
    spread_no_bet_edge_threshold = st.slider(
        "Spread No Bet Edge", 0.0, 5.0, DEFAULT_SPREAD_NO_BET_EDGE, 0.1
    )
    spread_no_bet_line_buffer = st.slider(
        "Spread No Bet Buffer", 0.0, 4.0, DEFAULT_SPREAD_NO_BET_BUFFER, 0.1
    )
    st.caption("Totals tuning")
    market_anchor_weight = st.slider("Totals Anchor Weight", 0.0, 0.8, DEFAULT_MARKET_ANCHOR_WEIGHT, 0.02)
    no_bet_edge_threshold = st.slider("Totals No Bet Edge", 0.0, 5.0, DEFAULT_NO_BET_EDGE, 0.1)
    no_bet_line_buffer = st.slider("Totals No Bet Buffer", 0.0, 4.0, DEFAULT_NO_BET_LINE_BUFFER, 0.1)
    st.caption("Team totals tuning")
    team_total_anchor_weight = st.slider(
        "Team Total Anchor Weight", 0.0, 0.8, DEFAULT_TEAM_TOTAL_ANCHOR_WEIGHT, 0.02
    )
    team_total_no_bet_edge_threshold = st.slider(
        "Team Total No Bet Edge", 0.0, 5.0, DEFAULT_TEAM_TOTAL_NO_BET_EDGE, 0.1
    )
    team_total_no_bet_line_buffer = st.slider(
        "Team Total No Bet Buffer", 0.0, 4.0, DEFAULT_TEAM_TOTAL_NO_BET_BUFFER, 0.1
    )
    manual_over_bias_correction = st.slider(
        "Manual Over Bias Correction (pp)", 0.0, 6.0, DEFAULT_OVER_BIAS_CORRECTION, 0.1
    )
    auto_sync_clv = st.checkbox("Auto-sync CLV", value=True)
    auto_sync_results = st.checkbox("Auto-sync Results", value=True)
    st.caption(f"Sezona modela: {get_current_nba_season()}")
    effective_over_bias_correction = min(
        manual_over_bias_correction + historical_over_bias,
        MAX_OVER_BIAS_CORRECTION,
    )
    st.caption(
        "Efektivni over bias correction: "
        f"{effective_over_bias_correction:.2f} pp "
        f"(manual {manual_over_bias_correction:.2f} + history {historical_over_bias:.2f})"
    )
    if TEAM_TOTALS in enabled_markets and region not in {"us", "us2"}:
        st.warning("Team totals su najcesce dostupni u US regionima i dodatno trose API kvotu.")
    st.caption(f"Baza: {DB_PATH}")
    if st.button("Ocisti bazu", use_container_width=True):
        clear_bets(conn)
        st.rerun()

stats_df = None
events = []
team_totals_by_event = {}
targets = []
decision_log: list[dict] = []

try:
    stats_df = get_advanced_nba_stats()
except OddsApiError as exc:
    st.error(str(exc))

if stats_df is not None and not api_key:
    st.info("Unesi Odds-API key za ucitavanje trzista.")

if stats_df is not None and api_key:
    try:
        events = get_featured_odds(api_key, region)
        team_totals_needed = TEAM_TOTALS in enabled_markets or has_market_history(conn, TEAM_TOTALS)
        team_totals_by_event, team_totals_count = enrich_team_totals(api_key, region, events, team_totals_needed)

        if auto_sync_clv and events:
            synced = sync_clv(conn, events, team_totals_by_event)
            st.caption(f"CLV sync azurirao {synced} spremljenih oklada.")

        if auto_sync_results:
            scored_events = get_recent_scores(api_key)
            settled_count = sync_results(conn, scored_events)
            st.caption(f"Results sync zakljucio {settled_count} oklada.")

        if not events:
            st.warning("Trenutno nema aktivnih ili nadolazecih NBA utakmica u odabranom feedu.")
        elif team_totals_needed and team_totals_count == 0:
            st.info("Team totals nisu trenutno dostupni za odabrani region/bookmakere.")
    except OddsApiError as exc:
        st.error(str(exc))
        LOGGER.info("User-facing data fetch error: %s", exc)
    except Exception:
        LOGGER.exception("Unexpected app-level failure while loading markets")
        st.error("Dogodila se neocekivana greska pri ucitavanju trzista.")

if stats_df is not None and events:
    for event in events:
        home_stats = load_team_stats(stats_df, event["home_key"])
        away_stats = load_team_stats(stats_df, event["away_key"])
        if home_stats is None or away_stats is None:
            LOGGER.info("Skipping event without team stat match: %s", event["game"])
            continue

        projection = estimate_game_projection(home_stats, away_stats)

        if MONEYLINE in enabled_markets:
            candidate = choose_moneyline_target(event, projection)
            if candidate:
                target = build_target_record(event, candidate, bankroll, min_score)
                if target:
                    targets.append(target)

        if SPREADS in enabled_markets:
            candidate, decision = choose_spread_target(
                event,
                projection,
                anchor_weight=spread_anchor_weight,
                no_bet_edge_threshold=spread_no_bet_edge_threshold,
                no_bet_line_buffer=spread_no_bet_line_buffer,
            )
            if decision is not None:
                decision["game"] = event["game"]
            if candidate:
                target = build_target_record(event, candidate, bankroll, min_score)
                if target:
                    targets.append(target)
                    if decision is not None:
                        decision["decision"] = candidate["pick"]
                        decision["reason"] = "target"
                        decision["spread_side"] = (
                            "Home" if candidate["team_name"] == event["home"] else "Away"
                        )
                elif decision is not None:
                    decision["decision"] = "No Bet"
                    decision["reason"] = "score_below_threshold"
                    decision["spread_side"] = "No Bet"
            if decision is not None:
                decision_log.append(decision)

        if TOTALS in enabled_markets:
            candidate, decision = choose_totals_target(
                event,
                projection,
                anchor_weight=market_anchor_weight,
                no_bet_edge_threshold=no_bet_edge_threshold,
                no_bet_line_buffer=no_bet_line_buffer,
                over_bias_correction=effective_over_bias_correction,
            )
            if decision is not None:
                decision["game"] = event["game"]
            if candidate:
                target = build_target_record(event, candidate, bankroll, min_score)
                if target:
                    targets.append(target)
                    if decision is not None:
                        decision["decision"] = candidate["pick"]
                        decision["reason"] = "target"
                elif decision is not None:
                    decision["decision"] = "No Bet"
                    decision["reason"] = "score_below_threshold"
            if decision is not None:
                decision_log.append(decision)

        if TEAM_TOTALS in enabled_markets:
            evaluations = choose_team_total_targets(
                event,
                projection,
                anchor_weight=team_total_anchor_weight,
                no_bet_edge_threshold=team_total_no_bet_edge_threshold,
                no_bet_line_buffer=team_total_no_bet_line_buffer,
                over_bias_correction=effective_over_bias_correction,
            )
            for evaluation in evaluations:
                candidate = evaluation["candidate"]
                decision = evaluation["decision"]
                decision["game"] = event["game"]
                if candidate:
                    target = build_target_record(event, candidate, bankroll, min_score)
                    if target:
                        targets.append(target)
                        decision["decision"] = candidate["pick"]
                        decision["reason"] = "target"
                    else:
                        decision["decision"] = "No Bet"
                        decision["reason"] = "score_below_threshold"
                decision_log.append(decision)

    st.subheader("Sharp Targets")
    if targets:
        targets = sorted(targets, key=lambda item: item["Score"], reverse=True)
        for i in range(0, len(targets), 3):
            cols = st.columns(3)
            for j, target in enumerate(targets[i : i + 3]):
                with cols[j]:
                    render_target_card(conn, target)
    else:
        st.info("Trenutno nema prilika koje zadovoljavaju odabrani prag.")

try:
    history = fetch_history(conn)
except Exception:
    LOGGER.exception("Failed to refresh history after sync")
    history = pd.DataFrame()

st.divider()
render_distribution_dashboard(decision_log, history)

st.divider()
render_decision_diagnostics(decision_log)

st.divider()
st.subheader("Profesionalna Analitika")

try:
    history = fetch_history(conn)
    render_history(history)
    render_performance_metrics(history)
except Exception:
    LOGGER.exception("Failed to render history table")
    st.write("Nema spremljenih oklada u bazi.")

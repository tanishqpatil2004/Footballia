"""Generate a rich Football Ball-Knowledge SFT dataset for Unsloth QLoRA fine-tuning.

Covers all 5 workflows + real football metrics (recoveries/90, dribbles/take-ons, progressive
carries, off-the-ball movement, half-space runs, PPDA, rest defense, xG/xA) across multiple clubs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _ex(workflow: str, prompt: str, output: dict) -> dict:
    return {"workflow": workflow, "prompt": prompt, "output": output}


SEED_WORKFLOW_EXAMPLES: list[dict] = [
    _ex(
        "predict_player_replacement",
        "Predict the perfect replacement for Rodri at Manchester City considering ball recoveries, progressive carries, dribbles, and off-the-ball movement.",
        {
            "workflow": "predict_player_replacement",
            "departing_player": "Rodri",
            "club": "Manchester City",
            "target_profile_metrics": [
                "ball recoveries per 90 (>= 6.0)",
                "progressive passes per 90 (>= 7.5)",
                "press resistance & dribble retention under high PPDA",
                "off-the-ball screening of central half-spaces (3-2 rest defense)",
            ],
            "recommended_replacements": [
                {
                    "name": "Martin Zubimendi",
                    "current_club": "Real Sociedad",
                    "fit_score": 8.9,
                    "stats_comparison": "Strong ball recoveries (~6.1/90), high pass accuracy under pressure, disciplined single-pivot progressive passing.",
                    "playstyle_and_off_ball_fit": "Constantly scans shoulders to create central passing angles and screens counter-transitions.",
                },
                {
                    "name": "Adam Wharton",
                    "current_club": "Crystal Palace",
                    "fit_score": 8.4,
                    "stats_comparison": "High vertical line-breaking pass frequency and sharp defensive interceptions/recoveries.",
                    "playstyle_and_off_ball_fit": "Adjusts body orientation before receiving so he plays forward on the half-turn.",
                },
            ],
            "tactical_rationale": "Manchester City's 3-2-4-1 build-up requires a #6 with elite recovery volume and immediate forward tempo control.",
            "live_sources": [],
        },
    ),
    _ex(
        "predict_player_replacement",
        "Predict the best replacement for Mohamed Salah at Liverpool focusing on off-the-ball runs, progressive dribbles, recoveries, and xG/xA.",
        {
            "workflow": "predict_player_replacement",
            "departing_player": "Mohamed Salah",
            "club": "Liverpool",
            "target_profile_metrics": [
                "xG + xA per 90 (>= 0.80)",
                "successful dribbles / take-ons per 90",
                "weak-side back-post off-the-ball movement",
                "final-third counter-pressing recoveries",
            ],
            "recommended_replacements": [
                {
                    "name": "Takefusa Kubo",
                    "current_club": "Real Sociedad",
                    "fit_score": 8.5,
                    "stats_comparison": "High successful take-on rate (~2.9 dribbles/90) and strong shot-creating actions from the right half-space.",
                    "playstyle_and_off_ball_fit": "Cuts inside onto his left foot and times diagonal blind-side runs behind fullbacks.",
                },
                {
                    "name": "Bryan Mbeumo",
                    "current_club": "Brentford",
                    "fit_score": 8.4,
                    "stats_comparison": "Strong non-penalty xG/90 plus relentless high-pressing recoveries in transition.",
                    "playstyle_and_off_ball_fit": "Explosive transition sprints targeting the channel between centre-back and left-back.",
                },
            ],
            "tactical_rationale": "Liverpool's right inside-forward slot demands a left-footed threat combining 1v1 dribbles with back-post box arrivals.",
            "live_sources": [],
        },
    ),
    _ex(
        "predict_player_replacement",
        "Find a replacement for Luka Modric at Real Madrid focusing on press-resistant dribbles, recoveries, and off-the-ball tempo control.",
        {
            "workflow": "predict_player_replacement",
            "departing_player": "Luka Modric",
            "club": "Real Madrid",
            "target_profile_metrics": [
                "progressive carries & press-resistant dribbles/90",
                "ball recoveries in middle third",
                "off-the-ball third-man support angles",
                "expected assists (xA) & line-breaking passes",
            ],
            "recommended_replacements": [
                {
                    "name": "Vitinha",
                    "current_club": "PSG",
                    "fit_score": 8.8,
                    "stats_comparison": "Elite progressive carries, high press-resistant dribble completion, and active ball recoveries.",
                    "playstyle_and_off_ball_fit": "Drops into left half-space pockets to dictate tempo and link wingers cleanly.",
                }
            ],
            "tactical_rationale": "Replacing Modric demands technical security under pressure plus constant off-the-ball movement to unlock low blocks.",
            "live_sources": [],
        },
    ),
    _ex(
        "suggest_signing",
        "Suggest the perfect left-wing signing for Chelsea who brings progressive dribbles, counter-press recoveries, and off-the-ball box runs.",
        {
            "workflow": "suggest_signing",
            "club": "Chelsea",
            "position_needed": "LW",
            "squad_tactical_gap": "Requires elite 1v1 isolation dribbling paired with weak-side off-the-ball box arrivals and pressing recoveries.",
            "recommended_signings": [
                {
                    "player": "Nico Williams",
                    "current_club": "Athletic Club",
                    "position": "LW",
                    "fit_score": 8.7,
                    "key_metrics_summary": "High progressive carries, >2.8 successful dribbles/90, strong transition recovery work rate.",
                    "playstyle_fit": "Stretches compact low blocks wide and attacks half-space pockets at speed.",
                    "risk_factors": ["Final-third shot selection consistency"],
                }
            ],
            "live_sources": [],
        },
    ),
    _ex(
        "suggest_signing",
        "Suggest the ideal striker signing for Arsenal to maximize box xG, off-the-ball channel runs, and pressing recoveries.",
        {
            "workflow": "suggest_signing",
            "club": "Arsenal",
            "position_needed": "ST",
            "squad_tactical_gap": "Needs clinical central box finishing against low blocks while maintaining high-PPDA pressing traps and channel movement.",
            "recommended_signings": [
                {
                    "player": "Viktor Gyokeres",
                    "current_club": "Sporting CP",
                    "position": "ST",
                    "fit_score": 8.8,
                    "key_metrics_summary": "Elite non-penalty xG/90, powerful progressive carries into the box, high shot volume.",
                    "playstyle_fit": "Pins centre-backs in transition and makes aggressive near-post off-the-ball runs for Saka cutbacks.",
                    "risk_factors": ["Adaptation from Primeira Liga defensive density to Premier League mid-blocks"],
                }
            ],
            "live_sources": [],
        },
    ),
    _ex(
        "suggest_signing",
        "Suggest a right-back signing for Liverpool who supports high-line rest defense, ball recoveries, and overlapping progression.",
        {
            "workflow": "suggest_signing",
            "club": "Liverpool",
            "position_needed": "RB",
            "squad_tactical_gap": "Needs recovery pace against counter-attacks alongside progressive carries and overlap timing.",
            "recommended_signings": [
                {
                    "player": "Jeremie Frimpong",
                    "current_club": "Bayer Leverkusen",
                    "position": "RB/RWB",
                    "fit_score": 8.3,
                    "key_metrics_summary": "Top-percentile progressive carries, dribbles/90, and box touches.",
                    "playstyle_fit": "Provides relentless width and off-the-ball vertical runs when the right winger tucks inside.",
                    "risk_factors": ["Back-post aerial duels in a flat back four"],
                }
            ],
            "live_sources": [],
        },
    ),
    _ex(
        "suggest_lineup",
        "Suggest the best Arsenal starting lineup against Bayern Munich's high press, factoring in ball recoveries, dribbles, and off-the-ball runs.",
        {
            "workflow": "suggest_lineup",
            "team": "Arsenal",
            "opponent": "Bayern Munich",
            "formation": "4-3-3",
            "starting_xi": [
                {"position": "GK", "player": "David Raya", "tactical_role": "Sweeper keeper & long diagonal outlet"},
                {"position": "RB", "player": "Jurrien Timber", "tactical_role": "Inverted/overlapping hybrid vs wide transitions"},
                {"position": "CB", "player": "William Saliba", "tactical_role": "Recovery pace sweeping high line"},
                {"position": "CB", "player": "Gabriel Magalhaes", "tactical_role": "Box aerial dominance & front-foot duels"},
                {"position": "LB", "player": "Myles Lewis-Skelly", "tactical_role": "Press-resistant midfield inversion"},
                {"position": "DM", "player": "Declan Rice", "tactical_role": "High-volume ball recoveries & transition screening"},
                {"position": "CM", "player": "Martin Odegaard", "tactical_role": "Right half-space playmaker"},
                {"position": "CM", "player": "Mikel Merino", "tactical_role": "Late box crashes & duel recoveries"},
                {"position": "RW", "player": "Bukayo Saka", "tactical_role": "1v1 isolation dribbles & cutbacks"},
                {"position": "ST", "player": "Kai Havertz", "tactical_role": "Channel runs & off-the-ball pressing trigger"},
                {"position": "LW", "player": "Gabriel Martinelli", "tactical_role": "Weak-side off-the-ball runs behind high line"},
            ],
            "tactical_instructions": [
                "Use Rice's recovery range to protect central zones when fullbacks push high.",
                "Trigger off-the-ball diagonal runs behind Bayern's high defensive line after baiting the first press.",
            ],
            "opponent_weaknesses_targeted": [
                "Transition space behind a high defensive line",
                "1v1 flank isolation after rapid switches",
            ],
            "live_sources": [],
        },
    ),
    _ex(
        "suggest_lineup",
        "Suggest the ideal Barcelona lineup against Real Madrid's transition counter-attacks.",
        {
            "workflow": "suggest_lineup",
            "team": "FC Barcelona",
            "opponent": "Real Madrid",
            "formation": "4-2-3-1",
            "starting_xi": [
                {"position": "GK", "player": "Wojciech Szczesny", "tactical_role": "Sweeper behind high offside trap"},
                {"position": "RB", "player": "Jules Kounde", "tactical_role": "1v1 transition defender against left-wing pace"},
                {"position": "CB", "player": "Pau Cubarsi", "tactical_role": "Line-breaking vertical build-up"},
                {"position": "CB", "player": "Inigo Martinez", "tactical_role": "Offside-line organizer & diagonal switches"},
                {"position": "LB", "player": "Alejandro Balde", "tactical_role": "High-width overlap & recovery sprints"},
                {"position": "CDM", "player": "Marc Casado", "tactical_role": "Ball recoveries & central screen"},
                {"position": "CDM", "player": "Pedri", "tactical_role": "Press-resistant ball progression & tempo"},
                {"position": "RW", "player": "Lamine Yamal", "tactical_role": "1v1 progressive dribbles & weak-side curls"},
                {"position": "CAM", "player": "Dani Olmo", "tactical_role": "Between-the-lines half-space turns"},
                {"position": "LW", "player": "Raphinha", "tactical_role": "Off-the-ball diagonal runs & counter-press leader"},
                {"position": "ST", "player": "Robert Lewandowski", "tactical_role": "Central pin & first-time box finishing"},
            ],
            "tactical_instructions": [
                "Maintain compact vertical spacing for immediate 5-second counter-pressing recoveries.",
                "Feed Raphinha's blind-side off-the-ball runs when Madrid's right-back steps onto Olmo.",
            ],
            "opponent_weaknesses_targeted": [
                "Space behind overlapping fullbacks in wide transitions",
                "Half-space pockets between midfield pivot and back four",
            ],
            "live_sources": [],
        },
    ),
    _ex(
        "predict_winner",
        "Predict the winner between Liverpool and Real Madrid based on pressing recoveries, dribbles, and xG.",
        {
            "workflow": "predict_winner",
            "match": "Liverpool vs Real Madrid",
            "predicted_winner": "Liverpool",
            "win_probabilities": {"home_pct": 48.0, "draw_pct": 24.0, "away_pct": 28.0},
            "recent_form_summary": "Grounded in recent Anfield home xG differential and live form.",
            "key_tactical_factors": [
                "Middle-third counter-pressing ball recoveries",
                "1v1 wing dribble volume testing fullback rest defense",
                "Transition xG threat behind high defensive line",
            ],
            "injury_and_availability_notes": ["Check pre-match live worker injury dossier for late fitness tests."],
            "live_sources": [],
            "confidence": 0.68,
        },
    ),
    _ex(
        "predict_winner",
        "Predict the winner of Arsenal vs Manchester United based on current form and tactical metrics.",
        {
            "workflow": "predict_winner",
            "match": "Arsenal vs Manchester United",
            "predicted_winner": "Arsenal",
            "win_probabilities": {"home_pct": 58.0, "draw_pct": 23.0, "away_pct": 19.0},
            "recent_form_summary": "Arsenal control territorial xG and set-piece generation at home while limiting central box shots.",
            "key_tactical_factors": [
                "Higher PPDA pressing intensity forcing midfield turnovers",
                "Right half-space overloads and progressive carries",
                "Set-piece xG advantage",
            ],
            "injury_and_availability_notes": ["Verify live worker injury news before kickoff."],
            "live_sources": [],
            "confidence": 0.72,
        },
    ),
    _ex(
        "predict_scoreboard",
        "Predict the exact scoreboard and xG for Barcelona vs Atletico Madrid.",
        {
            "workflow": "predict_scoreboard",
            "match": "Barcelona vs Atletico Madrid",
            "predicted_scoreline": "2-1",
            "expected_goals": {"home_xg": 1.92, "away_xg": 1.14},
            "likely_goalscorers": ["Robert Lewandowski", "Lamine Yamal", "Julian Alvarez"],
            "match_script_summary": "Barcelona's territorial possession and wing dribbles generate sustained box xG while Atletico counter sharply into space behind the high line.",
            "live_sources": [],
        },
    ),
    _ex(
        "predict_scoreboard",
        "Predict the final scoreboard and expected goals for Manchester City vs Inter Milan.",
        {
            "workflow": "predict_scoreboard",
            "match": "Manchester City vs Inter Milan",
            "predicted_scoreline": "1-1",
            "expected_goals": {"home_xg": 1.48, "away_xg": 1.18},
            "likely_goalscorers": ["Erling Haaland", "Lautaro Martinez"],
            "match_script_summary": "Inter's compact 5-3-2 mid-block limits central progressive passes while City probe wide half-spaces and defend two-striker transitions.",
            "live_sources": [],
        },
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate football SFT JSONL dataset for Unsloth.")
    parser.add_argument("--out-file", type=Path, default=Path("data/processed/football_sft.jsonl"))
    parser.add_argument("--repeat", type=int, default=4, help="Repeat factor for multi-epoch small-batch LoRA stability.")
    args = parser.parse_args()

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.out_file.open("w", encoding="utf-8") as fh:
        for rep in range(args.repeat):
            for idx, row in enumerate(SEED_WORKFLOW_EXAMPLES):
                record = {
                    "id": f"fb_sft_{rep}_{idx}",
                    "workflow": row["workflow"],
                    "prompt": row["prompt"],
                    "response_json": json.dumps(row["output"], ensure_ascii=False),
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1

    print(f"Wrote {count} ball-knowledge SFT examples ({len(SEED_WORKFLOW_EXAMPLES)} unique) to {args.out_file}.")


if __name__ == "__main__":
    main()

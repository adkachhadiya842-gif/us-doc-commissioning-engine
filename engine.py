import os
import json
import yaml
import re
from datetime import datetime
from zoneinfo import ZoneInfo
from google import genai
from google.genai import types

def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_prompt():
    with open("prompt_v5.txt", "r", encoding="utf-8") as f:
        return f.read()

def build_config_block(cfg, signal_date_et):
    return f"""
--- RESOLVED RUNTIME CONFIGURATION ---
SIGNAL_DATE: {signal_date_et} (America/New_York)
OUTPUT_LANGUAGE: {cfg.get('OUTPUT_LANGUAGE', 'English (US)')}
FORMAT: {cfg.get('FORMAT')}
VIDEO_DURATION: {cfg.get('DURATION')}
CHANNEL_THEME: {cfg.get('THEME')}
EDITORIAL_TONE: {cfg.get('TONE')}
VISUAL_STYLE: {cfg.get('VISUAL_STYLE')}
PRODUCTION_METHOD: {cfg.get('PRODUCTION_METHOD')}
BATCH_SIZE: {cfg.get('BATCH_SIZE', 3)}
LEAD_TIME_DAYS: {cfg.get('LEAD_TIME_DAYS', 21)}
MONTHLY_CAPACITY: {cfg.get('CAPACITY', 4)}
CHANNEL_BASELINE_VIEWS: {json.dumps(cfg.get('CHANNEL_BASELINE_VIEWS'))}
CHANNEL_SUBSCRIBERS: {json.dumps(cfg.get('CHANNEL_SUBSCRIBERS'))}
MONETIZATION_PRIORITY: {cfg.get('MONETIZATION_PRIORITY', 'balanced')}
RESEARCH_BUDGET: {cfg.get('RESEARCH_BUDGET')}
POSITIONING: {cfg.get('CHANNEL_POSITIONING')}
COVERED_TOPICS: {json.dumps(cfg.get('COVERED_TOPICS', []))}
EXCLUDED_TOPICS: {json.dumps(cfg.get('EXCLUDED_TOPICS', []))}
PREFERRED_STORY_TYPES: {json.dumps(cfg.get('PREFERRED_STORY_TYPES', []))}
"""

def extract_json_and_report(text):
    # JSON ब्लॉक निकालना (Section 18 के strict JSON schema के अनुसार)
    json_match = re.search(r'(\{\s*"version"\s*:\s*"5\.0".*\})', text, re.DOTALL)
    parsed_json = None
    if json_match:
        raw_json = json_match.group(1)
        try:
            parsed_json = json.loads(raw_json)
        except json.JSONDecodeError as e:
            print(f"[WARNING] JSON parse error: {e}")
    return parsed_json, text

def run_pipeline():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is missing!")

    client = genai.Client(api_key=api_key)
    cfg = load_config()
    base_prompt = load_prompt()

    # US Eastern Time सेट करना (Resolution Rule के अनुसार)
    et_now = datetime.now(ZoneInfo("America/New_York"))
    utc_now = datetime.now(ZoneInfo("UTC"))
    signal_date_et = et_now.strftime("%Y-%m-%d")
    timestamp_str = et_now.strftime("%Y-%m-%d_%H-%M-ET")

    config_block = build_config_block(cfg, signal_date_et)

    # Google Search Grounding Enable करना (Tier A Live Research के लिए)
    search_tool = types.Tool(google_search=types.GoogleSearch())

    # ---------------------------------------------------------
    # STEP 1: PHASE 0, PHASE 1 (Decomposition) & PHASE 2 (Cheap Screen)
    # ---------------------------------------------------------
    print(f"[{timestamp_str}] Running Step 1: Phase 0-2 (Cheap Screen)...")
    step1_instruction = f"""
{base_prompt}

{config_block}

EXECUTION DIRECTIVE FOR THIS CALL:
Execute ONLY PHASE 0, PHASE 1, and PHASE 2 right now.
- Current US Eastern Timestamp: {et_now.isoformat()} | UTC Timestamp: {utc_now.isoformat()}
- Decompose the theme into 5-6 distinct sub-themes.
- Generate 12-15 candidates and run the CHEAP SCREEN (Gates R1, R2, R4, R5 + DEDUPE against COVERED_TOPICS).
- Advance AT MOST 5 candidates (max 2 per sub-theme) to the shortlist.
- Output a clean structured markdown summary of Phase 0, Phase 1, the Rejected Cheap-Screen candidates (with 1-line killer reasons), and the 5 Shortlisted candidates ready for Phase 3 Deep Research.
"""
    step1_response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=step1_instruction,
        config=types.GenerateContentConfig(
            tools=[search_tool],
            temperature=0.3,
        )
    )
    cheap_screen_output = step1_response.text

    # ---------------------------------------------------------
    # STEP 2: PHASE 3 to PHASE 7 (Deep Research, Scoring, Verdicts & Final JSON)
    # ---------------------------------------------------------
    print(f"[{timestamp_str}] Running Step 2: Phase 3-7 (Deep Research & Commissioning)...")
    step2_instruction = f"""
{base_prompt}

{config_block}

PREVIOUSLY COMPLETED PHASE 0-2 SHORTLIST (USE THIS EXACT SHORTLIST):
{cheap_screen_output}

EXECUTION DIRECTIVE FOR THIS CALL:
Now execute PHASE 3, PHASE 4, PHASE 5, PHASE 6, and PHASE 7 for the shortlisted candidates above.
- Current US Eastern Timestamp: {et_now.isoformat()} | UTC Timestamp: {utc_now.isoformat()}
- Use Google Search to verify primary/institutional sources (SEC, DOJ, FTC, court dockets, Congress, major US news) across at least 2-3 independent layers per candidate.
- Strictly enforce all HARD GATES (R1-R10), NULL MATH for Score B, and VERDICT ENGINE rules.
- Output the complete Section 18 REPORT BODY, the exact valid Section 18 JSON object, and the Section 20 CLOSING BLOCK.
"""
    step2_response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=step2_instruction,
        config=types.GenerateContentConfig(
            tools=[search_tool],
            temperature=0.2,
        )
    )
    final_output = step2_response.text

    # आउटपुट सेव करना
    os.makedirs("output", exist_ok=True)
    report_path = f"output/report_{timestamp_str}.md"
    json_path = f"output/slate_{timestamp_str}.json"
    latest_json_path = "output/latest_slate.json"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# US Documentary Commissioning Report ({signal_date_et})\n\n")
        f.write("## Phase 0-2 Cheap Screen Log\n\n")
        f.write(cheap_screen_output + "\n\n---\n\n")
        f.write("## Phase 3-7 Deep Research & Final Slate\n\n")
        f.write(final_output)

    parsed_json, _ = extract_json_and_report(final_output)
    if parsed_json:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(parsed_json, f, indent=2, ensure_ascii=False)
        with open(latest_json_path, "w", encoding="utf-8") as f:
            json.dump(parsed_json, f, indent=2, ensure_ascii=False)
        print(f"[SUCCESS] Valid JSON saved to {json_path} and {latest_json_path}")
    else:
        print("[WARNING] Could not auto-extract strict JSON; check Markdown report.")

if __name__ == "__main__":
    run_pipeline()

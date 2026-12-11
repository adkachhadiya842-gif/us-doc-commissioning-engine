import os
import json
import yaml
import re
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError
from ddgs import DDGS

# उपलब्ध फ्री-टियर मॉडल्स की प्राथमिकता सूची
CANDIDATE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
]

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

def free_web_search(queries, max_results=6):
    """बिना किसी API कोटा के DuckDuckGo से लाइव US सिग्नल और सोर्स निकालता है"""
    evidence_bundle = []
    with DDGS() as ddgs:
        for q in queries:
            try:
                results = list(ddgs.text(q, region="us-en", timelimit="m", max_results=max_results))
                evidence_bundle.append(f"### QUERY: {q}")
                for r in results:
                    evidence_bundle.append(
                        f"- Title: {r.get('title')}\n  URL: {r.get('href')}\n  Snippet: {r.get('body')}"
                    )
                time.sleep(1.5)
            except Exception as e:
                evidence_bundle.append(f"### QUERY FAILED ({q}): {e}")
    return "\n".join(evidence_bundle)

def discover_available_models(client):
    """API Key के लिए वास्तव में उपलब्ध Gemini Flash मॉडल्स की सूची निकालता है"""
    models = list(CANDIDATE_MODELS)
    try:
        for m in client.models.list():
            name = getattr(m, "name", "").replace("models/", "")
            methods = getattr(m, "supported_generation_methods", []) or []
            if "flash" in name and "generateContent" in methods and name not in models:
                models.append(name)
    except Exception:
        pass
    return models

def generate_with_fallback(client, prompt_text, temperature=0.25):
    """503 सर्वर ओवरलोड या 429 कोटा आने पर बढ़ते इंतज़ार (Backoff) के साथ रीट्राय और फ़ॉलबैक करता है"""
    models_to_try = discover_available_models(client)
    last_error = None
    wait_schedule = [15, 30, 45, 60]

    for model_name in models_to_try:
        for attempt in range(4):
            try:
                print(f"  -> Calling {model_name} (attempt {attempt + 1}/4)...")
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt_text,
                    config=types.GenerateContentConfig(temperature=temperature),
                )
                return response.text, model_name
            except ServerError as e:
                last_error = e
                wait_sec = wait_schedule[min(attempt, len(wait_schedule) - 1)]
                print(f"  -> Server busy (503) on {model_name}. Waiting {wait_sec}s before retry...")
                time.sleep(wait_sec)
            except ClientError as e:
                last_error = e
                err_str = str(e)
                if "404" in err_str:
                    print(f"  -> {model_name} not enabled (404), trying next model...")
                    break
                if "429" in err_str:
                    wait_sec = wait_schedule[min(attempt, len(wait_schedule) - 1)] + 10
                    print(f"  -> Quota limit (429) on {model_name}. Waiting {wait_sec}s...")
                    time.sleep(wait_sec)
                else:
                    raise
    raise RuntimeError(f"All candidate models failed. Last error: {last_error}")

def extract_json_and_report(text):
    json_match = re.search(r'(\{\s*"version"\s*:\s*"5\.0".*\})', text, re.DOTALL)
    parsed_json = None
    if json_match:
        raw_json = json_match.group(1)
        try:
            parsed_json = json.loads(raw_json)
        except json.JSONDecodeError as e:
            print(f"[WARNING] JSON parse error: {e}")
    return parsed_json, text

def update_covered_topics(parsed_json):
    """पास हुए टॉपिक्स को अपने आप config.yaml के COVERED_TOPICS में जोड़ता है ताकि अगले दिन रिपीट न हों"""
    if not parsed_json:
        return
    new_titles = [
        t.get("title").strip()
        for t in parsed_json.get("topics", [])
        if str(t.get("verdict", "")).upper() in {"COMMISSION", "RUSH", "EVERGREEN"} and t.get("title")
    ]
    if not new_titles:
        return

    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    covered = cfg.get("COVERED_TOPICS") or []
    added = False
    for title in new_titles:
        if title not in covered:
            covered.append(title)
            added = True

    if added:
        cfg["COVERED_TOPICS"] = covered
        with open("config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
        print(f"[INFO] Auto-added {len(new_titles)} topic(s) to COVERED_TOPICS in config.yaml")

def run_pipeline():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is missing!")

    client = genai.Client(api_key=api_key)
    cfg = load_config()
    base_prompt = load_prompt()

    et_now = datetime.now(ZoneInfo("America/New_York"))
    utc_now = datetime.now(ZoneInfo("UTC"))
    signal_date_et = et_now.strftime("%Y-%m-%d")
    timestamp_str = et_now.strftime("%Y-%m-%d_%H-%M-ET")

    config_block = build_config_block(cfg, signal_date_et)
    theme = cfg.get("THEME", "US corporate and financial investigation")

    # ---------------------------------------------------------
    # STEP 0: लाइव US सिग्नल गैदरिंग (Free Web Search)
    # ---------------------------------------------------------
    print(f"[{timestamp_str}] Step 0: Gathering live US signals via free web search...")
    broad_queries = [
        f"{theme} SEC DOJ FTC enforcement action 2026",
        f"{theme} class action lawsuit investigation United States",
        f"{theme} whistleblower federal register GAO report",
        f"{theme} consumer fraud scandal US news",
    ]
    live_signals_text = free_web_search(broad_queries, max_results=6)

    # ---------------------------------------------------------
    # STEP 1: PHASE 0, PHASE 1 (Decomposition) & PHASE 2 (Cheap Screen)
    # ---------------------------------------------------------
    print(f"[{timestamp_str}] Step 1: Phase 0-2 (Cheap Screen)...")
    step1_instruction = f"""
{base_prompt}

{config_block}

RETRIEVED LIVE US WEB EVIDENCE (TIER A SEARCH RESULTS):
{live_signals_text}

EXECUTION DIRECTIVE FOR THIS CALL:
Execute ONLY PHASE 0, PHASE 1, and PHASE 2 right now using the retrieved live US web evidence above.
- Current US Eastern Timestamp: {et_now.isoformat()} | UTC Timestamp: {utc_now.isoformat()}
- Declare Tool Capability truthfully: Web search snippets retrieved via DuckDuckGo US index; full paywalled dockets/Trends exact numbers are Tier B/unverified unless present in snippets.
- Decompose the theme into 5-6 distinct sub-themes.
- Generate 12-15 candidates and run the CHEAP SCREEN (Gates R1, R2, R4, R5 + DEDUPE against COVERED_TOPICS).
- Advance AT MOST 5 candidates (max 2 per sub-theme) to the shortlist.
- Output:
  1) Structured Markdown summary of Phase 0, Phase 1, Rejected Cheap-Screen candidates (with 1-line killer reasons), and the 5 Shortlisted candidates.
  2) At the very end, output 6 targeted follow-up search queries (1 per line, prefixed with `SEARCH_QUERY:`) to verify primary/institutional records for the shortlisted candidates.
"""
    cheap_screen_output, used_model_1 = generate_with_fallback(client, step1_instruction, temperature=0.3)

    followup_queries = [
        line.replace("SEARCH_QUERY:", "").strip()
        for line in cheap_screen_output.splitlines()
        if line.strip().startswith("SEARCH_QUERY:")
    ][:6]

    if not followup_queries:
        followup_queries = [
            f"{theme} SEC filing complaint PDF",
            f"{theme} DOJ press release indictment",
            f"{theme} FTC complaint consent order",
        ]

    print(f"[{timestamp_str}] Step 1.5: Running {len(followup_queries)} targeted deep-research searches...")
    deep_signals_text = free_web_search(followup_queries, max_results=5)

    time.sleep(15)

    # ---------------------------------------------------------
    # STEP 2: PHASE 3 to PHASE 7 (Deep Research, Scoring, Verdicts & Final JSON)
    # ---------------------------------------------------------
    print(f"[{timestamp_str}] Step 2: Phase 3-7 (Deep Research & Commissioning)...")
    step2_instruction = f"""
{base_prompt}

{config_block}

PREVIOUSLY COMPLETED PHASE 0-2 SHORTLIST:
{cheap_screen_output}

TARGETED DEEP-RESEARCH EVIDENCE FOR SHORTLISTED CANDIDATES:
{deep_signals_text}

EXECUTION DIRECTIVE FOR THIS CALL:
Now execute PHASE 3, PHASE 4, PHASE 5, PHASE 6, and PHASE 7 for the shortlisted candidates above.
- Current US Eastern Timestamp: {et_now.isoformat()} | UTC Timestamp: {utc_now.isoformat()}
- Ground every claim ONLY in the retrieved URLs and facts above. Never invent URLs, dates, or precise numbers not present in the evidence; label any unretrieved metrics as null/UNAVAILABLE per Section 2 & Section 14 NULL MATH rules.
- Strictly enforce all HARD GATES (R1-R10), NULL MATH for Score B, and VERDICT ENGINE rules.
- Output the complete Section 18 REPORT BODY, the exact valid Section 18 JSON object, and the Section 20 CLOSING BLOCK.
"""
    final_output, used_model_2 = generate_with_fallback(client, step2_instruction, temperature=0.2)

    os.makedirs("output", exist_ok=True)
    report_path = f"output/report_{timestamp_str}.md"
    json_path = f"output/slate_{timestamp_str}.json"
    latest_json_path = "output/latest_slate.json"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# US Documentary Commissioning Report ({signal_date_et})\n")
        f.write(f"_Models used: Step 1 = `{used_model_1}`, Step 2 = `{used_model_2}`_\n\n")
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
        update_covered_topics(parsed_json)
        print(f"[SUCCESS] Valid JSON saved to {json_path} and {latest_json_path}")
    else:
        print("[WARNING] Could not auto-extract strict JSON; check Markdown report.")

if __name__ == "__main__":
    run_pipeline()

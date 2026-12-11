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

CANDIDATE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
]

def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_stage2_prompt():
    with open("prompt_stage2_v5_1.txt", "r", encoding="utf-8") as f:
        return f.read()

def load_latest_slate():
    slate_path = "output/latest_slate.json"
    if not os.path.exists(slate_path):
        raise FileNotFoundError("output/latest_slate.json not found. Run Stage 1 first.")
    with open(slate_path, "r", encoding="utf-8") as f:
        return json.load(f)

def select_best_topic(slate):
    """Stage 1 के JSON से सबसे योग्य (COMMISSION > RUSH > EVERGREEN) और उच्चतम Score A वाला टॉपिक चुनता है"""
    topics = slate.get("topics", [])
    verdict_priority = {"COMMISSION": 1, "RUSH": 2, "EVERGREEN": 3}

    eligible = [
        t for t in topics
        if str(t.get("verdict", "")).upper() in verdict_priority
    ]

    if not eligible:
        return None

    eligible.sort(
        key=lambda t: (
            verdict_priority.get(str(t.get("verdict", "")).upper(), 99),
            -(t.get("score_a", {}).get("total", 0) or 0)
        )
    )
    return eligible[0]

def free_deep_search(queries, max_results=5):
    """बिना किसी API लिमिट के DuckDuckGo से डीप सोर्स और विरोधी सबूत निकालता है"""
    evidence_bundle = []
    search_count = 0
    with DDGS() as ddgs:
        for q in queries:
            try:
                results = list(ddgs.text(q, region="us-en", max_results=max_results))
                search_count += 1
                evidence_bundle.append(f"### SEARCH QUERY [{search_count}]: {q}")
                for r in results:
                    evidence_bundle.append(
                        f"- Title: {r.get('title')}\n  URL: {r.get('href')}\n  Snippet: {r.get('body')}"
                    )
                time.sleep(1.5)
            except Exception as e:
                evidence_bundle.append(f"### SEARCH FAILED ({q}): {e}")
    return "\n".join(evidence_bundle), search_count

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

def generate_with_fallback(client, prompt_text, temperature=0.2):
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
    raise RuntimeError(f"All models failed in Stage 2. Last error: {last_error}")

def extract_stage2_json(text):
    json_match = re.search(r'(\{\s*"stage"\s*:\s*2\s*,\s*"version"\s*:\s*"5\.1".*\})', text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError as e:
            print(f"[WARNING] Stage 2 JSON parse error: {e}")
    return None

def run_stage2():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is missing!")

    slate = load_latest_slate()
    selected_topic = select_best_topic(slate)

    if not selected_topic:
        print("[INFO] Stage 1 produced no COMMISSION / RUSH / EVERGREEN topic. Skipping Stage 2 cleanly.")
        return

    client = genai.Client(api_key=api_key)
    cfg = load_config()
    stage2_prompt = load_stage2_prompt()

    et_now = datetime.now(ZoneInfo("America/New_York"))
    utc_now = datetime.now(ZoneInfo("UTC"))
    today_et = et_now.strftime("%Y-%m-%d")
    timestamp_str = et_now.strftime("%Y-%m-%d_%H-%M-ET")

    topic_id = selected_topic.get("topic_id", "T1")
    topic_title = selected_topic.get("title", "Untitled Topic")
    approved_angle = selected_topic.get("angle_gap", {}).get("sentence", "")
    stage1_sources = selected_topic.get("sources", [])
    stage1_publish_by = selected_topic.get("publish_by")

    print(f"[{timestamp_str}] Stage 2 Selected Topic: [{topic_id}] {topic_title}")

    initial_queries = [
        f'"{topic_title}" SEC DOJ FTC court filing complaint',
        f'"{topic_title}" official report investigation findings PDF',
        f'"{topic_title}" timeline dates numbers financial impact',
        f'"{topic_title}" criticism defense alternative explanation response',
        f'"{topic_title}" congressional hearing GAO testimony',
        f'"{topic_title}" archival photos exhibits public record'
    ]
    print(f"[{timestamp_str}] Running initial deep-investigation searches...")
    evidence_pass_1, searches_1 = free_deep_search(initial_queries, max_results=5)

    input_block = f"""
--- RESOLVED STAGE 2 INPUTS ---
STAGE_1_OUTPUT: {json.dumps(selected_topic, ensure_ascii=False)}
SELECTED_TOPIC_ID: {topic_id}
SELECTED_TOPIC_TITLE: {topic_title}
APPROVED_ANGLE: {approved_angle}
STAGE_1_CITED_SOURCES: {json.dumps(stage1_sources, ensure_ascii=False)}
STAGE_1_PUBLISH_BY: {json.dumps(stage1_publish_by)}
TARGET_MARKET: United States
TARGET_AUDIENCE: US, 25-54
OUTPUT_LANGUAGE: {cfg.get('OUTPUT_LANGUAGE', 'English (US)')}
TARGET_DURATION: {cfg.get('DURATION', '18-24 minutes')}
EDITORIAL_TONE: {cfg.get('TONE')}
VISUAL_STYLE: {cfg.get('VISUAL_STYLE')}
RESEARCH_AS_OF_DATE: {today_et} (America/New_York) | UTC: {utc_now.isoformat()}
RESEARCH_DEPTH: INVESTIGATIVE
EXTRA_QUESTIONS: null
"""

    print(f"[{timestamp_str}] Running Stage 2 Pass A (Phases P0-P6)...")
    pass_a_prompt = f"""
{stage2_prompt}

{input_block}

RETRIEVED WEB EVIDENCE (BATCH 1 - {searches_1} searches used):
{evidence_pass_1}

EXECUTION DIRECTIVE FOR PASS A:
Execute ONLY Phases P0, P1, P2, P3, P4, P5, and P6 right now.
- Follow INPUT INTEGRITY strictly: do NOT inherit Stage 1 claims as verified unless backed by the retrieved URLs above.
- Assign strict Stage 2 IDs (`S2-`, `C2-`, `E2-`, `M2-`).
- Output a detailed structured Markdown dossier covering P0 through P6 (Source Register, Claim Verification Table, Chronology, Entities, and Quantitative Register).
- At the very end, output up to 5 targeted follow-up search queries (1 per line, prefixed with `CONTRADICTION_QUERY:`) specifically hunting counter-evidence, denials, legal status updates, and human testimony (D7, D9, D10).
"""
    pass_a_output, model_a = generate_with_fallback(client, pass_a_prompt, temperature=0.2)

    followup_queries = [
        line.replace("CONTRADICTION_QUERY:", "").strip()
        for line in pass_a_output.splitlines()
        if line.strip().startswith("CONTRADICTION_QUERY:")
    ][:5]

    if not followup_queries:
        followup_queries = [
            f'"{topic_title}" company response denial defense',
            f'"{topic_title}" victim testimony lawsuit plaintiff',
        ]

    print(f"[{timestamp_str}] Running {len(followup_queries)} contradiction & testimony searches...")
    evidence_pass_2, searches_2 = free_deep_search(followup_queries, max_results=5)
    total_searches = searches_1 + searches_2

    time.sleep(15)

    print(f"[{timestamp_str}] Running Stage 2 Pass B (Phases P7-P12 & Final JSON)...")
    pass_b_prompt = f"""
{stage2_prompt}

{input_block}

COMPLETED PASS A WORK (PHASES P0-P6):
{pass_a_output}

ADDITIONAL EVIDENCE (BATCH 2 - CONTRADICTIONS, TESTIMONY & VISUAL ASSETS):
{evidence_pass_2}

TOTAL SEARCHES USED SO FAR: {total_searches}

EXECUTION DIRECTIVE FOR PASS B:
Now execute Phases P7, P8, P9, P10, P11, and P12 to complete the Stage 2 investigation.
- Ground every claim ONLY in the retrieved URLs above; never invent URLs, locators, or unretrieved metrics.
- Enforce Section 5 NARRATION MAPPING and Section 12 rule: `approved_claim_ids` in `stage_3_handoff` may contain `VERIFIED` claim IDs ONLY.
- Output the Section 12 REPORT PROSE (executive summary reasoning, thesis justification, verdict reasoning, and gaps) followed by the exact, valid Section 12 JSON object (`"stage": 2, "version": "5.1"`).
"""
    pass_b_output, model_b = generate_with_fallback(client, pass_b_prompt, temperature=0.15)

    os.makedirs("output/stage2", exist_ok=True)
    safe_id = re.sub(r'[^a-zA-Z0-9_-]', '_', topic_id)
    dossier_md_path = f"output/stage2/dossier_{safe_id}_{timestamp_str}.md"
    dossier_json_path = f"output/stage2/dossier_{safe_id}_{timestamp_str}.json"
    latest_dossier_json = "output/stage2/latest_dossier.json"

    with open(dossier_md_path, "w", encoding="utf-8") as f:
        f.write(f"# Stage 2 Deep Investigation Dossier: {topic_title}\n")
        f.write(f"_Date: {today_et} | Models: Pass A = `{model_a}`, Pass B = `{model_b}`_\n\n")
        f.write("## Pass A: Reconstruction, Primary Sources & Chronology (P0-P6)\n\n")
        f.write(pass_a_output + "\n\n---\n\n")
        f.write("## Pass B: Contradictions, Thesis Test, Gates & Final Verdict (P7-P12)\n\n")
        f.write(pass_b_output)

    parsed_json = extract_stage2_json(pass_b_output)
    if parsed_json:
        with open(dossier_json_path, "w", encoding="utf-8") as f:
            json.dump(parsed_json, f, indent=2, ensure_ascii=False)
        with open(latest_dossier_json, "w", encoding="utf-8") as f:
            json.dump(parsed_json, f, indent=2, ensure_ascii=False)
        print(f"[SUCCESS] Stage 2 Dossier JSON saved to {dossier_json_path} and {latest_dossier_json}")
    else:
        print("[WARNING] Could not auto-extract strict Stage 2 JSON; inspect Markdown dossier.")

if __name__ == "__main__":
    run_stage2()

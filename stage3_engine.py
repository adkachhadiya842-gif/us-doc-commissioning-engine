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

CANDIDATE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
]

def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_stage3_prompt():
    with open("prompt_stage3_v7_2.txt", "r", encoding="utf-8") as f:
        return f.read()

def load_latest_dossier():
    dossier_path = "output/stage2/latest_dossier.json"
    if not os.path.exists(dossier_path):
        raise FileNotFoundError("output/stage2/latest_dossier.json not found. Run Stage 2 first.")
    with open(dossier_path, "r", encoding="utf-8") as f:
        return json.load(f)

def discover_available_models(client):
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
    raise RuntimeError(f"All models failed in Stage 3. Last error: {last_error}")

def parse_duration_minutes(duration_str):
    """config.yaml के DURATION (जैसे '18-24 minutes' या '10-15 min') से औसत मिनट निकालता है"""
    if not duration_str:
        return 12
    nums = [int(n) for n in re.findall(r'\d+', str(duration_str))]
    if len(nums) >= 2:
        return round(sum(nums[:2]) / 2)
    if len(nums) == 1:
        return nums[0]
    return 12

def run_stage3():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is missing!")

    dossier = load_latest_dossier()
    verdict = str(dossier.get("final_verdict", "")).upper().strip()

    # Section 2 Pre-Flight Gate Check
    if verdict in {"RESEARCH INCOMPLETE", "STOP", ""}:
        print(f"[HALT] Stage 2 final_verdict is '{verdict}'. Stage 3 Pre-Flight Gate blocked generation.")
        return

    client = genai.Client(api_key=api_key)
    cfg = load_config()
    stage3_prompt = load_stage3_prompt()

    et_now = datetime.now(ZoneInfo("America/New_York"))
    today_et = et_now.strftime("%Y-%m-%d")
    timestamp_str = et_now.strftime("%Y-%m-%d_%H-%M-ET")

    topic_id = dossier.get("topic_id", "TOPIC-01")
    topic_title = dossier.get("topic_title", "Untitled Documentary")
    handoff = dossier.get("stage_3_handoff", {})
    thesis_obj = dossier.get("thesis", {})

    thesis = handoff.get("approved_thesis") or thesis_obj.get("statement", "")
    angle = handoff.get("recommended_angle") or dossier.get("central_question", "")
    output_lang = cfg.get("OUTPUT_LANGUAGE", "English (US)")
    duration_str = cfg.get("DURATION", "10-15 min")
    tone = cfg.get("TONE", "Investigative, authoritative, cinematic")

    target_minutes = parse_duration_minutes(duration_str)
    # Section 3 Math: Scene count = runtime / 45s (rounded to nearest batch of 10)
    estimated_scenes = max(10, round((target_minutes * 60) / 45))
    total_batches = max(1, (estimated_scenes + 9) // 10)
    # फ्री टियर सेफ्टी के लिए अधिकतम 3 बैच (30 सीन / ~22.5 मिनट) तक कैप
    total_batches = min(total_batches, 3)

    print(f"[{timestamp_str}] Stage 3 Starting for [{topic_id}] {topic_title}")
    print(f"  -> Verdict: {verdict} | Target Runtime: ~{target_minutes} min | Planned Batches: {total_batches} (Batch size 10)")

    input_block = f"""
--- RESOLVED STAGE 3 INPUTS ---
DOSSIER: {json.dumps(dossier, ensure_ascii=False)}
TOPIC_ID: {topic_id}
TOPIC_TITLE: {topic_title}
THESIS: {thesis}
ANGLE: {angle}
OUTPUT_LANGUAGE: {output_lang}
DURATION: {duration_str} (Target ~{target_minutes} minutes, ~{estimated_scenes} scenes total in batches of 10)
TONE: {tone}
PLATFORM: YouTube (US Documentary)
GENERATION_DATE: {today_et} (America/New_York)
"""

    batch_outputs = []
    models_used = []

    # ---------------------------------------------------------
    # BATCH 1: COMMAND = START (Pre-Flight, Blueprint, Characters, Audio Plan, Master Script + Scenes 1-10)
    # ---------------------------------------------------------
    print(f"[{timestamp_str}] Running Stage 3 Batch 1/{total_batches} (Command: START)...")
    batch1_prompt = f"""
{stage3_prompt}

{input_block}

COMMAND: START
EXECUTION DIRECTIVE FOR BATCH 1:
- Execute Section 2 PRE-FLIGHT autonomously (print the mandatory BANNER at the top with volatile rechecks, qualified claim count, and prohibited claim count).
- Execute Section 4 BLUEPRINT (A1 Identity, A1b ASSET LOAD, A2 Math, A3 Architecture, A4 Full Scene Table for all {estimated_scenes} scenes, A5 Negative Master List).
- Execute Section 5 CHARACTERS (complete character inventory CH-001 onward + 5-view Visual Bible prompts + REAL PERSON reference flags).
- Execute Section 6 VISUAL BIBLE, Section 7 VOICE (VO-001 + full Master Script), Section 8 MUSIC, Section 9 SFX, and Section 10 AUDIO PLAN.
- Generate BATCH 1 (Scenes 001 to 010) using all 15 mandatory fields from Section 12.
- End with Section 14 BATCH CLOSE (Report + State Ledger) and Section 15 QC (Critical & Advisory counts).
"""
    b1_text, m1 = generate_with_fallback(client, batch1_prompt, temperature=0.25)
    batch_outputs.append(("Batch 1 (Blueprint, Bibles, Master Script & Scenes 001-010)", b1_text))
    models_used.append(m1)

    # ---------------------------------------------------------
    # BATCH 2..N: COMMAND = NEXT (Remaining Scenes + Final Export)
    # ---------------------------------------------------------
    previous_context = b1_text
    for batch_idx in range(2, total_batches + 1):
        start_scene = (batch_idx - 1) * 10 + 1
        end_scene = min(batch_idx * 10, estimated_scenes)
        is_final = (batch_idx == total_batches)
        cmd_label = "NEXT & FINAL EXPORT" if is_final else "NEXT"

        print(f"[{timestamp_str}] Cooling down 20s before Batch {batch_idx}/{total_batches} ({cmd_label})...")
        time.sleep(20)

        print(f"[{timestamp_str}] Running Stage 3 Batch {batch_idx}/{total_batches} (Scenes {start_scene:03d}-{end_scene:03d})...")
        next_prompt = f"""
{stage3_prompt}

{input_block}

PREVIOUS BATCH OUTPUT & STATE LEDGER (MAINTAIN STRICT CONTINUITY):
{previous_context[-18000:]}

COMMAND: {cmd_label}
EXECUTION DIRECTIVE FOR BATCH {batch_idx}:
- Print the mandatory Section 2 BANNER at the top (volatile rechecks, qualified claim count, prohibited claim count).
- Continue seamlessly from the previous Batch Close Ledger without repeating earlier scenes.
- Generate Scenes {start_scene:03d} to {end_scene:03d} using all 15 mandatory fields from Section 12.
- Enforce every rule: prohibited claims NEVER narrated, qualified claims keep exact qualifying wording, all real people flagged.
- End with Section 14 BATCH CLOSE (Report + State Ledger) and Section 15 QC (Critical & Advisory counts).
{"- Since this is the final batch, also output Section 13 MANIFEST (DOCUMENTARY/ folder structure) and Section 17 DELIVERY sign-off." if is_final else ""}
"""
        bn_text, mn = generate_with_fallback(client, next_prompt, temperature=0.25)
        batch_outputs.append((f"Batch {batch_idx} (Scenes {start_scene:03d}-{end_scene:03d})", bn_text))
        models_used.append(mn)
        previous_context = bn_text

    # ---------------------------------------------------------
    # आउटपुट सेव करना (Full Production Package Markdown + Handoff Metadata JSON)
    # ---------------------------------------------------------
    os.makedirs("output/stage3", exist_ok=True)
    safe_id = re.sub(r'[^a-zA-Z0-9_-]', '_', topic_id)
    prod_md_path = f"output/stage3/production_{safe_id}_{timestamp_str}.md"
    latest_prod_md = "output/stage3/latest_production_package.md"
    latest_meta_json = "output/stage3/latest_production_meta.json"

    full_doc_lines = [
        f"# Stage 3 Cinematic Documentary Production Package: {topic_title}\n",
        f"_Topic ID: `{topic_id}` | Verdict: `{verdict}` | Date: `{today_et}` | Models: `{', '.join(models_used)}`_\n\n",
        "---\n\n"
    ]
    for section_title, content in batch_outputs:
        full_doc_lines.append(f"## {section_title}\n\n{content}\n\n---\n\n")

    full_markdown = "".join(full_doc_lines)

    with open(prod_md_path, "w", encoding="utf-8") as f:
        f.write(full_markdown)
    with open(latest_prod_md, "w", encoding="utf-8") as f:
        f.write(full_markdown)

    meta_summary = {
        "stage": 3,
        "version": "7.2",
        "generated_at_et": et_now.isoformat(),
        "topic_id": topic_id,
        "topic_title": topic_title,
        "stage2_verdict": verdict,
        "thesis": thesis,
        "angle": angle,
        "target_duration": duration_str,
        "estimated_scenes": estimated_scenes,
        "batches_completed": total_batches,
        "production_markdown_file": prod_md_path,
        "models_used": models_used
    }
    with open(latest_meta_json, "w", encoding="utf-8") as f:
        json.dump(meta_summary, f, indent=2, ensure_ascii=False)

    print(f"[SUCCESS] Stage 3 Production Package saved to {prod_md_path} and {latest_prod_md}")

if __name__ == "__main__":
    run_stage3()

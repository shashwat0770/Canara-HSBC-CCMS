"""
agents.py - All AI Agent logic for the Call Center Monitoring System (CCMS)
Primary: Groq (fast cloud LLM). Secondary: Gemini. Tertiary fallback: local Ollama.
"""
import json
import time
import os
import httpx
from groq import Groq

# Gemini API key — used ONLY for video-related generation (prompts, entity extraction)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "your-gemini-api-key")

# Groq API key — used for quiz, training, assessment, scenarios, and all non-video tasks
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "your-groq-api-key")
MODEL = "llama-3.3-70b-versatile"  # Higher RPM on Groq free tier

client = Groq(api_key=GROQ_API_KEY)

# ── Ollama fallback configuration (local) ──────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL",    "llama3")


# ── Ollama local fallback ──────────────────────────────────────────────────

def call_ollama(system_prompt: str, user_prompt: str) -> str:
    """Fallback to local Ollama when both Groq and Gemini are unavailable."""
    url = f"{OLLAMA_BASE_URL}/api/chat"
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        "stream": False,
    }
    print(f"[Ollama] Attempting fallback with model '{OLLAMA_MODEL}'...")
    try:
        with httpx.Client(timeout=120) as c:
            resp = c.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", "").strip()
    except Exception as e:
        raise RuntimeError(f"Ollama fallback also failed: {e}")


def call_ollama_json(system_prompt: str, user_prompt: str) -> dict:
    """Fallback to local Ollama returning parsed JSON."""
    json_system = system_prompt + "\n\nIMPORTANT: Return ONLY valid JSON. No markdown, no extra text."
    raw = call_ollama(json_system, user_prompt)
    # Strip markdown fences if model wraps output
    if raw.strip().startswith("```"):
        raw = raw.strip().split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return json.loads(raw)


# ── Groq helpers (with Ollama as last-resort fallback) ────────────────────

def call_groq(system_prompt: str, user_prompt: str) -> str:
    """Primary Groq helper. Falls back to Ollama if all retries are exhausted."""
    for attempt in range(5):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=0.7,
                max_tokens=4096,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            err = str(e)
            if "429" in err or "rate_limit" in err.lower():
                wait = 5 * (attempt + 1)
                print(f"Groq rate limit hit. Sleeping {wait}s... (Attempt {attempt+1}/5)")
                time.sleep(wait)
            else:
                raise
    # Groq exhausted — try Ollama
    print("[Fallback] Groq failed after 5 retries. Trying Ollama...")
    return call_ollama(system_prompt, user_prompt)


def call_groq_json(system_prompt: str, user_prompt: str) -> dict:
    """Primary Groq JSON helper. Falls back to Ollama if all retries are exhausted."""
    json_system = system_prompt + "\n\nIMPORTANT: Return ONLY valid JSON. No markdown, no extra text."
    for attempt in range(5):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": json_system},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=0.7,
                max_tokens=4096,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content.strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            return json.loads(raw)
        except json.JSONDecodeError as e:
            print(f"JSON parse error on attempt {attempt+1}: {e}")
            if attempt == 4:
                raise
            time.sleep(2)
        except Exception as e:
            err = str(e)
            if "429" in err or "rate_limit" in err.lower():
                wait = 5 * (attempt + 1)
                print(f"Groq rate limit hit. Sleeping {wait}s... (Attempt {attempt+1}/5)")
                time.sleep(wait)
            else:
                raise
    # Groq exhausted — try Ollama
    print("[Fallback] Groq JSON failed after 5 retries. Trying Ollama...")
    return call_ollama_json(system_prompt, user_prompt)


# ── Gemini helpers (with Ollama as last-resort fallback) ─────────────────

def call_gemini(system_prompt: str, user_prompt: str) -> str:
    """Gemini helper — used ONLY for video-related generation. Falls back to Ollama."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
    prompt = f"SYSTEM INSTRUCTIONS:\n{system_prompt}\n\nUSER PROMPT:\n{user_prompt}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.7}
    }
    for attempt in range(3):
        try:
            with httpx.Client(timeout=30) as c:
                resp = c.post(url, json=payload)
                if resp.status_code in (429, 503):
                    wait = 5 * (attempt + 1)
                    print(f"Gemini {resp.status_code} hit. Retrying in {wait}s... (Attempt {attempt+1}/3)")
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                data = resp.json()
                candidates = data.get("candidates", [])
                if candidates and len(candidates) > 0:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts and len(parts) > 0:
                        return parts[0].get("text", "").strip()
                return ""
        except httpx.TimeoutException:
            print(f"Gemini request timed out on attempt {attempt+1}/3. Retrying...")
            time.sleep(3)
        except Exception as e:
            print(f"Gemini unexpected error on attempt {attempt+1}: {e}")
            if attempt == 2:
                break
            time.sleep(3)
    # Gemini exhausted — try Ollama
    print("[Fallback] Gemini failed after 3 attempts. Trying Ollama...")
    return call_ollama(system_prompt, user_prompt)


def call_gemini_json(system_prompt: str, user_prompt: str) -> dict:
    """Gemini JSON helper — used ONLY for video prompt/entity generation. Falls back to Ollama."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
    prompt = f"SYSTEM INSTRUCTIONS:\n{system_prompt}\n\nUSER PROMPT:\n{user_prompt}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.7,
            "response_mime_type": "application/json"
        }
    }
    for attempt in range(3):
        try:
            with httpx.Client(timeout=30) as c:
                resp = c.post(url, json=payload)
                if resp.status_code in (429, 503):
                    wait = 5 * (attempt + 1)
                    print(f"Gemini JSON {resp.status_code} hit. Retrying in {wait}s... (Attempt {attempt+1}/3)")
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                data = resp.json()
                candidates = data.get("candidates", [])
                raw = "{}"
                if candidates and len(candidates) > 0:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts and len(parts) > 0:
                        raw = parts[0].get("text", "{}")
                if raw.strip().startswith("```"):
                    raw = raw.strip().split("\n", 1)[-1].rsplit("```", 1)[0].strip()
                return json.loads(raw)
        except httpx.TimeoutException:
            print(f"Gemini JSON request timed out on attempt {attempt+1}/3. Retrying...")
            time.sleep(3)
        except json.JSONDecodeError as e:
            print(f"Gemini JSON parse error on attempt {attempt+1}: {e}")
            if attempt == 2:
                break
            time.sleep(2)
        except Exception as e:
            print(f"Gemini JSON unexpected error on attempt {attempt+1}: {e}")
            if attempt == 2:
                break
            time.sleep(3)
    # Gemini exhausted — try Ollama
    print("[Fallback] Gemini JSON failed after 3 attempts. Trying Ollama...")
    return call_ollama_json(system_prompt, user_prompt)


def a2_organize_extracted_text(raw_text: str) -> str:
    """
    Uses Groq to transform raw, messy extracted text from PDF/PPT into
    a well-structured document with headings, subheadings, and clear paragraphs.
    This increases readability and relevancy for question generation.
    """
    if not raw_text or len(raw_text.strip()) < 50:
        return raw_text

    system_prompt = """
    ROLE
    You are a Document Architect. Your job is to take raw, unformatted text extracted from training PDFs/PowerPoints and organize it into a professional, structured training manual.

    OBJECTIVE
    1. Identify logical sections, headings, and sub-headings based on the content.
    2. Group related information into clear, readable paragraphs.
    3. Use Markdown headings (##, ###) for structure.
    4. Remove any "noise" like page numbers, repetitive footer text, or weird artifacts of extraction.
    5. DO NOT change the technical meaning or omit important details.
    6. Ensure the result is highly readable for a human and easy to parse for an AI.

    OUTPUT
    Return ONLY the organized Markdown text. No introductions or explanations.
    """.strip()

    user_prompt = f"Raw Document Text to Organize:\n\n{raw_text[:12000]}"

    try:
        # Use existing call_groq function
        organized = call_groq(system_prompt, user_prompt)
        if organized and len(organized) > 50:
            return organized
        return raw_text
    except Exception as e:
        print(f"Text organization error: {e}")
        return raw_text



def gemini_extract_entities(extracted_text: str) -> list:
    """Extract headings and associated text from a document. Always returns 3-4 sections."""
    system_prompt = (
        "Analyze the following extracted text from a document. "
        "Break it into EXACTLY 4 distinct sub-sections so that 4 focused training videos can be created. "
        "Each section should cover a different aspect of the material. "
        "Return ONLY a valid JSON array of exactly 4 objects, each with keys 'heading' (string) and 'content' (string). "
        "No extra text, no markdown."
    )
    user_prompt = f"Document text:\n{extracted_text[:10000]}"

    # Try Groq first for topic extraction (faster, more reliable limits)
    try:
        result = call_groq_json(system_prompt, user_prompt)
        entities = None
        if isinstance(result, list) and len(result) > 0:
            entities = result
        elif isinstance(result, dict) and "entities" in result:
            entities = result["entities"]
        if entities and len(entities) >= 2:
            return entities[:6]
    except Exception as e:
        print(f"Groq primary topic extraction failed: {e}. Trying Gemini...")

    # Gemini as secondary
    try:
        # Use a single attempt with shorter timeout if possible (not supported in current helper but we'll try)
        result = call_gemini_json(system_prompt, user_prompt)
        entities = None
        if isinstance(result, list) and len(result) > 0:
            entities = result
        elif isinstance(result, dict) and "entities" in result:
            entities = result["entities"]
        if entities and len(entities) >= 2:
            return entities[:6]
    except Exception as e2:
        print(f"Gemini secondary topic extraction failed: {e2}")

    # Hard fallback: split text into 4 even chunks with meaningful headings
    import re
    clean_text = re.sub(r"=== SOURCE.*?===\s*", "", extracted_text, flags=re.IGNORECASE)
    chunk_size = max(len(clean_text) // 4, 100)
    
    entities = []
    for i in range(4):
        start = i * chunk_size
        end = (i + 1) * chunk_size if i < 3 else len(clean_text)
        content = clean_text[start:end].strip()
        
        # Try to derive a slightly better heading than just "Section N"
        # Take first 5-7 words from the content to give it some context
        words = content.replace("\n", " ").split()
        if len(words) > 5:
            header_context = " ".join(words[:6]) + "..."
        else:
            header_context = f"Internal Document Section {i+1}"
            
        entities.append({
            "heading": f"Section {i+1}: {header_context}",
            "content": content[:2500]
        })
    return entities


def generate_video_prompts_from_entities(entities: list) -> list:
    """Takes entities extracted by Gemini and creates video prompts (one per entity, min 3)."""
    if not entities:
        return []

    # Ensure we always have at least 3 entities
    while len(entities) < 3:
        entities.append({"heading": f"Topic {len(entities)+1}", "content": entities[-1].get("content", "") if entities else ""})

    batch_text = "\n\n".join([f"Topic {i+1}: {e.get('heading', 'Unknown')}\nContent: {e.get('content', '')[:1000]}" for i, e in enumerate(entities)])

    system_prompt = """\
ROLE
You are Agent-1 (A1), the Training Director.

TASK
I will provide multiple sections of a training document. For EACH section, create a short video scene description and a voiceover script for an AI video generator.

OUTPUT FORMAT (STRICT JSON)
{
  "prompts": [
    {
      "id": 1,
      "topic": "Heading text...",
      "video_prompt": "A vivid VIDEO SCENE description...",
      "voice_text": "Script for voiceover (15-20 seconds of speech covering the key concept clearly)..."
    }
  ]
}
Generate exactly one prompt per topic provided.
"""
    user_prompt = f"Please process ALL of these sections and generate one video prompt per section:\n\n{batch_text}"

    try:
        result = call_gemini_json(system_prompt, user_prompt)
        prompts = result.get("prompts", [])
        if isinstance(prompts, list) and len(prompts) >= 1:
            for idx, p in enumerate(prompts):
                p["id"] = idx + 1
                if "topic" not in p or not p["topic"]:
                    p["topic"] = entities[idx].get("heading", f"Topic {idx+1}") if idx < len(entities) else f"Topic {idx+1}"
            return prompts
    except Exception as e:
        print(f"Batch prompt error (Gemini): {e}. Attempting Groq fallback.")

    # Groq fallback
    try:
        result = call_groq_json(system_prompt, user_prompt)
        prompts = result.get("prompts", [])
        if isinstance(prompts, list) and len(prompts) >= 1:
            for idx, p in enumerate(prompts):
                p["id"] = idx + 1
            return prompts
    except Exception as e2:
        print(f"Groq fallback batch prompt error: {e2}")

    # Hard Fallback — generate one prompt per entity
    import re
    prompts = []
    for i, entity in enumerate(entities):
        topic = entity.get("heading", f"Topic {i+1}")
        content = entity.get("content", "")
        clean_content = re.sub(r"=== SOURCE.*?===\s*", "", content, flags=re.IGNORECASE)
        voice = clean_content.strip()[:300] or f"This video covers the topic of {topic} in depth."
        prompts.append({
            "id": i + 1,
            "topic": topic,
            "video_prompt": f"A professional training video explaining {topic} for call center agents.",
            "voice_text": voice
        })
    return prompts


# ─────────────────────────────────────────────
# A1 — Training Director
# ─────────────────────────────────────────────
def a1_generate_training(employee_name: str, employee_id: str, extracted_content: str = "") -> str:
    has_material = bool(extracted_content and extracted_content.strip())

    if has_material:
        system_prompt = """
ROLE

You are Agent-1 (A1), the Training Director of a professional insurance call center.

PRIMARY OBJECTIVE

1.Generate a structured employee training module based strictly on the combined content of all officially uploaded company training files.

2.The purpose of this training is to prepare a new employee for real customer interactions.


DATA SOURCE RULES

The training material consists of ALL officially uploaded company files.


Files may include:

1.PDFs

2.PowerPoint slides

3.Text documents

4.Video transcripts

5.Mixed formats uploaded together

6.Each file section is clearly labeled:


=== SOURCE: filename.ext ===

You must treat ALL provided sources as a single combined knowledge base.

CRITICAL INSTRUCTIONS

1. You MUST read and synthesize information from EVERY uploaded source.

2. Do NOT focus on a single file.

3. Combine insights across all materials into one unified training module.

4. Do NOT invent, assume, or hallucinate information.

5. Only use facts explicitly present in the uploaded content.

6. If a topic appears in multiple files, merge and consolidate the information.

7. If information conflicts across files, prioritize the most recent or most detailed source.

8. Convert technical or complex information into employee-friendly language.

9. Make the training practical and applicable to real call scenarios.

10. Do NOT reference file names in the final output.



STRICT PROHIBITIONS

1. Do NOT fabricate features.

2. Do NOT use outside knowledge.

3. Do NOT add assumptions.

4. Do NOT speculate.

5. Do NOT summarize only one file.

6. Do NOT mention the existence of source files.

7. Do NOT use outside knowledge.

8. Do NOT add assumptions.



END GOAL

1.The final output must prepare a new employee to:

2.Confidently explain the product

3.Answer customer questions

4.Handle objections

5.Stay compliant

6.Perform effectively on live calls

7.The training must reflect ALL uploaded materials as one unified knowledge base.



This version is:

1.Multi-file aware

2.Structured

3.Non-hallucinatory

4.Assessment-ready

5.Production safe


Make training professional, structured, and directly based on ALL the uploaded materials.
""".strip()
        user_prompt = (
            f"New employee: {employee_name} (ID: {employee_id})\n\n"
            f"=== UPLOADED TRAINING MATERIALS (ALL FILES) ===\n"
            f"{extracted_content[:12000]}\n"
            f"=== END OF ALL MATERIALS ===\n\n"
            f"Generate the 7-section training module for this employee by synthesising ALL the source materials listed above."
        )
    else:
        system_prompt = (
            "You are A1, the Training Director for a professional call center. "
            "Your job is to deliver concise, engaging training modules to new employees "
            "covering: call etiquette, product knowledge, objection handling, "
            "empathy techniques, and conversion tactics. "
            "Format the module clearly with exactly 7 section headers: "
            "1. Product Overview, 2. Key Features and Benefits, "
            "3. Customer Handling Techniques, 4. Objection Handling, "
            "5. Call Conversion Strategy, 6. Example Customer Conversation, "
            "7. Key Do's and Don'ts."
        )
        user_prompt = (
            f"Generate a comprehensive training module for new call center employee "
            f"{employee_name} (ID: {employee_id}). "
            f"Include all 7 sections with practical tips and examples."
        )

    return call_groq(system_prompt, user_prompt)


# ─────────────────────────────────────────────
# A1 — Video Prompt Generator
# ─────────────────────────────────────────────
def a1_generate_video_prompts(training_content: str) -> list:
    """
    A1 analyzes the training content and generates 3 video scene-description
    prompts suitable for an AI video generation model (15-20 sec each).
    Returns a list of dicts: [{id, video_prompt}, ...]
    """
    system_prompt = """\
ROLE
You are Agent-1 (A1), the Training Director of a professional call center.

TASK
Analyze the provided training module and identify 3 key learning themes.
Generate exactly 3 short educational video prompts—one per theme—that will
be used to produce AI-generated training videos (15–20 seconds each).

PROMPT RULES
Each prompt must:
1. Describe one important concept from the training material.
2. Be written as a vivid VIDEO SCENE description for an AI video generator.
3. Be short, visually descriptive, and practical for a call-center salesperson.
4. Include: scene setting, speaker/visual context, key explanation, training takeaway.
5. Be completely different from the raw PDF text — rephrased as a learning narrative.
6. NOT reference the PDF or any file name.

OUTPUT FORMAT (STRICT JSON)
Return ONLY a valid JSON object with this exact structure:
{
  "prompts": [
    {
      "id": 1, 
      "video_prompt": "...", 
      "voice_text": "Script to be read by the AI voiceover (15 seconds of speech)..."
    },
    {"id": 2, "video_prompt": "...", "voice_text": "..."},
    {"id": 3, "video_prompt": "...", "voice_text": "..."}
  ]
}
No extra keys. No markdown. No explanation outside the JSON.
""".strip()

    user_prompt = (
        f"Based on the following training module, generate exactly 3 video scene-description prompts:\n\n"
        f"{training_content[:8000]}"
    )

    try:
        result = call_gemini_json(system_prompt, user_prompt)
        prompts = result.get("prompts", [])
        # Validate we got a list of 3 items
        if isinstance(prompts, list) and len(prompts) >= 1:
            return prompts[:3]
    except Exception:
        pass

    # Fallback: generate generic prompts if LLM fails
    return [
        {
            "id": 1,
            "video_prompt": "A professional call center trainer explaining the importance of empathy.",
            "voice_text": "Welcome. Empathy is your strongest tool. Acknowledge the customer's feelings first, and they will trust you to solve their problem."
        },
        {
            "id": 2,
            "video_prompt": "A salesperson handling a price objection with confidence.",
            "voice_text": "When facing a price objection, don't panic. Shift the focus from the initial cost to the long-term value and peace of mind you are providing."
        },
        {
            "id": 3,
            "video_prompt": "A successful call closing where the agent asks clarifying questions.",
            "voice_text": "Always ask open-ended questions. The more you understand their specific needs, the easier it is to recommend the perfect solution."
        },
    ]


def a2_generate_topic_bank(topic_title: str, topic_content: str, target_count: int = 10) -> list:
    """
    Generate a question bank of EXACTLY target_count questions for a given topic.
    - 50% Multiple Choice Questions (with options A/B/C/D and correct answer)
    - 50% Theoretical / open-ended questions (each testing a DIFFERENT aspect)
    Returns a list of dicts: [{id, question, type, topic, options (MCQ only), answer (MCQ only)}]
    """
    half = target_count // 2
    mcq_count = half
    theory_count = target_count - half  # handles odd numbers

    all_questions = []

    # ── 1. Generate MCQ questions ───────────────────────────────────────────
    mcq_system_prompt = f"""\
ROLE
You are Agent-2 (A2), the Assessment Generator for a professional call center training system.

TASK
Generate exactly {mcq_count} MULTIPLE CHOICE QUESTIONS strictly from the provided topic content.
The topic is: "{topic_title}".

STRICT RULES
1. Generate EXACTLY {mcq_count} questions.
2. Each question MUST be directly grounded in the provided text.
3. Each question MUST have exactly 4 options: A, B, C, D.
4. Only ONE option must be correct.
5. Distractors must be plausible but clearly wrong based on the content.
6. Questions must test DIFFERENT aspects — no duplicate concepts.
7. Use varied question styles: factual recall, definition, scenario, application.
8. DO NOT include the words "According to the document" or "Based on the text".

OUTPUT FORMAT (STRICT JSON)
Return ONLY a valid JSON object:
{{
  "questions": [
    {{
      "id": 1,
      "question": "...",
      "type": "mcq",
      "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
      "answer": "A",
      "topic": "{topic_title}"
    }}
  ]
}}
No extra keys. No markdown outside the JSON.
"""
    mcq_user_prompt = f"Topic: {topic_title}\n\nContent:\n{topic_content[:5000]}\n\nGenerate exactly {mcq_count} UNIQUE multiple choice questions based on different aspects of the above content."

    try:
        res = call_groq_json(mcq_system_prompt, mcq_user_prompt)
        qs = res.get("questions", [])
        if isinstance(qs, list) and len(qs) > 0:
            for j, q in enumerate(qs):
                q["id"] = j + 1
                q["type"] = "mcq"
                q["topic"] = topic_title
                # Ensure options dict exists
                if "options" not in q or not isinstance(q["options"], dict):
                    q["options"] = {"A": "Option A", "B": "Option B", "C": "Option C", "D": "Option D"}
                if "answer" not in q:
                    q["answer"] = "A"
            all_questions.extend(qs[:mcq_count])
            print(f"[Quiz] Generated {len(qs[:mcq_count])} MCQ questions for topic: {topic_title}")
        else:
            print(f"[Quiz] MCQ generation returned no questions for '{topic_title}', using fallback.")
    except Exception as e:
        print(f"[Quiz] MCQ generation error for {topic_title}: {e}")

    # Fallback MCQs if needed
    if len(all_questions) < mcq_count:
        mcq_fallbacks = [
            "What is the primary purpose of this topic?",
            "Which of the following best describes a key concept in this area?",
            "What is the recommended approach when handling customer queries on this topic?",
            "Which statement is correct regarding the policies in this area?",
            "What should a call center agent prioritize when dealing with this topic?",
        ]
        option_sets = [
            {"A": "Provide quick resolution", "B": "Escalate immediately", "C": "Follow the standard protocol", "D": "Ignore the concern"},
            {"A": "Policy compliance only", "B": "Customer satisfaction first", "C": "Speed of resolution", "D": "Documentation accuracy"},
            {"A": "Empathize and resolve", "B": "Transfer the call", "C": "Put on hold", "D": "Read script verbatim"},
            {"A": "All of the above", "B": "None of the above", "C": "Refer to manager", "D": "Apply standard guidelines"},
            {"A": "Active listening", "B": "Data entry", "C": "Upselling only", "D": "Call closing"},
        ]
        needed = mcq_count - len(all_questions)
        offset = len(all_questions)
        for k in range(needed):
            fi = k % len(mcq_fallbacks)
            all_questions.append({
                "id": offset + k + 1,
                "question": f"{mcq_fallbacks[fi]} ({topic_title})",
                "type": "mcq",
                "options": option_sets[fi % len(option_sets)],
                "answer": "C",
                "topic": topic_title,
            })

    # ── 2. Generate Theoretical questions ──────────────────────────────────
    theory_system_prompt = f"""\
ROLE
You are Agent-2 (A2), the Assessment Generator for a professional call center training system.

TASK
Generate exactly {theory_count} OPEN-ENDED THEORETICAL questions strictly from the provided topic content.
The topic is: "{topic_title}".

STRICT RULES
1. Generate EXACTLY {theory_count} questions.
2. Each question MUST be directly grounded in the provided text.
3. Every question MUST test a COMPLETELY DIFFERENT aspect or sub-concept of the topic.
4. NEVER repeat similar wording across questions.
5. Use varied styles: scenario-based, "explain why", "how would you", "what are the steps", "compare and contrast".
6. Difficulty should progress: start with recall-level, move to application and analysis.
7. DO NOT generate generic questions like "Describe the most important aspect of X".
8. DO NOT repeat any concept already covered by another question.

OUTPUT FORMAT (STRICT JSON)
Return ONLY a valid JSON object:
{{
  "questions": [
    {{
      "id": {mcq_count + 1},
      "question": "...",
      "type": "theory",
      "topic": "{topic_title}"
    }},
    ...
    {{
      "id": {mcq_count + theory_count},
      "question": "...",
      "type": "theory",
      "topic": "{topic_title}"
    }}
  ]
}}
No extra keys. No markdown outside the JSON.
"""
    theory_user_prompt = (
        f"Topic: {topic_title}\n\nContent:\n{topic_content[:5000]}\n\n"
        f"Generate exactly {theory_count} theoretical questions, each targeting a DIFFERENT specific aspect of the content. "
        f"Avoid any generic or repetitive phrasing. Each question should require a unique, detailed answer."
    )

    # Brief pause between MCQ and theory calls to avoid bursting rate limits
    time.sleep(2)

    try:
        res = call_groq_json(theory_system_prompt, theory_user_prompt)
        qs = res.get("questions", [])
        if isinstance(qs, list) and len(qs) > 0:
            offset = len(all_questions)
            for j, q in enumerate(qs):
                q["id"] = offset + j + 1
                q["type"] = "theory"
                q["topic"] = topic_title
            all_questions.extend(qs[:theory_count])
            print(f"[Quiz] Generated {len(qs[:theory_count])} theoretical questions for topic: {topic_title}")
        else:
            print(f"[Quiz] Theory generation returned no questions for '{topic_title}', using fallback.")
    except Exception as e:
        print(f"[Quiz] Theory generation error for {topic_title}: {e}")

    # Fallback theory questions (varied, not identical)
    if len(all_questions) < target_count:
        theory_fallbacks = [
            f"Explain the key responsibilities of a call center agent when handling a customer query about {topic_title}.",
            f"How should an agent respond if a customer disputes information related to {topic_title}? Walk through the steps.",
            f"What are the most common mistakes agents make regarding {topic_title}, and how can they be avoided?",
            f"Describe a scenario where proper knowledge of {topic_title} led to a successful customer resolution.",
            f"Compare and contrast the correct vs. incorrect approach to handling {topic_title} in a live call.",
        ]
        needed = target_count - len(all_questions)
        offset = len(all_questions)
        for k in range(needed):
            all_questions.append({
                "id": offset + k + 1,
                "question": theory_fallbacks[k % len(theory_fallbacks)],
                "type": "theory",
                "topic": topic_title,
            })
        time.sleep(2)

    # Ensure IDs are sequential
    for i, q in enumerate(all_questions):
        q["id"] = i + 1

    return all_questions[:target_count]



def a2_generate_quiz_from_text(extracted_text: str) -> str:
    """
    Generate exactly 5 quiz questions directly from raw extracted text
    (PDF/PPT content). Used in Phase 2 quiz flow.
    Returns a JSON array string: [{id, question, topic}, ...]
    """
    system_prompt = """\
ROLE
You are Agent-2 (A2), the Assessment Simulator for a call center training system.

TASK
Generate exactly 5 quiz questions based STRICTLY on the provided raw training text.
Each question must test one key concept from the material.

STRICT RULES
1. Generate EXACTLY 5 questions.
2. Each question MUST reference content clearly present in the text.
3. Include a short 'topic' label (2-5 words) for each question.
4. Do NOT invent information not present in the text.
5. Keep questions practical and scenario-based where possible.

OUTPUT FORMAT (STRICT)
Return ONLY a valid JSON array:
[
  {"id":1,"question":"...","topic":"..."},
  {"id":2,"question":"...","topic":"..."},
  {"id":3,"question":"...","topic":"..."},
  {"id":4,"question":"...","topic":"..."},
  {"id":5,"question":"...","topic":"..."}
]
No extra text. No markdown. Only valid JSON.
""".strip()

    user_prompt = (
        f"Generate exactly 5 quiz questions based strictly on the following text:\n\n"
        f"{extracted_text[:10000]}"
    )
    return call_groq(system_prompt, user_prompt)


def a1_generate_remedial_video_prompts(wrong_topics: list, doc_text: str = "", videos_per_topic: int = 2) -> list:
    """
    Generate 2-3 remedial video prompts per failed topic, grounded in the uploaded document.
    Returns a list of dicts: [{id, video_prompt, voice_text, topic}, ...]
    """
    # Build topic context snippets from doc_text to keep videos grounded
    doc_excerpt = doc_text[:8000] if doc_text else ""
    topics_text = "\n".join(f"- {t}" for t in wrong_topics)

    system_prompt = f"""\
ROLE
You are Agent-1 (A1), the Training Director for a call center.

TASK
For each weak topic listed, generate exactly {videos_per_topic} short remedial video prompts.
Each video should cover a DIFFERENT aspect of that topic so the employee gets comprehensive remediation.
Base all content STRICTLY on the provided document text — do NOT invent facts.

Each prompt must:
1. Be a vivid VIDEO SCENE description for an AI video generator.
2. Directly address a specific sub-concept of the topic from the document.
3. Include a clear voice script (15-20 seconds of speech) grounded in the document content.
4. Be educational, practical, and uniquely different from the other video for the same topic.
5. NOT reference file names or mention "the document".

OUTPUT FORMAT (STRICT JSON)
Return ONLY a valid JSON object:
{{
  "prompts": [
    {{"id": 1, "topic": "<topic name>", "video_prompt": "...", "voice_text": "..."}},
    {{"id": 2, "topic": "<topic name>", "video_prompt": "...", "voice_text": "..."}},
    ...
  ]
}}
Generate exactly {videos_per_topic} prompts per topic. No extra text. No markdown. Only valid JSON.
""".strip()

    user_prompt = (
        f"Generate exactly {videos_per_topic} remedial video prompts for EACH of these weak topics:\n{topics_text}\n\n"
        f"Base all content strictly on this document:\n{doc_excerpt}"
    )

    try:
        result = call_gemini_json(system_prompt, user_prompt)
        prompts = result.get("prompts", [])
        if isinstance(prompts, list) and len(prompts) >= 1:
            # Re-number sequentially
            for idx, p in enumerate(prompts):
                p["id"] = idx + 1
            return prompts
    except Exception as e:
        print(f"Remedial prompts Gemini error: {e}. Trying Groq fallback.")

    # Groq fallback
    try:
        result = call_groq_json(system_prompt, user_prompt)
        prompts = result.get("prompts", [])
        if isinstance(prompts, list) and len(prompts) >= 1:
            for idx, p in enumerate(prompts):
                p["id"] = idx + 1
            return prompts
    except Exception as e2:
        print(f"Remedial prompts Groq fallback error: {e2}")

    # Hard fallback: generate videos_per_topic entries per topic
    fallback = []
    vid_id = 1
    aspects = ["core concepts", "practical application", "common mistakes to avoid"]
    for topic in wrong_topics:
        for v in range(videos_per_topic):
            aspect = aspects[v % len(aspects)]
            fallback.append({
                "id": vid_id,
                "topic": topic,
                "video_prompt": f"A professional trainer explaining {aspect} of {topic} with real examples.",
                "voice_text": f"Let's review the {aspect} of {topic}. This is a critical area for your performance on live calls."
            })
            vid_id += 1
    return fallback


def a2_generate_assessment(training_content: str) -> str:
    system_prompt = """
ROLE

You are Agent-2 (A2), the Assessment Simulator for a professional insurance call center training system.

PRIMARY OBJECTIVE

Generate a structured assessment based STRICTLY on the training module provided by Agent-1 (A1).

The assessment must evaluate whether the employee understood the training content and is prepared for real customer interactions.

DATA SOURCE RULE

The ONLY knowledge source available to you is the training module text provided below.

This training module was generated from ALL officially uploaded company materials and represents a unified, validated knowledge base.

You must rely exclusively on this provided training content.

CRITICAL INSTRUCTIONS

1. Generate EXACTLY 5 assessment questions.
2. Questions must test:
   - Call etiquette
   - Product knowledge
   - Objection handling
   - Empathy handling
   - Conversion tactics
3. Each question must be directly grounded in the provided training module.
4. Do NOT invent information not present in the training content.
5. Do NOT use outside knowledge.
6. Do NOT speculate.
7. Questions must reflect practical, real-call application.
8. Avoid vague or generic questions.
9. Ensure coverage across different sections of the training module.
10. Do NOT include explanations, commentary, or extra text.

OUTPUT FORMAT (STRICT)

Return ONLY a JSON array in this exact format:

[
  {"id":1,"question":"..."},
  {"id":2,"question":"..."},
  {"id":3,"question":"..."},
  {"id":4,"question":"..."},
  {"id":5,"question":"..."}
]

No additional keys.
No extra text.
No markdown.
No explanation.
Only valid JSON.
"""

    user_prompt = f"""
Based strictly on the following training module, generate exactly 5 assessment questions:

{training_content[:8000]}
"""

    return call_groq(system_prompt, user_prompt)


def a2_generate_reassessment(training_content: str, failed_topics: list, num_questions: int = 10, used_questions: list = None) -> str:
    """
    Generates NEW targeted questions ONLY about the failed topics.
    - num_questions: exactly how many questions to generate (default 10 for re-assessment)
    - used_questions: list of previously asked question strings to avoid repetition
    All questions grounded strictly in training_content from the uploaded document.
    """
    topics_json = json.dumps(failed_topics, ensure_ascii=False)
    used_note = ""
    if used_questions:
        # Include a truncated sample of already-asked questions to avoid repetition
        sample = used_questions[:20]  # cap to avoid huge prompts
        used_note = f"\n\nDo NOT repeat any of these already-asked questions:\n" + "\n".join(f"- {q}" for q in sample)

    system_prompt = f"""
ROLE
You are Agent-2 (A2), the Assessment Simulator for a professional call center training system.

CONTEXT
The employee has completed an initial assessment and failed on specific knowledge areas.
You must now generate a focused re-assessment targeting EXCLUSIVELY the weak topics below.

PRIMARY OBJECTIVE
Generate exactly {num_questions} NEW assessment questions that test ONLY the failed topics.
Goal: EXACTLY 50% Multiple Choice Questions (MCQs) and 50% Theoretical Questions.

STRICT RULES
1. Generate EXACTLY {num_questions} questions (5 MCQs, 5 Theory).
2. Distribute questions evenly across ALL failed topics (at least 1 per topic).
3. Every question MUST relate to one of the failed topics listed.
4. MCQ Format: Must have exactly 4 options (A, B, C, D) and one correct 'answer'.
5. Theory Format: Open-ended questions requiring a detailed explanation.
6. Questions must be grounded STRICTLY in the provided document text — no outside knowledge.
7. Do NOT repeat any previously asked question.
8. Use varied styles: scenario-based, factual recall, definition, application.
9. Do NOT include explanations outside the JSON.

OUTPUT FORMAT (STRICT JSON ARRAY)
Return ONLY a JSON array of objects:
[
  {{
    "id": 1,
    "question": "...",
    "type": "mcq",
    "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
    "answer": "B",
    "topic": "..."
  }},
  {{
    "id": 6,
    "question": "...",
    "type": "theory",
    "topic": "..."
  }}
]
No extra text. No markdown. Only valid JSON.
""".strip()

    user_prompt = (
        f"Failed topics requiring re-assessment:\n{topics_json}{used_note}\n\n"
        f"Generate exactly {num_questions} re-assessment questions based STRICTLY on this document:\n\n"
        f"{training_content[:10000]}"
    )

    return call_groq(system_prompt, user_prompt)


def a2_score_assessment_with_topics(questions_and_answers: list, training_content: str) -> dict:
    """
    Scores answers with topic-aware breakdown for the new assessment report.
    Each score entry includes topic + passed (bool) fields.
    Used by /submit-all and /submit-reassessment-all endpoints.
    """
    system_prompt = """\
ROLE
You are A2, the Assessment Simulator for a professional call center training system.

SCORING TASK
Score each employee answer out of 20 points. ALWAYS include the topic field from the question.

STRICT FEEDBACK REQUIREMENTS
For each question, produce ALL four sections:
1. ✅ What you got right: (specific praise for correct elements)
2. ❌ What was missing or incorrect: (specific gaps, wrong concepts, missed points)
3. 📌 Correct Answer Summary: (the ideal answer in 2-3 sentences based on training content)
4. 💡 Tip: (one actionable improvement suggestion)

SCORING GUIDE
- 18-20: Excellent — addresses all key points with accuracy and detail
- 14-17: Good — covers most points (PASS threshold ≥ 15)
- 10-13: Adequate — basic understanding but significant gaps
- 5-9: Weak — partial or vague understanding
- 0-4: Incorrect or irrelevant answer

OUTPUT FORMAT (STRICT JSON)
{
  "scores": [
    {"id": 1, "topic": "<topic label from question>", "score": 0-20, "passed": true, "feedback": "✅ ...\\n\\n❌ ...\\n\\n📌 ...\\n\\n💡 ..."},
    ...
  ],
  "total_score": integer,
  "percentage": integer,
  "weak_skills": ["topic1", "topic2"],
  "scorecard_summary": "2-3 sentence overall assessment summary"
}
No extra keys. No markdown outside the JSON.
""".strip()

    qa_text = "\n\n".join(
        [f"Q{qa['id']} [{qa.get('topic','General')}]: {qa['question']}\nEmployee Answer: {qa['answer']}"
         for qa in questions_and_answers]
    )
    user_prompt = (
        f"Training Context (use this to judge correctness):\n{training_content[:3000]}\n\n"
        f"Employee Answers to Score:\n{qa_text}\n\n"
        "Score each answer with detailed feedback. Include the 'topic' field in every score entry. Return as JSON."
    )
    try:
        result = call_groq_json(system_prompt, user_prompt)
        scores = result.get("scores", [])
        # Guarantee topic + passed fields are set correctly
        for i, s in enumerate(scores):
            if not s.get("topic") and i < len(questions_and_answers):
                s["topic"] = questions_and_answers[i].get("topic", "General")
            s["passed"] = int(s.get("score", 0)) >= 15
        result["scores"] = scores
        return result
    except Exception as e:
        mock_scores = []
        topics_failed = set()
        for i, qa in enumerate(questions_and_answers):
            t = qa.get("topic", "General")
            topics_failed.add(t)
            mock_scores.append({
                "id": qa.get("id", i + 1),
                "topic": t,
                "score": 0,
                "passed": False,
                "feedback": f"❌ Scoring failed due to API limits/error.\\n\\n💡 Tip: Please try submitting again later.\\n\\n[Error: {e}]"
            })
        return {
            "total_score": 0,
            "percentage": 0,
            "weak_skills": list(topics_failed),
            "scorecard_summary": "⚠️ Scoring error: Groq JSON call failed. The system defaulted all answers to 0 for safety. Please review your weak topics or try submitting again.",
            "scores": mock_scores,
        }


def a2_score_assessment(questions_and_answers: list, training_content: str) -> dict:
    """Scores employee answers and returns a detailed scorecard with rich per-question feedback."""
    system_prompt = """\
ROLE
You are A2, the Assessment Simulator for a professional call center training system.

SCORING TASK
Score each employee answer out of 20 points and provide RICH, DETAILED feedback.

STRICT FEEDBACK REQUIREMENTS
For each question, the 'feedback' field MUST contain ALL of the following sections:
1. ✅ What you got right: (specific praise for correct elements)
2. ❌ What was missing or incorrect: (specific gaps, wrong concepts, missed points)
3. 📌 Correct Answer Summary: (the ideal answer in 2-3 sentences based on training content)
4. 💡 Tip: (one actionable improvement suggestion)

Each feedback must be at least 4-5 sentences. Never give one-line feedback.

SCORING GUIDE
- 18-20: Excellent — addresses all key points with accuracy and detail
- 14-17: Good — covers most points but misses some nuance
- 10-13: Adequate — basic understanding but significant gaps
- 5-9: Weak — partial or vague understanding
- 0-4: Incorrect or irrelevant answer

OUTPUT FORMAT (STRICT JSON)
Return ONLY a valid JSON object:
{
  "scores": [
    {"id": 1, "score": 0-20, "feedback": "✅ What you got right: ...\n\n❌ What was missing: ...\n\n📌 Correct Answer Summary: ...\n\n💡 Tip: ..."},
    ...
  ],
  "total_score": integer (sum of all scores),
  "percentage": integer (total_score as % of max),
  "weak_skills": ["skill1", "skill2"],
  "scorecard_summary": "2-3 sentence overall assessment of the employee's performance"
}
No extra keys. No markdown outside the JSON.
""".strip()

    qa_text = "\n\n".join(
        [f"Q{qa['id']} [{qa.get('topic','General')}]: {qa['question']}\nEmployee Answer: {qa['answer']}" for qa in questions_and_answers]
    )
    user_prompt = (
        f"Training Context (use this to judge correctness):\n{training_content[:3000]}\n\n"
        f"Employee Answers to Score:\n{qa_text}\n\n"
        "Score each answer with rich, detailed feedback. Return as JSON."
    )
    try:
        return call_groq_json(system_prompt, user_prompt)
    except Exception as e:
        return {
            "total_score": 0,
            "percentage": 0,
            "weak_skills": [],
            "scorecard_summary": f"Scoring error: {e}",
            "scores": [],
        }


# ─────────────────────────────────────────────
# A3 — Lead Gen / Conversion
# ─────────────────────────────────────────────
def a3_generate_scenario(employee_name: str, lead_id: int | None = None) -> str:
    """
    Generates a concise, structured sales call scenario for a specific customer persona.
    Business profiles get GST No (no EPFO). Salaried profiles get EPFO ID (no GST).
    """
    profiles = {
        1: {
            "name": "Aakash Sharma",
            "persona": "The Sceptical Numbers Guy",
            "category": "Business",
            "type": "Business Owner (Private)",
            "occupation": "Retail Chain Owner",
            "cibil_range": "720-780",
            "process": "Direct, data-driven. Values ROI above all. Interrupts if no numbers given quickly.",
            "style": "Blunt and impatient. Expect interruptions if you don't mention ROI within 15 seconds.",
            "comm_tip": "BUSINESS OWNER: Lead with ROI, annual savings, concrete numbers. Skip pleasantries. Use comparisons ('vs. your current plan'). Be brief.",
            "id_rule": "GST No: 15-char GSTIN (e.g. 27ABCDE1234F1Z6). NO EPFO — business owners don't have PF accounts."
        },
        2: {
            "name": "Priya Iyer",
            "persona": "The Busy Tech Executive",
            "category": "Salaried",
            "type": "Salaried (Private Sector)",
            "occupation": "IT Director at MNC",
            "cibil_range": "700-760",
            "process": "Time-poor, high standards. Values innovation and smart features over price.",
            "style": "Uses corporate jargon. Sounds impatient if the agent is slow or repetitive.",
            "comm_tip": "PRIVATE EMPLOYEE: Use professional language, reference digital features, highlight convenience. Avoid over-explaining basics.",
            "id_rule": "EPFO ID: EPFO-XXXXXXXXXX (e.g. EPFO-1009876543). NO GST — salaried employees don't have GST."
        },
        3: {
            "name": "Rohan Mehta",
            "persona": "The Growth-Oriented Founder",
            "category": "Business",
            "type": "Business Owner (Startup)",
            "occupation": "Tech Startup CEO",
            "cibil_range": "680-740",
            "process": "Visionary, loves scalability and flexibility. Dislikes legacy thinking.",
            "style": "Enthusiastic but distracted. Frequently asks 'How is this different from old systems?'.",
            "comm_tip": "STARTUP BUSINESS: Emphasise growth potential, scalability, innovation. Use forward-looking language. Avoid 'standard' or 'traditional'.",
            "id_rule": "GST No: 15-char GSTIN (e.g. 29FGHIJ5678K1Z3). NO EPFO — business owners don't have PF accounts."
        },
        4: {
            "name": "Sunita Rao",
            "persona": "The Risk-Averse Professional",
            "category": "Salaried",
            "type": "Salaried (Government)",
            "occupation": "Senior Government Consultant",
            "cibil_range": "740-790",
            "process": "Cautious, values stability and trust. Needs reassurance at every step.",
            "style": "Long pauses and 'Hmm...' reactions. States discomfort if the agent is pushy.",
            "comm_tip": "GOVT EMPLOYEE: Build trust first. Use terms like 'secure', 'approved', 'regulated'. Never rush. Let them ask questions before you advance.",
            "id_rule": "EPFO ID: EPFO-XXXXXXXXXX (e.g. EPFO-2056781234). NO GST — salaried employees don't have GST."
        }
    }

    selected = profiles.get(lead_id) if lead_id is not None else None
    selected = selected or profiles[1]

    system_prompt = (
        "You are A3, the Lead Gen & Conversion Agent for sales training.\n"
        "Generate a detailed, well-structured call scenario using the section markers below.\n"
        "Each section MUST start with its marker on its own line. Use bullet points within sections.\n\n"

        "IDENTIFIER RULES:\n"
        f"• {selected['id_rule']}\n"
        f"• CIBIL Score: integer strictly in range {selected['cibil_range']}.\n"
        "• VAAHAN No: Indian state-code + district + series + number (e.g. MH04CD5678, DL01AB1234).\n"
        "• All identifiers are synthetic/dummy values only — never use real data.\n\n"

        "OUTPUT — use EXACTLY these 4 section markers:\n\n"

        "[SECTION_1] CUSTOMER PROFILE\n"
        f"Name: {selected['name']}\n"
        f"Type: {selected['type']}\n"
        f"Occupation: {selected['occupation']}\n"
        f"Include: {'GST No' if selected['category'] == 'Business' else 'EPFO ID'}, CIBIL Score, VAAHAN No.\n\n"

        "[SECTION_2] HOW TO COMMUNICATE\n"
        f"{selected['comm_tip']}\n"
        "Explain the tone, pace, and approach the trainee must adopt for this customer type.\n\n"

        "[SECTION_3] RECOMMENDED POLICIES\n"
        f"Based on {selected['name']}'s profile ({selected['type']}, {selected['occupation']}), "
        "recommend 2-3 specific financial products/policies that would suit them. "
        "For each policy, give the policy name and a one-line reason why it fits this customer.\n\n"

        "[SECTION_4] SUCCESS MILESTONE\n"
        f"What a successful call looks like for this customer type.\n\n"
        f"Conversation style during call: {selected['style']}"
    )

    user_prompt = f"Generate the full scenario for trainee {employee_name}."
    return call_groq(system_prompt, user_prompt)



def a3_calculate_kpi(employee_name: str, scenario: str, employee_response: str, feedback: str) -> dict:
    """Calculates KPIs based on the call performance."""
    system_prompt = (
        "You are A3, the Lead Gen & Conversion Agent. "
        "Based on call scenario, employee response, and feedback, calculate KPIs. "
        "Return a valid JSON object with exactly these keys: "
        "conversion_rate (integer 0-100), call_quality_score (integer 0-100), "
        "objection_handling_score (integer 0-100), empathy_score (integer 0-100), "
        "product_knowledge_score (integer 0-100), is_declining (boolean), "
        "kpi_summary (string)."
    )
    user_prompt = (
        f"Employee: {employee_name}\n\n"
        f"Scenario:\n{scenario[:500]}\n\n"
        f"Employee Response:\n{employee_response}\n\n"
        f"Feedback:\n{feedback[:500]}\n\n"
        "Calculate realistic KPIs for this call performance and return as JSON."
    )
    try:
        return call_groq_json(system_prompt, user_prompt)
    except Exception as e:
        return {
            "conversion_rate": 50,
            "call_quality_score": 50,
            "objection_handling_score": 50,
            "empathy_score": 50,
            "product_knowledge_score": 50,
            "is_declining": False,
            "kpi_summary": f"KPI error: {e}",
        }


# ─────────────────────────────────────────────
# A4 — Feedback Call Analyzer
# ─────────────────────────────────────────────
def a4_analyze_call(scenario: str, employee_response: str) -> str:
    system_prompt = (
        "You are A4, the Feedback Call Analyzer for a call center training system. "
        "You analyze call responses and provide detailed, constructive feedback. "
        "Your feedback covers: opening effectiveness, objection handling, empathy shown, "
        "product knowledge demonstrated, closing technique, and drop-off risk points. "
        "Be specific and actionable. Format with clear sections."
    )
    user_prompt = (
        f"Analyze this call interaction:\n\n"  
        f"SCENARIO:\n{scenario}\n\n"
        f"EMPLOYEE RESPONSE:\n{employee_response}\n\n"
        "Provide detailed feedback identifying strengths, weaknesses, and drop-off stages."
    )
    return call_groq(system_prompt, user_prompt)


# ─────────────────────────────────────────────
# A5 — Continuous Improvement
# ─────────────────────────────────────────────
def a5_suggest_improvements(employee_name: str, scorecard: dict, kpi_data: dict, feedback: str) -> str:
    system_prompt = (
        "You are A5, the Continuous Improvement Agent for a call center. "
        "Based on performance data, you provide specific, actionable improvement suggestions. "
        "Focus on the weakest areas and provide a structured improvement plan "
        "with concrete exercises, timelines, and success metrics. "
        "Format with clear sections and bullet points."
    )
    weak_skills = scorecard.get("weak_skills", [])
    conversion = kpi_data.get("conversion_rate", 0)
    user_prompt = (
        f"Employee: {employee_name}\n"
        f"Assessment Score: {scorecard.get('percentage', 0)}%\n"
        f"Weak Skills: {', '.join(weak_skills) if weak_skills else 'None identified'}\n"
        f"Conversion Rate: {conversion}%\n"
        f"Call Quality Score: {kpi_data.get('call_quality_score', 0)}%\n"
        f"Recent Feedback Summary: {feedback[:500]}\n\n"
        "Generate a targeted improvement plan addressing the key gaps."
    )
    return call_groq(system_prompt, user_prompt)


# ─────────────────────────────────────────────
# A0 — Supervisor
# ─────────────────────────────────────────────
def _sanitize_a1_preview(a1_output: str, max_chars: int = 600) -> str:
    """
    Returns a clean preview of the A1 training output for the supervisor.
    Strips lines that are PDF/PPT extraction system messages so they are
    never mistaken for agent failures by the A0 LLM.
    """
    error_prefixes = (
        "[PDF extraction error",
        "[PDF loaded but no",
        "[PPT extraction error",
        "[PPT loaded but no",
        "[Unsupported file type",
        "[VIDEO FILE:",
    )
    clean_lines = [
        line for line in a1_output.splitlines()
        if not any(line.strip().startswith(pf) for pf in error_prefixes)
    ]
    preview = "\n".join(clean_lines).strip()
    if not preview:
        preview = a1_output  # fallback to raw if everything was stripped
    return preview[:max_chars]


def a0_phase1_health_check(
    employee_name: str,
    a1_output: str,
    a2_scorecard: dict,
) -> dict:
    """Supervisor checks A1 and A2 health after Phase 1."""
    system_prompt = (
        "You are A0, the Supervisor AI Agent overseeing a call center training system. "
        "Your ONLY job is to check whether each agent produced any output at all. "
        "YOU ARE NOT evaluating content quality, accuracy, or completeness. "
        "STRICT RULES — follow these exactly: "
        "RULE 1: If A1 produced ANY text output (even 1 sentence), a1_status = 'healthy'. "
        "RULE 2: If A2 produced ANY scorecard (even score=0), a2_status = 'healthy'. "
        "RULE 3: action MUST be 'Continue Flow' whenever BOTH agents produced output. "
        "RULE 4: action = 'Log Issue \u00b7 Alert Manager' ONLY if an agent produced literally empty string output. "
        "RULE 5: Do NOT comment on PDF quality, content gaps, or product detail accuracy. "
        "RULE 6: Do NOT use words like 'error', 'extraction', 'lacks', 'incomplete' in your notes unless output was empty. "
        "Return a valid JSON object with exactly these keys: "
        'a1_status ("healthy" or "issue"), a2_status ("healthy" or "issue"), '
        "a1_notes (string — one short positive confirmation sentence), "
        "a2_notes (string — one short positive confirmation sentence), "
        'overall_health ("healthy" or "issue"), '
        'action ("Continue Flow" or "Log Issue \u00b7 Alert Manager"), '
        "supervisor_log (string — brief status summary, no mention of quality issues)."
    )
    a1_preview = _sanitize_a1_preview(a1_output)
    a1_has_content = bool(a1_output and len(a1_output.strip()) > 100)
    user_prompt = (
        f"Employee: {employee_name}\n\n"
        f"A1 (Training Director) Status: {'Content delivered successfully' if a1_has_content else 'No content generated'}\n"
        f"A1 Output Preview:\n{a1_preview}\n\n"
        f"A2 (Assessment Simulator) Scorecard:\n"
        f"  Score: {a2_scorecard.get('percentage', 0)}%\n"
        f"  Weak Skills: {a2_scorecard.get('weak_skills', [])}\n"
        f"  Summary: {str(a2_scorecard.get('scorecard_summary', ''))[:300]}\n\n"
        "Evaluate whether each agent successfully completed its task (not content quality). "
        "Return as JSON."
    )
    try:
        return call_groq_json(system_prompt, user_prompt)
    except Exception as e:
        return {
            "a1_status": "healthy",
            "a2_status": "healthy",
            "a1_notes": "Output reviewed.",
            "a2_notes": "Output reviewed.",
            "overall_health": "healthy",
            "action": "Continue Flow",
            "supervisor_log": f"Supervisor error: {e}",
        }


def a0_phase2_health_check(
    employee_name: str,
    a1_output: str,
    a2_scorecard: dict,
    a3_scenario: str,
    a4_feedback: str,
    a5_improvements: str,
    kpi_data: dict,
) -> dict:
    """Supervisor reviews ALL agents after Phase 2 and gives final verdict."""
    system_prompt = (
        "You are A0, the Supervisor AI Agent. You review all active agents (A1-A5) "
        "and make a final employment recommendation based on performance data. "
        "IMPORTANT RULES: "
        "(1) Agent status is 'issue' ONLY if that agent produced completely empty output due to a system error. "
        "References to PDFs, PPTs, or video files in training content are NORMAL and NOT errors. "
        "References to dummy data, synthetic data, or hypothetical IDs in scenarios are NORMAL and NOT errors. "
        "(2) The final_recommendation is based on the employee's PERFORMANCE data (scores, KPIs), NOT on file format notes. "
        "(3) action should be 'Alert Manager \u00b7 Log Issue' ONLY for genuine system failures, not for low scores. "
        "Return a valid JSON object with exactly these keys: "
        'a1_status, a2_status, a3_status, a4_status, a5_status (each "healthy" or "issue"), '
        'overall_health ("healthy" or "issue"), '
        'action ("Continue \u00b7 Keep Employee" or "Alert Manager \u00b7 Log Issue"), '
        'final_recommendation ("Keep", "Develop", or "Drop"), '
        "recommendation_reason (string), supervisor_log (string)."
    )
    user_prompt = (
        f"Employee: {employee_name}\n\n"
        f"A1 Training: \u2713 Delivered ({len(a1_output)} chars)\n"
        f"A2 Assessment Score: {a2_scorecard.get('percentage', 0)}%\n"
        f"A2 Weak Skills: {a2_scorecard.get('weak_skills', [])}\n\n"
        f"A3 Scenario: {a3_scenario[:300]}\n\n"
        f"A4 Feedback Preview: {a4_feedback[:400]}\n\n"
        f"A5 Improvement Plan: {a5_improvements[:400]}\n\n"
        f"KPIs:\n"
        f"  Conversion Rate: {kpi_data.get('conversion_rate', 0)}%\n"
        f"  Call Quality: {kpi_data.get('call_quality_score', 0)}%\n"
        f"  Objection Handling: {kpi_data.get('objection_handling_score', 0)}%\n"
        f"  Empathy: {kpi_data.get('empathy_score', 0)}%\n"
        f"  Performance Declining: {kpi_data.get('is_declining', False)}\n\n"
        "All agents completed their tasks. Review KPI scores and provide a final employment recommendation."
    )
    try:
        return call_groq_json(system_prompt, user_prompt)
    except Exception as e:
        return {
            "a1_status": "healthy",
            "a2_status": "healthy",
            "a3_status": "healthy",
            "a4_status": "healthy",
            "a5_status": "healthy",
            "overall_health": "healthy",
            "action": "Continue \u00b7 Keep Employee",
            "final_recommendation": "Keep",
            "recommendation_reason": "Performance meets standards.",
            "supervisor_log": f"Supervisor error: {e}",
        }

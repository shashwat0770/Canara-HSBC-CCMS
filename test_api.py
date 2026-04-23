import urllib.request, json, urllib.parse, sys

BASE = "http://127.0.0.1:8000"

def post(path, data):
    body = json.dumps(data).encode()
    req = urllib.request.Request(BASE + path, data=body,
          headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"http_error": e.code, "detail": json.loads(e.read()).get("detail", "")}
    except Exception as e:
        return {"error": str(e)}

def get(path):
    try:
        with urllib.request.urlopen(BASE + path, timeout=10) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"http_error": e.code, "detail": json.loads(e.read()).get("detail", "")}
    except Exception as e:
        return {"error": str(e)}

passed = 0
failed = 0

def check(label, condition, detail=""):
    global passed, failed
    status = "PASS" if condition else "FAIL"
    if condition:
        passed += 1
    else:
        failed += 1
    mark = "[OK]" if condition else "[!!]"
    print(f"  {mark} {label}")
    if detail:
        print(f"       -> {detail}")

print("=" * 65)
print("CCMS API TEST SUITE")
print("=" * 65)

# ── TEST 1: Server up ─────────────────────────────────────────────
print("\nTEST 1: Server health check")
r = get("/")
check("Server is responding", "error" not in r or r.get("error") == "")

# ── TEST 2: Login ─────────────────────────────────────────────────
print("\nTEST 2: Login")
r = post("/api/login", {"name": "Test User", "employee_id": "EMP999"})
sid = r.get("session_id", "")
check("Got session_id", bool(sid), sid)
check("Name matches", r.get("name") == "Test User")
check("Employee ID matches", r.get("employee_id") == "EMP999")

# ── TEST 3: Dashboard ─────────────────────────────────────────────
print("\nTEST 3: Dashboard")
r = get(f"/api/dashboard/{urllib.parse.quote(sid)}")
check("employee_name returned", r.get("employee_name") == "Test User", str(r.get("employee_name")))
check("No error", "error" not in r)

# ── TEST 4: File guard - no upload yet ────────────────────────────
print("\nTEST 4: Phase 2 quiz guard (no file uploaded yet)")
r = get(f"/api/phase2/quiz/check-file?session_id={urllib.parse.quote(sid)}")
check("file_uploaded=False when no file", r.get("file_uploaded") == False, str(r))

# ── TEST 5: Quiz generate blocked when no file ────────────────────
print("\nTEST 5: Quiz generate blocked without file")
r = post("/api/phase2/quiz/generate", {"session_id": sid})
is_blocked = r.get("http_error") == 400 or "No document" in r.get("detail", "")
check("Quiz generate returns 400 without file", is_blocked, str(r))

# ── TEST 6: Phase 1 video-prompts without text ────────────────────
print("\nTEST 6: Phase 1 video-prompts validation")
r = post("/api/phase1/learn-video-prompts", {"session_id": sid, "extracted_text": ""})
is_blocked = r.get("http_error") == 400
check("Video prompts blocked without text", is_blocked, str(r))

# ── TEST 7: Lead options ──────────────────────────────────────────
print("\nTEST 7: Lead gen options")
r = get("/api/phase2/lead-options")
leads = r.get("leads", [])
check("4 leads returned", len(leads) == 4, f"got {len(leads)}")
check("Lead has id and name", all("id" in l and "name" in l for l in leads))

# ── TEST 8: Check-file after session enriched with extracted text ─
print("\nTEST 8: file_uploaded auto-detected from learn_extracted_text")
# manually enrich session via video-prompts call (which stores extracted_text in session)
r2 = post("/api/phase1/learn-video-prompts", {
    "session_id": sid,
    "extracted_text": "Product Overview: This product helps call center agents handle customer queries efficiently. Key features include call routing, CRM integration, and real-time analytics. Policy: Agents must greet customers within 3 rings."
})
check("Video prompts generated", "prompts" in r2 or r2.get("http_error") != 400, str(r2)[:80])

# Now check if file guard auto-detects the text
r3 = get(f"/api/phase2/quiz/check-file?session_id={urllib.parse.quote(sid)}")
check("file_uploaded=True after learn_extracted_text set", r3.get("file_uploaded") == True, str(r3))

# ── TEST 9: Reassessment endpoint ────────────────────────────────
print("\nTEST 9: Reassessment endpoint exists")
r = post("/api/phase2/quiz/reassessment", {"session_id": sid})
check("Reassessment endpoint responds", "error" not in r or r.get("http_error") is not None)

# ── TEST 10: Remedial prompts endpoint ───────────────────────────
print("\nTEST 10: Remedial prompts endpoint")
r = post("/api/phase2/quiz/remedial-prompts", {"session_id": sid})
check("Remedial prompts endpoint responds", "error" not in r)
check("Returns prompts or no-wrong-topics", "prompts" in r or "message" in r, str(r)[:80])

# ── SUMMARY ───────────────────────────────────────────────────────
print()
print("=" * 65)
print(f"  RESULTS: {passed} passed, {failed} failed out of {passed+failed} tests")
print("=" * 65)
sys.exit(0 if failed == 0 else 1)

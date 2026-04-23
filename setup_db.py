import psycopg2
import os
from dotenv import load_dotenv

load_dotenv()

conn = psycopg2.connect(
    host=os.getenv("POSTGRES_HOST", "localhost"),
    port=os.getenv("POSTGRES_PORT", "5432"),
    database=os.getenv("POSTGRES_DB", "ccms"),
    user=os.getenv("POSTGRES_USER", "postgres"),
    password=os.getenv("POSTGRES_PASSWORD", ""),
)
cursor = conn.cursor()

# ── Create complaints table ───────────────────────────────────────────────────
cursor.execute("""
CREATE TABLE IF NOT EXISTS complaints (
    complaint_id    TEXT PRIMARY KEY,
    subject         TEXT,
    text            TEXT,
    date_received   TIMESTAMP DEFAULT NOW(),
    repeat_count    INT DEFAULT 0,
    channel         TEXT DEFAULT 'EMAIL',
    file_name       TEXT
);
""")
print("✅ complaints table created")

# ── Create trustpilot_reviews table ──────────────────────────────────────────
cursor.execute("""
CREATE TABLE IF NOT EXISTS trustpilot_reviews (
    complaint_id    TEXT PRIMARY KEY,
    subject         TEXT,
    review_text     TEXT,
    timestamp       TIMESTAMP DEFAULT NOW(),
    repeat_count    INT DEFAULT 0,
    channel         TEXT DEFAULT 'WEB',
    rating          FLOAT,
    platform        TEXT DEFAULT 'Trustpilot'
);
""")
print("✅ trustpilot_reviews table created")

# ── Seed complaints table with test data ──────────────────────────────────────
test_complaints = [
    (
        "C-001",
        "Unauthorized transaction on my account",
        "I noticed a suspicious transaction of £450 on my account on 5th April that I did not make. "
        "I have never shopped at this merchant. This looks like fraud. Please investigate immediately "
        "and refund my money. I am very worried about the security of my account.",
        "EMAIL", 0
    ),
    (
        "C-002",
        "Cannot log into my online banking",
        "I have been unable to access my online banking portal for the past 3 days despite using the "
        "correct password and credentials. The page just shows a 500 error. I need urgent access to "
        "make bill payments. Please fix this system issue as soon as possible.",
        "EMAIL", 2
    ),
    (
        "C-003",
        "Charged twice for the same transaction",
        "I was charged twice for a payment of £120 to my electricity provider on 3rd April. "
        "My statement clearly shows two identical debits on the same day. I want a refund of "
        "the duplicate charge immediately. This is a billing error on your part.",
        "EMAIL", 1
    ),
    (
        "C-004",
        "Debit card not working at ATM",
        "My debit card has been declined at three different ATMs today. I have sufficient balance "
        "in my account. The card was working fine yesterday. I need this resolved urgently as I "
        "cannot access my cash. Please unblock my card or send a replacement.",
        "EMAIL", 0
    ),
    (
        "C-005",
        "Need to update my registered phone number",
        "I recently changed my phone number and need to update it in my banking profile for OTP "
        "verification. Please guide me on how to update my contact details. My old number is no "
        "longer active so I cannot receive OTPs.",
        "EMAIL", 0
    ),
    (
        "C-006",
        "CRITICAL URGENT EMERGENCY",
        "hello",
        "EMAIL", 0
    ),
    (
        "C-007",
        "Phishing email received",
        "I received a suspicious email claiming to be from your bank asking me to verify my account "
        "details by clicking a link. I did not click it but I am concerned my details may have been "
        "compromised. Someone may have attempted identity theft. Please check if my account has been "
        "accessed from any unknown devices.",
        "EMAIL", 4
    ),
    (
        "C-008",
        "Wrong interest rate applied on loan",
        "The interest rate applied on my personal loan statement this month is 14.5% whereas my "
        "agreement clearly states 11.2%. I have been overcharged by a significant amount. This is "
        "a billing error and I want it corrected and the excess amount refunded immediately.",
        "EMAIL", 3
    ),
]

cursor.executemany("""
INSERT INTO complaints (complaint_id, subject, text, channel, repeat_count)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (complaint_id) DO NOTHING;
""", test_complaints)
print(f"✅ {len(test_complaints)} test complaints seeded")

# ── Seed trustpilot_reviews table ─────────────────────────────────────────────
test_reviews = [
    (
        "TP-001",
        "Terrible customer service",
        "I have been waiting for 2 weeks for a response to my fraud complaint. No one picks up the "
        "phone and the chat support is useless. I will be taking legal action if this is not resolved. "
        "Extremely disappointed with this bank.",
        1, 2.0
    ),
    (
        "TP-002",
        "Great experience overall",
        "Really happy with the mobile app. It is fast, easy to use and transfers are instant. "
        "Customer support was also very helpful when I had a query about my statement.",
        0, 5.0
    ),
    (
        "TP-003",
        "App keeps crashing",
        "The mobile banking app has been crashing every time I try to open it for the last 5 days. "
        "I cannot check my balance or make any payments. This is completely unacceptable for a major "
        "bank. The system is clearly broken and nobody seems to care.",
        2, 1.0
    ),
    (
        "TP-004",
        "Hidden charges on my account",
        "I noticed several unexplained fees on my account this month totalling £85. Nobody informed "
        "me about these charges. I want a full explanation and a refund. This is not what I signed "
        "up for when I opened this account.",
        1, 2.0
    ),
    (
        "TP-005",
        "Fast account opening",
        "Opened my account online in under 10 minutes. Very smooth process and the welcome pack "
        "arrived quickly. So far so good.",
        0, 4.0
    ),
]

cursor.executemany("""
INSERT INTO trustpilot_reviews (complaint_id, subject, review_text, repeat_count, rating)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (complaint_id) DO NOTHING;
""", test_reviews)
print(f"✅ {len(test_reviews)} test Trustpilot reviews seeded")

conn.commit()
cursor.close()
conn.close()

print("\n🎉 Database setup complete. Now run: python3 Intent.py")

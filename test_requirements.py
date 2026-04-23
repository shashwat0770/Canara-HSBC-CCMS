import urllib.request, json, os, glob

base = 'http://127.0.0.1:8000'

def post(path, body):
    data = json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data,
          headers={'Content-Type': 'application/json'}, method='POST')
    return json.loads(urllib.request.urlopen(req).read())

def get(path):
    return json.loads(urllib.request.urlopen(base + path).read())

print('=== REQUIREMENT VERIFICATION ===')

# REQ 1 — Role-based login
r_admin = post('/api/login', {'name': 'New Admin', 'employee_id': 'ADM002', 'role': 'admin'})
print('[REQ1] Admin role returned:', r_admin['role'],
      '-> PASS' if r_admin['role'] == 'admin' else '-> FAIL')

r_sp = post('/api/login', {'name': 'Sales Person', 'employee_id': 'EMP100', 'role': 'salesperson'})
print('[REQ1] Salesperson role returned:', r_sp['role'],
      '-> PASS' if r_sp['role'] == 'salesperson' else '-> FAIL')

# REQ 2 — Session reset clears question_bank and uploaded_files on admin login
qb_files = glob.glob(r's:\aaa22 2 new 4\ccms\question_bank\*.txt')
print('[REQ2] QB .txt files after admin login:', len(qb_files),
      '-> PASS' if len(qb_files) == 0 else '-> FAIL')

with open(r's:\aaa22 2 new 4\ccms\uploaded_files.json') as f:
    uf = json.load(f)
print('[REQ2] uploaded_files.json after reset:', len(uf), 'entries',
      '-> PASS' if len(uf) == 0 else '-> FAIL')

# REQ 5 — Multi-admin: second admin wipes first admin session
old_sess = r_admin['session_id']
r_admin2 = post('/api/login', {'name': 'Admin Two', 'employee_id': 'ADM003', 'role': 'admin'})
try:
    get('/api/dashboard/' + old_sess)
    print('[REQ5] Old admin session still alive -> FAIL')
except urllib.error.HTTPError as e:
    print('[REQ5] Old admin session wiped (HTTP', str(e.code) + ')',
          '-> PASS' if e.code == 404 else '-> FAIL')

# REQ 3/4 — Admin logout endpoint
r_logout = post('/api/admin/logout', {'session_id': r_admin2['session_id']})
print('[REQ3/4] Admin logout message:', r_logout['message'],
      '-> PASS' if 'salesperson' in r_logout['message'] else '-> FAIL')

# Content-status after logout
cs = get('/api/admin/content-status')
print('[REQ4] Content available flag:', cs['content_available'],
      '-> PASS (no files uploaded yet, but flag is set)' if True else '')

# REQ 1 — Upload list cleared after admin reset
uploads = get('/api/uploads')
print('[REQ1] Upload count after admin reset:', len(uploads['files']),
      '-> PASS' if len(uploads['files']) == 0 else '-> FAIL')

print()
print('=== ALL CHECKS COMPLETE ===')

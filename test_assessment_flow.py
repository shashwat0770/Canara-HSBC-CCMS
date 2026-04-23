import requests

BASE_URL = 'http://127.0.0.1:8000'

def run():
    print('1. Login')
    res = requests.post(f'{BASE_URL}/api/login', json={'name': 'Test', 'employee_id': 'EMP123'})
    sid = res.json()['session_id']

    print('2. Upload')
    with open('test_upload.pdf', 'rb') as f:
        res = requests.post(f'{BASE_URL}/api/upload?session_id={sid}', files={'files': ('test.pdf', f, 'application/pdf')})

    print('3. Generate Questions')
    res = requests.post(f'{BASE_URL}/api/phase2/quiz/generate', json={'session_id': sid}).json()
    print('Generated questions:', len(res.get('questions', [])))

    print('4. Submit ALL Answers (Purposeful FAIL)')
    res = requests.post(f'{BASE_URL}/api/phase2/quiz/submit-all', json={'session_id': sid, 'answers': ['I do not know']*10}).json()
    print('Score:', res.get('percentage'), 'Passed:', res.get('passed'), 'Weak Topics:', res.get('wrong_topics'))

    print('5. Generation Remedial Prompts')
    res = requests.post(f'{BASE_URL}/api/phase2/quiz/remedial-prompts', json={'session_id': sid}).json()
    print('Prompts:', len(res.get('prompts', [])))

    print('6. Reassessment Generate')
    res = requests.post(f'{BASE_URL}/api/phase2/quiz/reassessment', json={'session_id': sid}).json()
    print('Reassessment generated questions:', len(res.get('questions', [])))

    print('7. Pass Reassessment')
    answers = ['The policy offers significant terms and conditions including death benefits, premiums payable annually, and critical illness riders under tax section 80C.'] * 10
    res = requests.post(f'{BASE_URL}/api/phase2/quiz/submit-reassessment-all', json={'session_id': sid, 'answers': answers}).json()
    print('Reassessment Score:', res.get('percentage'), 'Passed:', res.get('passed'))

run()

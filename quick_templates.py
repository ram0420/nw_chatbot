"""Ready-made answers for common symptoms. Shown instantly, no LLM call.

Edit TEMPLATES to add or change answers. Matching rules (see match_template):
- Spaces are ignored and English is lowercased before matching.
- A template matches when, for every group in `all`, at least one word of
  that group appears in the question.
- The first matching template wins, so put specific symptoms first
  (for example Wi-Fi password before Wi-Fi not connecting).
Python 3.9+, standard library only.
"""

WIFI = ['wifi', 'wi-fi', '와이파이', '무선']
VPN = ['vpn']
WIRED = ['랜선', '유선', '이더넷', '랜케이블']
# No bare 'id': it would match words such as 'android'. "ID/PW" still matches 'pw'.
PASSWORD = ['비밀번호', '비번', '암호', 'pw', 'password', '아이디', 'id/']
DROPS = ['끊겨', '끊어', '끊김', '끊기', '끊긴', '끊켜']
SLOW = ['느려', '느림', '느리', '속도']
FAILS = ['안돼', '안되', '안됨', '안됩', '안잡', '안붙', '안열', '못해', '못하',
         '실패', '연결이안', '접속이안', '연결안', '접속안', '불가', '없어', '없음', '없다']

TEMPLATES = [
    {
        'name': 'wifi_password',
        'all': [WIFI, PASSWORD],
        'answer': """Wi-Fi 이름(ID)이나 비밀번호가 기억나지 않으시는군요. 아래를 확인해 주세요.
1. 회사 Wi-Fi가 사내 계정으로 로그인하는 방식이라면, 평소 쓰는 사내 계정 ID와 비밀번호를 입력해 보세요.
2. 이 PC가 예전에 연결했던 Wi-Fi라면 비밀번호가 저장되어 있을 수 있습니다. 설정 > 네트워크 및 인터넷 > Wi-Fi에서 해당 Wi-Fi의 속성을 확인해 보세요.
3. 비밀번호를 추측해서 여러 번 입력하지 마세요. 계정이 잠길 수 있습니다.
4. 그래도 모르시면 IT 지원 부서에 Wi-Fi 정보나 비밀번호 재설정을 요청하세요.
확인 질문: 회사 Wi-Fi인가요, 집이나 외부 Wi-Fi인가요?""",
    },
    {
        'name': 'wifi_drops',
        'all': [WIFI, DROPS],
        'answer': """Wi-Fi가 자주 끊기는 문제를 아래 순서로 확인해 주세요.
1. 공유기(AP)와 가까운 곳에서도 끊기는지 확인해 보세요.
2. 휴대폰 핫스팟 같은 다른 Wi-Fi에서도 끊기는지 확인해 보세요.
3. 연결할 Wi-Fi를 '저장 안 함'으로 삭제한 뒤 다시 연결해 보세요.
4. PC를 다시 시작해 보세요.
확인 질문: 특정 장소에서만 끊기나요, 어디서나 끊기나요?""",
    },
    {
        'name': 'wifi_slow',
        'all': [WIFI, SLOW],
        'answer': """Wi-Fi 속도가 느린 문제를 아래 순서로 확인해 주세요.
1. 공유기(AP)와 가까운 곳에서 다시 확인해 보세요.
2. 큰 파일 다운로드나 Windows 업데이트가 진행 중인지 확인하세요.
3. 여러 사이트에서 모두 느린지, 특정 사이트만 느린지 확인하세요.
4. PC를 다시 시작해 보세요.
확인 질문: 주변 동료분들도 같은 Wi-Fi에서 느린가요?""",
    },
    {
        'name': 'wifi_fails',
        'all': [WIFI, FAILS],
        'answer': """Wi-Fi 연결 문제를 아래 순서로 확인해 주세요.
1. 작업 표시줄에서 Wi-Fi가 켜져 있는지 확인하세요.
2. 비행기 모드가 꺼져 있는지 확인하세요.
3. 연결할 Wi-Fi를 '저장 안 함'으로 삭제한 뒤 다시 연결해 보세요.
4. PC를 다시 시작해 보세요.
확인 질문: 다른 기기(휴대폰 등)는 같은 Wi-Fi에 연결되나요?""",
    },
    {
        'name': 'vpn_drops',
        'all': [VPN, DROPS],
        'answer': """VPN이 자주 끊기는 문제를 아래 순서로 확인해 주세요.
1. VPN을 끈 상태에서도 인터넷이 끊기는지 확인해 보세요.
2. 가능하면 랜선(유선)으로 연결한 뒤 다시 확인해 보세요.
3. VPN 프로그램을 완전히 종료한 뒤 다시 실행해 보세요.
확인 질문: 일정한 시간이 지나면 끊기나요, 불규칙하게 끊기나요?""",
    },
    {
        'name': 'vpn_fails',
        'all': [VPN, FAILS],
        'answer': """VPN 접속 문제를 아래 순서로 확인해 주세요.
1. VPN 없이 일반 사이트가 열리는지 확인하세요.
2. VPN 계정 ID와 비밀번호를 정확히 입력했는지 확인하세요. (Caps Lock, 한/영 키 확인)
3. VPN 프로그램을 완전히 종료한 뒤 다시 실행해 보세요.
4. PC를 다시 시작해 보세요.
확인 질문: 화면에 오류 메시지나 오류 코드가 나오나요?""",
    },
    {
        'name': 'wired_fails',
        'all': [WIRED, FAILS],
        'answer': """유선(랜선) 연결 문제를 아래 순서로 확인해 주세요.
1. 랜선이 PC와 벽(또는 공유기) 양쪽에 단단히 꽂혀 있는지 확인하세요.
2. 랜선을 뽑았다가 10초 뒤 다시 꽂아 보세요.
3. 다른 사이트도 열리지 않는지 확인하세요.
4. PC를 다시 시작해 보세요.
확인 질문: 화면 오른쪽 아래 네트워크 아이콘에 X 표시나 지구본 모양이 보이나요?""",
    },
    {
        'name': 'internet_slow',
        'all': [['인터넷', '네트워크', '사이트', '웹'], SLOW],
        'answer': """인터넷 속도가 느린 문제를 아래 순서로 확인해 주세요.
1. 여러 사이트에서 모두 느린지, 특정 사이트만 느린지 확인하세요.
2. 큰 파일 다운로드나 Windows 업데이트가 진행 중인지 확인하세요.
3. Wi-Fi를 쓰고 계시다면 공유기와 가까운 곳에서 다시 확인해 보세요.
4. PC를 다시 시작해 보세요.
확인 질문: 유선(랜선)과 Wi-Fi 중 어느 쪽으로 연결하고 계신가요?""",
    },
]


def _normalize(text):
    return ''.join(text.lower().split())


def match_template(question):
    """Return the first matching template dict, or None."""
    q = _normalize(question)
    for t in TEMPLATES:
        if all(any(word in q for word in group) for group in t['all']):
            return t
    return None

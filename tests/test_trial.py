"""Ten questions/day: no token tricks, local-day rollover, stable users, atomic accounting."""
from __future__ import annotations

from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

import config
from agent.agent import SalesAgent
from agent.state import Session
from agent.trial import FREE_TRIAL_ENDED_AR, TrialStore
from api import create_app


class Clock:
    def __init__(self, value):
        self.value = value

    def __call__(self):
        return self.value


def test_every_answer_counts_one_regardless_of_tokens_and_resets_next_day(tmp_path):
    path = tmp_path / 'trial.sqlite3'
    clock = Clock(datetime(2026, 12, 4, 20, tzinfo=timezone.utc))  # 22:00 in Cairo
    store = TrialStore(str(path), 10, 'Africa/Cairo', clock)
    for i in range(10):
        lease = store.reserve('user:alice')
        assert lease is not None
        assert store.finish(lease, 100_000 if i % 2 else 0, successful=True) == 1
        assert store.status('user:alice') == (i+1, 10)
    assert store.reserve('user:alice') is None
    assert store.is_exhausted('user:alice')
    # Reconnecting or recreating store on same day must not refresh balance.
    other = TrialStore(str(path), 10, 'Africa/Cairo', clock)
    assert other.reserve('user:alice') is None
    assert other.status('user:bob') == (0, 10)
    # Day rollover in Cairo (00:01 on Dec 5), not in the server's timezone.
    clock.value = datetime(2026, 12, 4, 22, 1, tzinfo=timezone.utc)
    assert other.status('user:alice') == (0, 10)
    lease = other.reserve('user:alice')
    assert other.finish(lease, successful=True) == 1
    assert other.status('user:alice') == (1, 10)
    clock.value = datetime(2026, 12, 4, 21, 59, tzinfo=timezone.utc)
    assert other.status('user:alice') == (10, 10)



def test_day_boundary_observes_egypt_summer_dst(tmp_path):
    clock = Clock(datetime(2026, 7, 4, 20, 59, tzinfo=timezone.utc))  # 23:59 local (UTC+3)
    store = TrialStore(str(tmp_path / 'dst.sqlite3'), 1, 'Africa/Cairo', clock)
    lease = store.reserve('summer-user')
    assert store.finish(lease, successful=True) == 1
    assert store.is_exhausted('summer-user')
    clock.value = datetime(2026, 7, 4, 21, 1, tzinfo=timezone.utc)  # 00:01 local
    assert store.status('summer-user') == (0, 1)
    assert store.reserve('summer-user') is not None


def test_tenth_answer_does_not_poison_cached_answers_for_next_day(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path, max_questions=1)
    class Tools:
        class catalog:
            version = 1
    agent = SalesAgent(tools=Tools(), llm=object())
    def fake_answer(message, session):
        session.degraded = False
        session.search_reason = ''
        session.messages += [{'role': 'user', 'content': message},
                             {'role': 'assistant', 'content': 'تم'}]
        return 'تم'
    monkeypatch.setattr(agent, '_run', fake_answer)
    session = Session(trial_subject='api:user:cache')
    assert FREE_TRIAL_ENDED_AR in agent.run('عايز هودي', session)
    assert session.reply_cache == {}


def test_failed_response_is_refunded_and_finishing_twice_does_not_double_charge(tmp_path):
    store = TrialStore(str(tmp_path / 'refund.sqlite3'), 2)
    lease = store.reserve('alice')
    assert store.finish(lease, successful=False) == 0
    assert store.status('alice') == (0, 2)
    lease = store.reserve('alice')
    assert store.finish(lease, successful=True) == 1
    assert store.finish(lease, successful=True) == 0
    assert store.status('alice') == (1, 2)
    lease = store.reserve('alice')
    assert store.finish(lease, successful=True) == 1
    assert store.reserve('alice') is None
    assert store.reserve('bob') is not None


def test_atomic_parallel_reservations_never_exceed_daily_maximum(tmp_path):
    path = str(tmp_path / 'concurrent.sqlite3')
    store = TrialStore(path, 10)
    with ThreadPoolExecutor(max_workers=16) as pool:
        leases = list(pool.map(lambda _: store.reserve('same-customer'), range(30)))
    accepted = [r for r in leases if r]
    assert len(accepted) == 10
    assert store.reserve('same-customer') is None
    for lease in accepted:
        assert store.finish(lease, successful=True) == 1
    assert store.status('same-customer') == (10, 10)


def _configure(monkeypatch, tmp_path, max_questions=10):
    monkeypatch.setattr(config, 'TRIAL_DAILY_QUESTIONS', max_questions)
    monkeypatch.setattr(config, 'TRIAL_DAY_TIMEZONE', 'Africa/Cairo')
    monkeypatch.setattr(config, 'TRIAL_DB_PATH', str(tmp_path / 'quota.sqlite3'))
    monkeypatch.setattr(config, 'SESSION_DAILY_TOKEN_BUDGET', 0)


def test_agent_tenth_message_gets_notice_and_11th_skips_pipeline(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)

    class Tools:
        class catalog:
            version = 1

    agent = SalesAgent(tools=Tools(), llm=object())
    calls = []

    def fake_pipeline(message, session):
        calls.append(message)
        session.search_reason = ''
        session.degraded = False
        session.messages += [{'role': 'user', 'content': message},
                             {'role': 'assistant', 'content': 'لقيتلك منتجات.'}]
        return 'لقيتلك منتجات.'

    monkeypatch.setattr(agent, '_run', fake_pipeline)
    sess = Session(trial_subject='api:user:alice')
    for i in range(10):
        result = agent.run(f'question-{i}', sess)
        assert result == ('لقيتلك منتجات.' if i < 9 else 'لقيتلك منتجات.\n\n' + FREE_TRIAL_ENDED_AR)
    assert len(calls) == 10
    sess.reset()
    assert sess.trial_subject == 'api:user:alice'
    assert agent.run('question-11', sess) == FREE_TRIAL_ENDED_AR
    assert sess.search_reason == 'daily_questions_exhausted'
    assert len(calls) == 10
    assert agent.run('new', Session(trial_subject='api:user:alice')) == FREE_TRIAL_ENDED_AR
    assert agent.run('other', Session(trial_subject='api:user:bob')) == 'لقيتلك منتجات.'


def test_fast_greeting_consumes_one_question_without_groq(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)

    class Tools:
        class catalog:
            version = 0

    agent = SalesAgent(tools=Tools(), llm=object())
    session = Session(trial_subject='api:user:greeting')
    answer = agent.run('إزيك يا معلم', session)
    assert 'إنت أخبارك إيه' in answer
    store = TrialStore(config.TRIAL_DB_PATH, 10)
    assert store.status(session.trial_subject) == (1, 10)


def test_api_quota_sticks_to_verified_user_id_not_session_id(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)

    class Tools:
        class catalog:
            version = 0

    agent = SalesAgent(tools=Tools(), llm=object())
    calls = []

    def respond(message, session):
        calls.append(message)
        session.search_reason = ''
        session.degraded = False
        session.messages.extend([{'role': 'user', 'content': message},
                                 {'role': 'assistant', 'content': 'عندنا اختيارات'}])
        return 'عندنا اختيارات'

    monkeypatch.setattr(agent, '_run', respond)
    monkeypatch.setattr(agent, 'warmup', lambda block=True: True)
    monkeypatch.setattr(SalesAgent, 'ready', property(lambda self: True))
    app = create_app(agent_factory=lambda: agent, api_key='test-api-key')
    with TestClient(app) as client:
        for i in range(10):
            r = client.post('/chat', headers={'X-API-Key': 'test-api-key'}, json={
                'session_id': f'chat-{i}', 'user_id': 'alice', 'message': f'message-{i}', 'request_id': str(i)})
            assert r.status_code == 200
            assert r.json()['reply'] == ('عندنا اختيارات' if i < 9 else
                                         'عندنا اختيارات\n\n' + FREE_TRIAL_ENDED_AR)
        duplicate = client.post('/chat', headers={'X-API-Key': 'test-api-key'}, json={
            'session_id': 'retry-chat', 'user_id': 'alice', 'message': 'message-9', 'request_id': '9'})
        assert duplicate.status_code == 409
        blocked = client.post('/chat', headers={'X-API-Key': 'test-api-key'}, json={
            'session_id': 'different-chat', 'user_id': 'alice', 'message': 'hello'})
        assert blocked.json() == {'reply': FREE_TRIAL_ENDED_AR, 'cards': [], 'absent': False}
        assert len(calls) == 10
        other = client.post('/chat', headers={'X-API-Key': 'test-api-key'}, json={
            'session_id': 'different-chat', 'user_id': 'bob', 'message': 'hello'})
        assert other.json()['reply'] == 'عندنا اختيارات'


def test_user_sessions_do_not_share_chat_even_with_same_session_name():
    from api import SessionStore
    sessions = SessionStore()
    a = sessions.get('default', 'alice')
    b = sessions.get('default', 'bob')
    a.session.messages.append({'role': 'user', 'content': 'private'})
    assert a is sessions.get('default', 'alice')
    assert b.session.messages == []

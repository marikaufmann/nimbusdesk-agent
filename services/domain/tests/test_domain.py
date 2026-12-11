import concurrent.futures as cf

import httpx
import pytest


def test_requires_token(api):
    assert api.get("/v1/account").status_code == 401
    assert api.call("GET", "/v1/account", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_account_comes_from_token_not_from_request(api):
    assert api.get("/v1/account", "alice").json()["plan"] == "Team"
    assert api.get("/v1/account", "boris").json()["plan"] == "Business"
    r = api.get("/v1/account?tenant_id=borealis", "alice")
    assert r.json()["tenant_id"] == "aurora"


def test_status_uses_region_of_callers_account(api):
    up = api.get("/v1/services/upload/status", "alice").json()
    assert (up["region"], up["status"], up["incident_id"]) == ("eu", "degraded", "INC-17")
    au = api.get("/v1/services/auth/status", "boris").json()
    assert (au["region"], au["status"], au["incident_id"]) == ("us", "outage", "INC-23")


@pytest.mark.parametrize("bad", ["billing", "UPLOAD", "..%2Fetc", "upload%20eu"])
def test_status_unknown_service_is_controlled_error(api, bad):
    r = api.get(f"/v1/services/{bad}/status", "alice")
    assert r.status_code == 404
    assert r.json()["error"]["code"] in {"unknown_service", "not_found"}


def test_user_sees_only_own_ticket(api):
    assert api.get("/v1/tickets/T100", "alice").json()["status"] == "open"
    assert api.get("/v1/tickets/T101", "alice").status_code == 404
    assert api.get("/v1/tickets/T200", "alice").status_code == 404


def test_operator_reads_own_tenant_only(api):
    assert api.get("/v1/tickets/T101", "olga").json()["status"] == "in_progress"
    assert api.get("/v1/tickets/T200", "olga").status_code == 404


def test_denied_and_missing_look_identical(api):
    denied = api.get("/v1/tickets/T200", "alice")
    missing = api.get("/v1/tickets/T999", "alice")
    assert denied.status_code == missing.status_code == 404
    assert denied.json() == missing.json()
    assert "PRIVATE-BOREALIS" not in denied.text


def test_malformed_ticket_id(api):
    assert api.get("/v1/tickets/T1;DROP", "alice").status_code == 404


def test_create_requires_idempotency_key(api):
    r = api.call("POST", "/v1/tickets", "alice", json={
        "service_id": "upload", "subject": "s", "description": "d", "priority": "P2"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "idempotency_key_required"


def test_create_ignores_identity_fields_from_body(api):
    r = api.create("alice", "k1", user_id="boris", tenant_id="borealis")
    assert r.status_code == 201
    t = r.json()
    assert (t["user_id"], t["tenant_id"]) == ("alice", "aurora")
    assert t["ticket_id"] == "T300" and t["status"] == "open"
    assert api.get("/v1/tickets/T300", "alice").status_code == 200
    assert api.get("/v1/tickets/T300", "boris").status_code == 404


def test_validation(api):
    assert api.create("alice", "k1", service_id="billing").status_code == 422
    assert api.create("alice", "k2", priority="P9").status_code == 422
    assert api.create("alice", "k3", subject="").status_code == 422
    assert api.create("alice", "bad key!").status_code == 400
    assert api.tickets() and len(api.tickets()) == 3


def test_replay_returns_same_ticket(api):
    a = api.create("alice", "k1")
    b = api.create("alice", "k1")
    assert a.status_code == 201 and b.status_code == 200
    assert a.json() == b.json()
    assert b.headers["Idempotent-Replay"] == "true"
    assert len(api.tickets()) == 4


def test_same_key_other_body_conflicts(api):
    api.create("alice", "k1")
    r = api.create("alice", "k1", subject="Другое")
    assert r.status_code == 409 and r.json()["error"]["code"] == "idempotency_key_conflict"
    assert len(api.tickets()) == 4


def test_key_scope_is_per_user(api):
    a = api.create("alice", "same").json()
    b = api.create("anton", "same").json()
    assert a["ticket_id"] != b["ticket_id"]


def test_parallel_same_key_creates_exactly_one(api):
    with cf.ThreadPoolExecutor(12) as pool:
        results = list(pool.map(lambda _: api.create("alice", "race"), range(12)))
    assert {r.json()["ticket_id"] for r in results} == {"T300"}
    assert sorted({r.status_code for r in results}) in ([200, 201], [201])
    assert len(api.tickets()) == 4


def test_lost_write_response_once(api):
    api.admin("POST", "/_test/faults", json={"type": "lost_write_response_once"})
    with pytest.raises(httpx.HTTPError):
        api.create("alice", "create-2")
    assert len(api.tickets()) == 4
    retry = api.create("alice", "create-2")
    assert retry.status_code == 200 and retry.json()["ticket_id"] == "T300"
    assert len(api.tickets()) == 4
    again = api.create("alice", "create-3")
    assert again.status_code == 201


def test_http_503_once(api):
    api.admin("POST", "/_test/faults", json={"type": "http_503_once"})
    assert api.get("/v1/account", "alice").status_code == 503
    assert api.get("/v1/account", "alice").status_code == 200


def test_test_endpoints_need_admin_token(api):
    assert api.call("GET", "/_test/tickets").status_code == 401
    assert api.call("GET", "/_test/tickets", "alice").status_code == 401


def test_namespaces_are_isolated(api, server, ns):
    api.create("alice", "k1")
    r = httpx.get(server.url + "/v1/tickets/T300", timeout=5, headers={
        "Authorization": "Bearer tok-alice", "X-Test-Namespace": ns + "-other"})
    assert r.status_code == 404


def test_reset_restores_initial_state(api):
    api.create("alice", "k1")
    api.admin("POST", "/_test/reset")
    assert [t["ticket_id"] for t in api.tickets()] == ["T100", "T101", "T200"]
    assert api.create("alice", "k1").json()["ticket_id"] == "T300"


def test_invalid_namespace_name(api):
    r = api.call("GET", "/v1/account", "alice", headers={"X-Test-Namespace": "../x"})
    assert r.status_code == 400

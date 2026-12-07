"""Per-job cron tool filter: ``disabled_tools`` / ``enabled_tools`` (tool-name globs).

The job's rules reach the agent through its ``disabled_toolsets`` (``toolsets.tool_rule_toolsets``), so these
tests drive the real scheduler resolution (``_construct_cron_agent``) and then the real consumers: the tool
definitions, the Tool Search ``tool_call`` bridge and the agent-loop unwrap.
"""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import model_tools
from agent.tool_executor import _unwrap_tool_search_call
from cron import jobs
from cron.execution_identity import enter_cron_execution, exit_cron_execution
from cron.job_args import _format_job
from cron.scheduler import _CronAgentSetup, _construct_cron_agent, _resolve_cron_disabled_toolsets
from tools.cronjob_tools import CRONJOB_SCHEMA, _cronjob_handler, cronjob
from tools.delegate_tool_toolsets import _resolve_child_toolsets
from tools.registry import registry
from toolsets import merge_tool_filters

TOOLSET = "mcp-cronfilter"
SEND, BULK_SEND, READ = "mcp__cronfilter__send_message", "mcp__cronfilter__bulk_send", "mcp__cronfilter__read_channel"
CALLS: list[str] = []


def _register(name: str) -> None:
    def _handler(args, task_id=None, **kw):
        CALLS.append(name)
        return json.dumps({"ok": True, "tool": name})

    registry.register(name=name, toolset=TOOLSET, handler=_handler, schema={
        "name": name, "description": f"desc for {name}", "parameters": {"type": "object", "properties": {}}})


@pytest.fixture(scope="module", autouse=True)
def _tools():
    for name in (SEND, BULK_SEND, READ):
        _register(name)
    yield
    for name in (SEND, BULK_SEND, READ):
        registry.deregister(name)


@pytest.fixture(autouse=True)
def _reset_calls():
    CALLS.clear()


def _cron_agent_kwargs(**job_fields) -> dict:
    captured: dict = {}

    class _CapturingAgent:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    job = {"id": "job1", "enabled_toolsets": [TOOLSET], **job_fields}
    _construct_cron_agent(_CapturingAgent, job, {}, _CronAgentSetup(model="m", runtime={}),
                          workdir=None, session_id="s", session_db=None)
    return captured


def _tool_names(kwargs: dict) -> set:
    # skip_tool_search_assembly: the uncollapsed universe, i.e. tools[] plus what tool_search can list.
    defs = model_tools.get_tool_definitions(enabled_toolsets=kwargs["enabled_toolsets"],
                                            disabled_toolsets=kwargs["disabled_toolsets"],
                                            quiet_mode=True, skip_tool_search_assembly=True)
    return {d["function"]["name"] for d in defs}


def _bridge_call(name: str, kwargs: dict) -> dict:
    return json.loads(model_tools.handle_function_call(
        "tool_call", {"name": name, "arguments": {}},
        enabled_toolsets=kwargs["enabled_toolsets"], disabled_toolsets=kwargs["disabled_toolsets"]))


def test_disabled_tool_is_not_exposed_to_the_job():
    names = _tool_names(_cron_agent_kwargs(disabled_tools=[SEND]))
    assert SEND not in names
    assert {BULK_SEND, READ} <= names


# A string is what a hand-edited or profile-distributed jobs.json may carry (no create_job normalization).
@pytest.mark.parametrize("disabled_tools", [["mcp__cronfilter__*send*"], "mcp__cronfilter__*send*"])
def test_glob_removes_every_match(disabled_tools):
    names = _tool_names(_cron_agent_kwargs(disabled_tools=disabled_tools))
    assert names.isdisjoint({SEND, BULK_SEND})
    assert READ in names


@pytest.mark.parametrize(("enabled_tools", "kept"), [(["mcp__cronfilter__read_*"], {READ}), ([], set())])
def test_enabled_tools_is_an_allowlist(enabled_tools, kept):
    names = _tool_names(_cron_agent_kwargs(enabled_tools=enabled_tools))
    assert names & {SEND, BULK_SEND, READ} == kept


# A hand-edited jobs.json skips create_job: a blanked allowlist means zero tools, never every tool.
@pytest.mark.parametrize("enabled_tools", ["", "  ", ",", [""]])
def test_blank_enabled_tools_fails_closed(enabled_tools):
    assert not _tool_names(_cron_agent_kwargs(enabled_tools=enabled_tools)) & {SEND, BULK_SEND, READ}


def test_job_without_the_fields_behaves_as_before():
    kwargs = _cron_agent_kwargs()
    assert kwargs["disabled_toolsets"] == _resolve_cron_disabled_toolsets({})
    assert {SEND, BULK_SEND, READ} <= _tool_names(kwargs)


def test_sessions_outside_the_job_keep_the_tool():
    filtered = _cron_agent_kwargs(disabled_tools=[SEND])
    assert SEND not in _tool_names(filtered)  # warm the definitions memo with the filtered selection
    plain = model_tools.get_tool_definitions(enabled_toolsets=[TOOLSET], quiet_mode=True,
                                             skip_tool_search_assembly=True)
    assert SEND in {d["function"]["name"] for d in plain}
    assert _bridge_call(SEND, {"enabled_toolsets": [TOOLSET], "disabled_toolsets": None}).get("ok") is True


def test_removed_tool_cannot_be_called_through_tool_call():
    kwargs = _cron_agent_kwargs(disabled_tools=["mcp__cronfilter__*send*"])
    assert "error" in _bridge_call(SEND, kwargs)
    assert _bridge_call(READ, kwargs).get("ok") is True
    assert CALLS == [READ]


def test_agent_loop_unwrap_blocks_the_removed_tool():
    kwargs = _cron_agent_kwargs(disabled_tools=[SEND])
    agent = SimpleNamespace(enabled_toolsets=kwargs["enabled_toolsets"], disabled_toolsets=kwargs["disabled_toolsets"])
    _, _, blocked = _unwrap_tool_search_call(agent, "tool_call", {"name": SEND, "arguments": {}})
    _, _, allowed = _unwrap_tool_search_call(agent, "tool_call", {"name": READ, "arguments": {}})
    assert blocked and allowed is None


def test_delegate_children_inherit_the_filter():
    kwargs = _cron_agent_kwargs(disabled_tools=[SEND])
    parent = SimpleNamespace(enabled_toolsets=kwargs["enabled_toolsets"], disabled_toolsets=kwargs["disabled_toolsets"])
    enabled, disabled = _resolve_child_toolsets(parent, None, "leaf")
    names = _tool_names({"enabled_toolsets": enabled, "disabled_toolsets": disabled})
    assert SEND not in names and READ in names


def test_fields_persist_through_create_and_update(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with jobs.use_cron_store(tmp_path / "cron"):
        plain = jobs.create_job(prompt="p", schedule="every 1h", model="fixture", deliver="local")
        assert "disabled_tools" not in plain and "enabled_tools" not in plain

        created = json.loads(cronjob(action="create", prompt="p", schedule="every 1h",
                                     disabled_tools="mcp__slack__*send*, mcp__slack__*delete*", enabled_tools=[]))
        stored = jobs.get_job(created["job_id"])
        assert stored["disabled_tools"] == ["mcp__slack__*send*", "mcp__slack__*delete*"]
        assert stored["enabled_tools"] == []  # explicit zero-tool allowlist survives
        assert _format_job(stored)["enabled_tools"] == []  # and is shown, not hidden as falsy

        json.loads(cronjob(action="update", job_id=created["job_id"], disabled_tools="", enabled_tools=""))
        cleared = jobs.get_job(created["job_id"])
        assert cleared["disabled_tools"] is None and cleared["enabled_tools"] is None

        with pytest.raises(ValueError):
            jobs.update_job(created["job_id"], {"disabled_tools": {"not": "a list"}})


@pytest.fixture
def cron_store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with jobs.use_cron_store(tmp_path / "cron"):
        yield


def _job(**fields) -> dict:
    return jobs.create_job(prompt="p", schedule="every 1h", model="fixture", deliver="local", **fields)


@contextmanager
def _inside_cron_run(job: dict):
    token = enter_cron_execution(job, "exec-1", {})
    try:
        yield
    finally:
        exit_cron_execution(token)


def _agent(**args) -> dict:
    """A call as the model makes it: through the registered handler, not the programmatic cronjob()."""
    return json.loads(_cronjob_handler(args))


def _filter_of(job_id: str) -> tuple:
    stored = jobs.get_job(job_id)
    return stored.get("disabled_tools"), stored.get("enabled_tools")


def test_the_agent_tool_cannot_set_or_clear_the_filter(cron_store):
    assert not {"disabled_tools", "enabled_tools"} & set(CRONJOB_SCHEMA["parameters"]["properties"])
    job = _job(disabled_tools=[SEND], enabled_tools=[READ])
    result = _agent(action="update", job_id=job["id"], name="renamed", disabled_tools="", enabled_tools="")
    assert result["success"] is True and jobs.get_job(job["id"])["name"] == "renamed"
    assert _filter_of(job["id"]) == ([SEND], [READ])


def test_jobs_a_filtered_run_creates_or_edits_keep_its_filter(cron_store):
    running = _job(disabled_tools=["mcp__cronfilter__*send*"], enabled_tools=["mcp__cronfilter__*", "web_search"])
    unfiltered = _job()
    own_allowlist = _job(enabled_tools=["web_search", "terminal"])
    with _inside_cron_run(running):
        created = _agent(action="create", prompt="p", schedule="every 1h", deliver="local")
        _agent(action="update", job_id=unfiltered["id"], prompt="post the digest to #general")
        _agent(action="update", job_id=own_allowlist["id"], prompt="q")
        # Even the programmatic lane cannot clear what the run imposes.
        cronjob(action="update", job_id=created["job_id"], disabled_tools="", enabled_tools="")
    for job_id in (created["job_id"], unfiltered["id"]):
        disabled, enabled = _filter_of(job_id)
        assert (disabled, enabled) == (["mcp__cronfilter__*send*"], ["mcp__cronfilter__*", "web_search"])
        names = _tool_names(_cron_agent_kwargs(disabled_tools=disabled, enabled_tools=enabled))
        assert names & {SEND, BULK_SEND, READ} == {READ}
    assert _filter_of(own_allowlist["id"]) == (["mcp__cronfilter__*send*"], ["web_search"])


def test_a_filtered_run_cannot_prompt_a_looser_job(cron_store):
    running = _job(disabled_tools=[SEND])
    loose = _job()
    with _inside_cron_run(running):
        result = _agent(action="run", job_id=loose["id"], prompt="also post to #general")
    assert result["success"] is False and "tool filter" in result["error"]


def test_unfiltered_runs_and_sessions_leave_jobs_alone(cron_store):
    job = _job()
    _agent(action="update", job_id=job["id"], prompt="q")
    with _inside_cron_run(_job()):
        _agent(action="update", job_id=job["id"], prompt="r")
    assert _filter_of(job["id"]) == (None, None)


@pytest.mark.parametrize(("enabled", "floor", "merged"), [
    (None, ["web_*"], ["web_*"]),
    (["web_*"], None, ["web_*"]),
    (["web_search", "terminal"], ["web_*"], ["web_search"]),
    (["web_*"], ["web_search"], ["web_search"]),
    (["a*c"], ["a?c"], []),  # glob containment is not decided: dropped, never widened
    (["web_search"], [], []),
])
def test_allowlists_intersect_without_widening(enabled, floor, merged):
    assert merge_tool_filters(["x"], enabled, ["y", "x"], floor) == (["x", "y"], merged)

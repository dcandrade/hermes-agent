"""Per-job cron tool filter: ``disabled_tools`` / ``enabled_tools`` (tool-name globs).

The job's rules reach the agent through its ``disabled_toolsets`` (``toolsets.tool_rule_toolsets``), so these
tests drive the real scheduler resolution (``_construct_cron_agent``) and then the real consumers: the tool
definitions, the Tool Search ``tool_call`` bridge and the agent-loop unwrap.
"""

import json
from types import SimpleNamespace

import pytest

import model_tools
from agent.tool_executor import _unwrap_tool_search_call
from cron import jobs
from cron.scheduler import _CronAgentSetup, _construct_cron_agent, _resolve_cron_disabled_toolsets
from tools.cronjob_tools import cronjob
from tools.delegate_tool_toolsets import _resolve_child_toolsets
from tools.registry import registry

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

        json.loads(cronjob(action="update", job_id=created["job_id"], disabled_tools="", enabled_tools=""))
        cleared = jobs.get_job(created["job_id"])
        assert cleared["disabled_tools"] is None and cleared["enabled_tools"] is None

        with pytest.raises(ValueError):
            jobs.update_job(created["job_id"], {"disabled_tools": {"not": "a list"}})

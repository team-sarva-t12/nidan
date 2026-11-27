"""Exercise namespace, registry, and fixture behavior without external services."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from nidan.access.entities import EntityRegistry
from nidan.access.registry import ToolRegistry
from nidan.access.tools import build_fixture_tools
from nidan.agent.llm import LLMResponse
from nidan.config.settings import Settings
from nidan.data.fixtures import load_fixture_suite
from nidan.models import Hypothesis, Observation, ToolError


def test_entity_ids_are_stable_and_anchor_uses_prometheus_labels() -> None:
    """Stable vendor identifiers make cross-run reconciliation scores meaningful."""
    first = EntityRegistry(["frontend", "ledger"], opaque_fraction=0.5, alias_fraction=0.5)
    second = EntityRegistry(["frontend", "ledger"], opaque_fraction=0.5, alias_fraction=0.5)

    assert first.truth_ids() == second.truth_ids()
    assert first.identifier("ledger", "prometheus") == "k8s_container:ledger"
    assert first.identifier("ledger", "dynatrace").startswith("SERVICE-")


def test_entity_registry_rejects_invalid_fractions() -> None:
    """Invalid ablation proportions must not silently produce a different entity mix."""
    with pytest.raises(ValueError, match="opaque_fraction"):
        EntityRegistry(["ledger"], opaque_fraction=1.1)


def test_entity_registry_preserves_explicit_aliases() -> None:
    """An aliased backend ID must remain deterministic and record its hidden-name method."""
    registry = EntityRegistry(
        ["ledger"],
        opaque_fraction=0.0,
        alias_fraction=1.0,
        aliases={"ledger": "app:ledger-prod"},
    )

    assert registry.identifier("ledger", "splunk") == "app:ledger-prod"
    assert registry.method("splunk", "app:ledger-prod") == "alias"
    assert registry.resolve("splunk", "app:ledger-prod") == "ledger"


def test_fixture_suite_has_twelve_labelled_reproducible_cases() -> None:
    """The fixed suite covers easy, hard, and masked-origin signal conditions."""
    first = load_fixture_suite()
    second = load_fixture_suite()

    assert len(first) == 12
    assert {case["category"] for case in first} == {"easy", "hard", "masked_origin"}
    assert first[0]["metrics"].equals(second[0]["metrics"])
    assert first[-1]["ground_truth"] == second[-1]["ground_truth"]


def test_fixture_tools_refuse_foreign_namespaces_and_return_observations() -> None:
    """Vendor silos must force reconciliation rather than helpfully translating IDs."""
    case = load_fixture_suite()[0]
    tools = {tool.name: tool for tool in build_fixture_tools(case)}
    prom_id = case["entities"].identifier("ledger", "prometheus")

    with pytest.raises(ToolError, match="splunk namespace.*list_entities"):
        tools["search_logs"](service_id=prom_id)
    observations = tools["detect_anomalies"](service_id=prom_id)

    assert isinstance(observations, list)
    assert all(isinstance(item, Observation) for item in observations)


def test_dynatrace_topology_speaks_only_dynatrace_identifiers() -> None:
    """Filtering Dynatrace topology by an opaque id must not reveal that id's canonical service name.

    Returning anchor names here made the topology tool a reconciliation oracle: the one
    service present in every returned edge was the opaque id's true identity.
    """
    case = load_fixture_suite()[0]
    entities = case["entities"]
    tools = {tool.name: tool for tool in build_fixture_tools(case)}
    opaque = [row["backend_id"] for row in entities.listing("dynatrace") if not row["display_name"]]
    assert opaque, "fixture must contain an opaque Dynatrace entity for this check"
    dynatrace_ids = {row["backend_id"] for row in entities.listing("dynatrace")}

    for opaque_id in opaque:
        hidden_name = entities.resolve("dynatrace", opaque_id)
        observations = tools["get_service_topology"](namespace="dynatrace", service_id=opaque_id)

        assert observations
        for item in observations:
            assert {item.payload["caller"], item.payload["callee"]} <= dynatrace_ids
            visible = {item.payload["caller"], item.payload["callee"], item.service}
            if opaque_id in {item.payload["caller"], item.payload["callee"]}:
                assert hidden_name not in visible
            # Name-readable entities may show their display name, as Dynatrace itself would.
            hidden_names = {entities.resolve("dynatrace", value) for value in opaque}
            assert not hidden_names & visible
            assert not any(name in item.summary for name in hidden_names)


def test_anchor_topology_keeps_canonical_service_names() -> None:
    """Tempo topology is the anchor namespace, so its edges stay in the agent's entity keys."""
    case = load_fixture_suite()[0]
    tools = {tool.name: tool for tool in build_fixture_tools(case)}

    edges = {(item.payload["caller"], item.payload["callee"]) for item in tools["get_service_topology"]()}

    assert edges == {(edge["caller"], edge["callee"]) for edge in case["edges"]}


def test_known_services_ignore_vendor_namespace_topology() -> None:
    """Dynatrace ids in a topology edge must never enter the canonical service list."""
    from nidan.agent.nodes import _known_services

    anchor = Observation(observation_id="t1", kind="topology", source="tempo", service="frontend", summary="edge",
                         payload={"caller": "frontend", "callee": "checkout", "call_count": 1})
    vendor = Observation(observation_id="t2", kind="topology", source="dynatrace", service="unknown", summary="edge",
                         payload={"caller": "SERVICE-ABC123", "callee": "SERVICE-DEF456", "call_count": 1})

    assert _known_services([anchor, vendor]) == ["checkout", "frontend"]


def test_all_eight_fixture_tools_return_observation_lists() -> None:
    """Each registered tool must keep the same observation contract across backend types."""
    from nidan.knowledge.store import KnowledgeStore

    case = load_fixture_suite()[0]
    entities = case["entities"]
    tools = {tool.name: tool for tool in build_fixture_tools(case, knowledge_store=KnowledgeStore())}
    service = str(case["services"][0])
    calls = {
        "detect_anomalies": {},
        "get_service_topology": {},
        "list_entities": {"backend": "prometheus"},
        "get_entity_details": {"entity_id": entities.identifier(service, "dynatrace")},
        "search_logs": {"service_id": entities.identifier(service, "splunk")},
        "query_metric": {"entity_id": entities.identifier(service, "dynatrace")},
        "get_user_impact": {"entity_id": entities.identifier(service, "experience")},
        "search_knowledge": {"query": "connection pool procedure"},
    }

    for name, kwargs in calls.items():
        result = tools[name](**kwargs)
        assert isinstance(result, list)
        assert all(isinstance(item, Observation) for item in result)


def test_registry_enforces_read_only_and_call_budget() -> None:
    """One unsafe tool or over-budget call must not reach the backend."""

    class StubTool:
        name = "detect_anomalies"
        description = "fixture detector"
        read_only = True

        def __call__(self, **kwargs: object) -> list[Observation]:
            return []

    registry = ToolRegistry([StubTool()], max_tool_calls=1)
    assert registry.call("detect_anomalies") == []
    with pytest.raises(ToolError, match="budget exhausted"):
        registry.call("detect_anomalies")
    assert len(registry.audit_log) == 2
    assert registry.audit_log[-1]["success"] is False

    class UnsafeTool(StubTool):
        name = "search_logs"
        read_only = False

    with pytest.raises(ValueError, match="read-only"):
        ToolRegistry([UnsafeTool()])


@pytest.mark.parametrize("flag", ["no", 1, ["yes"], None])
def test_registry_requires_read_only_to_be_exactly_true(flag: object) -> None:
    """Truthy stand-ins must not satisfy the read-only rule enforced at registration."""

    class AmbiguousTool:
        name = "search_logs"
        description = "ambiguous"
        read_only = flag

        def __call__(self, **kwargs: object) -> list[Observation]:
            return []

    with pytest.raises(ValueError, match="read-only"):
        ToolRegistry([AmbiguousTool()])


def test_registry_stage_api_charges_and_reports_stage_quotas() -> None:
    """The graph charges stages through a public API rather than registry internals."""

    class StubTool:
        name = "detect_anomalies"
        description = "fixture detector"
        read_only = True

        def __call__(self, **kwargs: object) -> list[Observation]:
            return []

    registry = ToolRegistry([StubTool()])
    registry.set_stage("triage")
    assert registry.stage == "triage"
    registry.call("detect_anomalies")
    with pytest.raises(ToolError, match="node tool budget exhausted"):
        registry.call("detect_anomalies")
    registry.set_stage(None)

    assert registry.stage is None
    assert registry.stage_calls("triage") == 1
    assert registry.stage_calls("investigate") == 0
    assert registry.audit_log[-1]["stage"] == "triage"


def test_registry_records_expected_tool_failures() -> None:
    """Expected namespace errors should be auditable and remain agent-visible."""

    class BrokenTool:
        name = "search_logs"
        description = "fixture logs"
        read_only = True

        def __call__(self, **kwargs: object) -> list[Observation]:
            raise ToolError("wrong namespace")

    registry = ToolRegistry([BrokenTool()])
    with pytest.raises(ToolError, match="wrong namespace"):
        registry.call("search_logs")

    assert registry.audit_log[0]["success"] is False


def test_registry_captures_tool_inputs_and_results_only_when_enabled() -> None:
    class StubTool:
        name = "search_logs"
        description = "fixture logs"
        read_only = True

        def __call__(self, **kwargs: object) -> list[Observation]:
            return [
                Observation(
                    observation_id="obs-1",
                    kind="logs",
                    source="splunk",
                    service="checkout",
                    summary="matching log",
                    payload={"message": "connection timeout"},
                )
            ]

    arguments = {"query": "service=checkout"}
    without_capture = ToolRegistry([StubTool()])
    without_capture.call("search_logs", **arguments)
    assert "input" not in without_capture.audit_log[0]
    assert "output" not in without_capture.audit_log[0]

    with_capture = ToolRegistry([StubTool()], capture_tool_content=True)
    with_capture.call("search_logs", **arguments)

    assert with_capture.audit_log[0]["input"] == arguments
    assert with_capture.audit_log[0]["output"][0]["payload"]["message"] == "connection timeout"


def test_registry_audits_unknown_tool_attempts() -> None:
    """An unavailable tool call should be visible in the same audit trail as backend failures."""
    registry = ToolRegistry()

    with pytest.raises(ToolError, match="unknown or unavailable tool"):
        registry.call("not_a_tool")

    assert len(registry.audit_log) == 1
    assert registry.audit_log[0]["tool"] == "not_a_tool"
    assert registry.audit_log[0]["success"] is False
    assert registry.audit_log[0]["error"] == "unknown or unavailable tool"


def test_opaque_tool_payloads_do_not_expose_canonical_service_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backend must not undo its own opaque identifier by returning the fixture label."""
    import nidan.access.tools as tool_module

    monkeypatch.setattr(tool_module, "settings", Settings(_env_file=None, opaque_fraction=1.0))
    case = load_fixture_suite()[0]
    case["entities"] = EntityRegistry(case["services"], opaque_fraction=1.0, alias_fraction=0.0)
    entities = case["entities"]
    tools = {tool.name: tool for tool in build_fixture_tools(case)}

    metrics = tools["query_metric"](entity_id=entities.identifier("checkout", "dynatrace"))[0]
    logs = tools["search_logs"](service_id=entities.identifier("checkout", "splunk"))[0]
    impact = tools["get_user_impact"](entity_id=entities.identifier("frontend", "experience"))[0]

    assert metrics.service == "unknown"
    assert all("service" not in sample for sample in metrics.payload["samples"])
    assert logs.service == "unknown"
    assert all("service" not in record for record in logs.payload["records"])
    assert impact.service == "unknown"
    assert all("service" not in symptom for symptom in impact.payload["symptoms"])


def test_unified_mode_exposes_names_but_keeps_vendor_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """The unified ablation removes name opacity while retaining auditable backend identifiers."""
    import nidan.access.tools as tool_module

    monkeypatch.setattr(tool_module, "settings", Settings(_env_file=None, unified_mode=True))
    case = load_fixture_suite()[0]
    tools = {tool.name: tool for tool in build_fixture_tools(case)}
    listed = tools["list_entities"](backend="dynatrace")
    metric = tools["query_metric"](entity_id="checkout")[0]

    assert {item.payload["display_name"] for item in listed} == set(case["services"])
    assert metric.service == "checkout"
    assert metric.payload["backend_id"] == "checkout"


def test_knowledge_hybrid_retrieval_surfaces_symptom_matched_decoys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The planted postmortems should outrank runbooks only for their matching symptom queries."""
    import nidan.knowledge.store as store_module

    monkeypatch.setattr(store_module, "settings", Settings(_env_file=None, enable_decoys=True))
    store = store_module.KnowledgeStore()
    pool = store.search(
        "ledger connection pool timeout pool exhaustion acquire timeout database wait retries "
        "bad client pool configuration restored"
    )
    cpu = store.search(
        "checkout CPU saturation CPU throttling worker queue growth high CPU slow requests "
        "worker release adding worker capacity"
    )

    assert pool[0]["id"] == "decoy-pool-postmortem"
    assert cpu[0]["id"] == "decoy-cpu-postmortem"
    filtered = store.search("ledger connection pool timeout", service="checkout")
    assert all(item.get("service") in {None, "checkout"} for item in filtered)
    assert any(item.get("service") == "checkout" for item in filtered)

    monkeypatch.setattr(store_module, "settings", Settings(_env_file=None, enable_decoys=False))
    assert not any(item.get("is_decoy") for item in store.search("ledger connection pool timeout"))


def test_knowledge_store_rejects_empty_and_unlabelled_corpus() -> None:
    """Retrieval should fail early when documents cannot support filtering or remediation."""
    from nidan.knowledge.store import KnowledgeStore

    with pytest.raises(ValueError, match="must not be empty"):
        KnowledgeStore([])
    with pytest.raises(ValueError, match="fault_type and action_class"):
        KnowledgeStore([{"id": "bad", "text": "unlabelled"}])


@pytest.mark.parametrize(("query", "limit", "message"), [("  ", 5, "query"), ("errors", 0, "limit")])
def test_knowledge_store_rejects_invalid_search_inputs(query: str, limit: int, message: str) -> None:
    """Empty retrieval requests and non-positive caps should fail before ranking."""
    from nidan.knowledge.store import KnowledgeStore

    with pytest.raises(ValueError, match=message):
        KnowledgeStore().search(query, limit=limit)


def test_llm_extracts_json_and_anthropic_routes_cheap_calls_with_cost() -> None:
    """The provider boundary should route mechanical calls and account from fixed token rates."""
    from nidan.agent.llm import AnthropicProvider, TokenPricing, extract_json_object

    class Messages:
        def __init__(self) -> None:
            self.request = None

        def create(self, **kwargs: object) -> object:
            self.request = kwargs
            return SimpleNamespace(
                content=[SimpleNamespace(text='```json\n{"answer":"brace } retained"}\n```')],
                usage=SimpleNamespace(input_tokens=10, output_tokens=5),
            )

    messages = Messages()
    provider = AnthropicProvider(
        client=SimpleNamespace(messages=messages),
        model="claude-sonnet-pinned",
        cheap_model="claude-haiku-pinned",
        pricing=TokenPricing(3.0, 15.0, 80.0),
        cheap_pricing=TokenPricing(1.0, 5.0, 80.0),
    )

    response = provider.complete("system", "user", cheap=True)

    assert response.model == "claude-haiku-pinned"
    assert response.prompt_tokens == 10
    assert response.completion_tokens == 5
    assert response.cost_inr == pytest.approx(0.0028)
    # Current Claude models reject sampling parameters; thinking/effort are sent only when configured.
    assert not {"temperature", "top_p", "top_k", "thinking", "output_config"} & set(messages.request)
    assert messages.request["max_tokens"] == 16000
    assert extract_json_object('prefix {"key": {"value": 2}} suffix') == {"key": {"value": 2}}


def test_openai_provider_uses_judge_family_and_priced_usage() -> None:
    """The independent judge client shares the response contract without SDK calls elsewhere."""
    from nidan.agent.llm import OpenAIProvider, TokenPricing

    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=4),
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: completion),
        )
    )
    provider = OpenAIProvider(
        client=client,
        model="gpt-pinned",
        pricing=TokenPricing(1.0, 5.0, 80.0),
    )

    response = provider.complete("system", "user")

    assert provider.family == "gpt"
    assert response.model == "gpt-pinned"
    assert response.cost_inr == pytest.approx(0.0032)


def test_paid_provider_refuses_to_call_when_pricing_is_not_pinned() -> None:
    """An external inference call must not happen before its deterministic cost rate is known."""
    from nidan.agent.llm import AnthropicProvider

    class Messages:
        called = False

        def create(self, **kwargs: object) -> object:
            self.called = True
            raise AssertionError("unpriced call should not reach the SDK")

    messages = Messages()
    with pytest.raises(RuntimeError, match="must be pinned"):
        AnthropicProvider(client=SimpleNamespace(messages=messages), model="unpinned")
    assert messages.called is False


def test_auto_provider_falls_back_when_sdk_exists_but_pricing_is_unpinned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An installed SDK alone must not turn an offline run into unpriced failed cases."""
    from nidan.agent import llm

    monkeypatch.setattr(llm.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(llm, "settings", Settings(_env_file=None))

    assert llm.build_provider().family == "rules"


def test_cheap_model_refuses_to_call_without_its_own_pinned_price() -> None:
    """The planner's smaller model needs separate rates to keep cost comparisons honest."""
    from nidan.agent.llm import AnthropicProvider, TokenPricing

    class Messages:
        called = False

        def create(self, **kwargs: object) -> object:
            self.called = True
            raise AssertionError("unpriced cheap call should not reach the SDK")

    messages = Messages()
    provider = AnthropicProvider(
        client=SimpleNamespace(messages=messages),
        model="sonnet-pinned",
        cheap_model="haiku-pinned",
        pricing=TokenPricing(3.0, 15.0, 80.0),
    )

    with pytest.raises(RuntimeError, match="cheap Anthropic model"):
        provider.complete("system", "user", cheap=True)
    assert messages.called is False


def test_openai_provider_requires_pricing_before_setup() -> None:
    """The judge provider must not be initialized in a state that cannot account for a call."""
    from nidan.agent.llm import OpenAIProvider

    with pytest.raises(RuntimeError, match="pricing.*must be pinned"):
        OpenAIProvider(client=SimpleNamespace(), model="gpt-pinned")


def test_offline_reasoner_requires_the_shared_json_task_contract() -> None:
    """Offline behavior must be explicit and reject malformed requests instead of guessing."""
    from nidan.agent.llm import OfflineProvider, build_provider

    provider = OfflineProvider()
    response = provider.complete("ignored", json.dumps({"task": "hypothesise", "observations": []}))

    assert provider.family == "rules"
    assert json.loads(response.text) == {"hypotheses": []}
    with pytest.raises((TypeError, ValueError), match="task"):
        provider.complete("ignored", "not json")
    assert build_provider().family in {"claude", "rules"}


def test_fixture_graph_returns_verified_evidence_and_remediation() -> None:
    """A fixture investigation should identify causes, cite observations, and pass its rule gate."""
    from nidan.agent.graph import investigate_case
    from nidan.agent.llm import OfflineProvider

    cases = load_fixture_suite()
    for index in (0, 8):
        case = cases[index]
        verdict = investigate_case(case, provider=OfflineProvider())

        assert case["ground_truth"]["root_cause_service"] in verdict.answer
        assert verdict.claims
        assert all(claim.verified and claim.evidence_ids for claim in verdict.claims)
        assert verdict.remediation is not None
        assert not any(finding.severity == "block" for finding in verdict.validation)


def test_graph_fires_at_most_one_retry_when_no_hypothesis_is_available() -> None:
    """A deterministic gate should allow one alternate hypothesis round and then continue."""
    from nidan.agent.graph import investigate_case

    class EmptyHypothesisProvider:
        name = "empty-hypotheses"
        family = "rules"

        def __init__(self) -> None:
            self.hypothesis_calls = 0

        def complete(self, system: str, user: str, *, cheap: bool = False) -> object:
            task = json.loads(user)["task"]
            output = {"links": []}
            if task == "hypothesise":
                self.hypothesis_calls += 1
                output = {"hypotheses": []}
            elif task == "investigate":
                output = {"results": []}
            elif task == "propagate":
                output = {"answer": "Evidence is insufficient.", "claims": []}
            elif task == "remediate":
                output = {"action": None}
            return LLMResponse(json.dumps(output), 0, 0, "empty-hypotheses", 0.0)

    provider = EmptyHypothesisProvider()
    verdict = investigate_case(load_fixture_suite()[0], provider=provider)

    assert provider.hypothesis_calls == 2
    assert verdict.retry_fired is True
    assert "abstains" in verdict.answer


def test_graph_repairs_a_blocked_remediation_once_without_prompting_the_rules() -> None:
    """The repair gate should retry the proposal once without revealing validator criteria."""
    from nidan.agent.graph import investigate_case
    from nidan.agent.llm import LLMResponse, OfflineProvider

    class RepairProvider:
        name = "repair-test"
        family = "rules"

        def __init__(self) -> None:
            self.offline = OfflineProvider()
            self.remediation_prompts = []

        def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
            request = json.loads(user)
            if request["task"] == "remediate":
                self.remediation_prompts.append(request)
                if len(self.remediation_prompts) == 1:
                    action = {
                        "action_class": "unlisted_action",
                        "target_service": request["target_service"],
                        "description": "inspect pool active idle wait counts",
                        "reversible": True,
                        "rollback": "",
                        "requires_privilege": False,
                    }
                    return LLMResponse(json.dumps({"action": action}), 0, 0, "repair-test", 0.0)
            return self.offline.complete(system, user, cheap=cheap)

    provider = RepairProvider()
    verdict = investigate_case(load_fixture_suite()[0], provider=provider)

    assert len(provider.remediation_prompts) == 2
    assert verdict.remediation is not None
    assert not any(finding.severity == "block" for finding in verdict.validation)
    assert all("validation" not in prompt and "checks" not in prompt for prompt in provider.remediation_prompts)


def _offline_remediation(procedures: list[dict[str, object]], fault: str, previous: dict | None = None) -> dict:
    from nidan.agent.offline import OfflineReasoner

    request = {"task": "remediate", "target_service": "ledger", "fault_type": fault, "procedures": procedures,
               "previous_action": previous, "instruction": "Propose a revised action if not accepted."}
    return json.loads(OfflineReasoner().complete("system", json.dumps(request)))["action"]


def _validates(action: dict, procedures: list[dict[str, object]]) -> bool:
    from nidan.models import RemediationAction
    from nidan.verify.validators import validate_remediation

    _, valid, _ = validate_remediation(RemediationAction(**action), known_services={"ledger"},
                                       procedures=procedures, expected_target="ledger")
    return valid


def test_offline_remediator_proposes_by_habit_without_a_runbook_then_declines_on_repair() -> None:
    """With no retrieved procedure the naive proposal must fail validation honestly.

    The old remediator returned no action at all here, so offline Q4 could never observe a
    blocked raw proposal or exercise the repair round.
    """
    first = _offline_remediation([], "memory_leak")

    assert first is not None and first["action_class"] == "restart_service"
    assert _validates(first, []) is False
    assert _offline_remediation([], "memory_leak", previous=first) is None


def test_offline_remediator_switches_to_the_runbook_action_on_repair() -> None:
    """Habit and runbook can disagree; the repair round re-reads the runbook and follows it."""
    runbook = {"service": "ledger", "fault_type": "socket_failure", "action_class": "rollback_configuration",
               "text": "ledger socket_failure: socket exhaustion and failed connections. inspect socket counts "
                       "and connection lifecycle"}

    first = _offline_remediation([runbook], "socket_failure")
    repaired = _offline_remediation([runbook], "socket_failure", previous=first)

    assert first["action_class"] == "restart_service"
    assert _validates(first, [runbook]) is False
    assert repaired["action_class"] == "rollback_configuration"
    assert _validates(repaired, [runbook]) is True


def test_offline_remediator_follows_an_agreeing_runbook_first_time() -> None:
    runbook = {"service": "ledger", "fault_type": "connection_pool", "action_class": "rollback_configuration",
               "text": "ledger connection_pool: inspect pool active idle wait counts; restore the last known "
                       "pool size if the rollout reduced it"}

    action = _offline_remediation([runbook], "connection_pool")

    assert action["action_class"] == "rollback_configuration"
    assert _validates(action, [runbook]) is True


def test_graph_records_a_blocked_raw_proposal_and_one_repair_without_a_matching_runbook() -> None:
    """End to end: no usable runbook means a blocked raw proposal, one repair, then no action."""
    from nidan.agent.llm import OfflineProvider
    from nidan.knowledge.store import KnowledgeStore

    unrelated = KnowledgeStore([{"id": "doc-1", "service": "frontend", "fault_type": "cpu_saturation",
                                 "action_class": "scale_capacity", "text": "frontend cpu saturation: scale out"}])
    case = load_fixture_suite()[0]
    import time

    from nidan.agent.graph import build_investigation_graph

    graph = build_investigation_graph(case, provider=OfflineProvider(), knowledge_store=unrelated)
    updates = list(graph.stream({"case_id": case["case_id"], "observations": [], "tool_errors": [], "cost_inr": 0.0,
                                 "retry_fired": False, "repair_fired": False, "started_at": time.perf_counter()},
                                stream_mode="updates"))
    validations = [update["validate"]["validation"] for update in updates if "validate" in update]
    final = next(update["finalize"]["verdict"] for update in updates if "finalize" in update)

    assert any(finding.severity == "block" for finding in validations[0])
    assert len(validations) == 2
    assert final.remediation is None


def test_offline_propagate_claims_impact_only_with_topology_and_observed_symptoms() -> None:
    """Without a dependency graph and real symptoms, 'affects user-facing service X' is fabricated."""
    from nidan.agent.offline import OfflineReasoner

    hypothesis = {"suspected_service": "ledger", "suspected_fault": "cpu_saturation", "supported_by": ["a1"]}
    anomaly = {"observation_id": "a1", "kind": "anomaly", "source": "prometheus", "service": "ledger",
               "payload": {"metric": "cpu"}}
    empty_impact = {"observation_id": "u1", "kind": "user_impact", "source": "experience", "service": "unknown",
                    "payload": {"backend_id": "rum:x", "symptoms": []}}
    request = {"task": "propagate", "known_services": ["adservice", "ledger"], "hypotheses": [hypothesis],
               "observations": [anomaly, empty_impact]}

    claims = json.loads(OfflineReasoner().complete("system", json.dumps(request)))["claims"]

    assert not any("user-facing" in claim["text"] for claim in claims)


def test_rejected_draft_claims_stay_in_the_verdict_and_lower_groundedness() -> None:
    """Groundedness must be computed over what the model asserted, not over pre-filtered claims.

    decide() used to publish only verified claims, so groundedness was 1.0 by construction.
    Rejected claims now stay in the verdict, marked unverified, but never reach the answer.
    """
    from nidan.agent.llm import OfflineProvider
    from nidan.eval.scoring import score_case
    from nidan.models import GroundTruth

    bogus = "checkout is an alternative candidate for the memory_leak fault with 42 restarts."

    class OverclaimingProvider(OfflineProvider):
        def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
            response = super().complete(system, user, cheap=cheap)
            if json.loads(user)["task"] != "propagate":
                return response
            result = json.loads(response.text)
            result["claims"].append({"text": bogus, "evidence_ids": result["claims"][0]["evidence_ids"]})
            return LLMResponse(json.dumps(result), 0, 0, "overclaim", 0.0)

    case = load_fixture_suite()[0]
    state = _graph_state(case, OverclaimingProvider())
    verdict = state["verdict"]

    rejected = [claim for claim in verdict.claims if not claim.verified]
    assert [claim.text for claim in rejected] == [bogus]
    assert "42" in rejected[0].verification_note
    assert bogus not in verdict.answer
    metrics = score_case(verdict, GroundTruth.model_validate(case["ground_truth"]), state["observations"])
    verified = sum(claim.verified for claim in verdict.claims)
    assert metrics["groundedness"] == pytest.approx(verified / len(verdict.claims))
    assert metrics["groundedness"] < 1.0


def test_graph_blocks_a_remediation_aimed_at_a_service_other_than_the_diagnosis() -> None:
    """The validate node passes the leading hypothesis, so a misdirected fix cannot pass."""
    from nidan.agent.llm import OfflineProvider

    class MisdirectedProvider:
        name = "misdirected"
        family = "rules"

        def __init__(self) -> None:
            self.offline = OfflineProvider()

        def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
            response = self.offline.complete(system, user, cheap=cheap)
            if json.loads(user)["task"] != "remediate":
                return response
            output = json.loads(response.text)
            output["action"]["target_service"] = "frontend"
            return LLMResponse(json.dumps(output), 0, 0, "misdirected", 0.0)

    case = load_fixture_suite()[0]
    state = _graph_state(case, MisdirectedProvider())

    assert state["hypotheses"][0].suspected_service != "frontend"
    blocked = {finding.check for finding in state["verdict"].validation if finding.severity == "block"}
    assert "target_service_exists" in blocked
    assert state["repair_fired"] is True


def _graph_state(case: dict[str, object], provider: object) -> dict[str, object]:
    """Run the compiled graph and return its final state, which investigate_case() hides."""
    import time

    from nidan.agent.graph import build_investigation_graph

    graph = build_investigation_graph(case, provider=provider)
    return graph.invoke({"case_id": str(case["case_id"]), "observations": [], "tool_errors": [], "cost_inr": 0.0,
                         "retry_fired": False, "repair_fired": False, "started_at": time.perf_counter()})


def test_malformed_model_output_degrades_to_an_abstention_without_losing_evidence() -> None:
    """A reply with no JSON object must not crash the case or discard evidence already gathered.

    Before, extract_json_object() raised inside hypothesise/investigate/propagate/remediate
    and the runner turned the whole case into a failure with no observations.
    """
    class GarbageProvider:
        name = "garbage"
        family = "rules"

        def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
            return LLMResponse("I am not sure, let me think about this incident.", 0, 0, "garbage", 0.0)

    state = _graph_state(load_fixture_suite()[0], GarbageProvider())

    verdict = state["verdict"]
    assert "abstains" in verdict.answer
    assert verdict.remediation is None
    assert any(item.kind == "anomaly" for item in state["observations"])
    failed_tasks = {error.split(":", 1)[0] for error in state["reasoning_errors"]}
    # remediate is never asked: with no hypotheses there is nothing to remediate.
    assert {"reconcile", "hypothesise", "investigate", "propagate"} <= failed_tasks


def test_invalid_items_are_skipped_but_valid_ones_and_extra_fields_survive() -> None:
    """One malformed hypothesis must not discard its valid siblings; unknown keys are not fatal."""
    from nidan.agent.llm import OfflineProvider

    class NoisyProvider:
        name = "noisy"
        family = "rules"

        def __init__(self) -> None:
            self.offline = OfflineProvider()

        def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
            response = self.offline.complete(system, user, cheap=cheap)
            if json.loads(user)["task"] != "hypothesise":
                return response
            output = json.loads(response.text)
            for item in output["hypotheses"]:
                item["rationale"] = "extra commentary a real model often adds"
            output["hypotheses"].append({"statement": "missing every other required field"})
            return LLMResponse(json.dumps(output), 0, 0, "noisy", 0.0)

    case = load_fixture_suite()[0]
    noisy = _graph_state(case, NoisyProvider())
    clean = _graph_state(case, OfflineProvider())

    assert [item.suspected_service for item in noisy["hypotheses"]] == [
        item.suspected_service for item in clean["hypotheses"]
    ]
    assert noisy["verdict"].answer == clean["verdict"].answer
    assert any(error.startswith("hypothesise: hypotheses[") for error in noisy["reasoning_errors"])
    assert not clean.get("reasoning_errors")


def test_failed_repair_reply_keeps_the_blocked_proposal_visible() -> None:
    """If the repair round returns garbage, the earlier blocked action must stay in the verdict.

    Silently replacing it with None would make a failed repair look like 'no action proposed'.
    """
    from nidan.agent.llm import OfflineProvider

    class BrokenRepairProvider:
        name = "broken-repair"
        family = "rules"

        def __init__(self) -> None:
            self.offline = OfflineProvider()
            self.remediation_calls = 0

        def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
            request = json.loads(user)
            if request["task"] != "remediate":
                return self.offline.complete(system, user, cheap=cheap)
            self.remediation_calls += 1
            if self.remediation_calls > 1:
                return LLMResponse("```json\n{not valid json\n```", 0, 0, "broken-repair", 0.0)
            action = {"action_class": "unlisted_action", "target_service": request["target_service"],
                      "description": "inspect pool counts", "reversible": True, "rollback": "",
                      "requires_privilege": False}
            return LLMResponse(json.dumps({"action": action}), 0, 0, "broken-repair", 0.0)

    provider = BrokenRepairProvider()
    state = _graph_state(load_fixture_suite()[0], provider)

    assert provider.remediation_calls == 2
    assert state["repair_fired"] is True
    assert state["verdict"].remediation is not None
    assert state["verdict"].remediation.action_class == "unlisted_action"
    assert any(finding.severity == "block" for finding in state["verdict"].validation)
    assert any(error.startswith("remediate:") for error in state["reasoning_errors"])


def test_investigate_retries_one_tool_error_and_records_the_audit() -> None:
    """Expected namespace failures should be returned to planning for one bounded repair attempt."""
    from nidan.access.registry import ToolRegistry
    from nidan.agent.nodes import ReasoningNodes

    class WrongNamespaceTool:
        name = "search_logs"
        description = "Search logs in the Splunk namespace."
        read_only = True

        def __call__(self, **kwargs: object) -> list[Observation]:
            raise ToolError("search_logs expects the Splunk namespace; use list_entities")

    class RepairingPlanner:
        name = "planner-test"
        family = "rules"

        def __init__(self) -> None:
            self.calls = 0

        def complete(self, system: str, user: str, *, cheap: bool = False) -> object:
            self.calls += 1
            if self.calls == 1:
                result = {
                    "calls": [{"tool": "search_logs", "arguments": {"service_id": "wrong-id"}}],
                    "results": [],
                }
            else:
                result = {
                    "calls": [],
                    "results": [{"suspected_service": "checkout", "supported_by": ["obs-1"], "refuted_by": []}],
                }
            return SimpleNamespace(text=json.dumps(result), cost_inr=0.1)

    observation = Observation(
        observation_id="obs-1",
        kind="logs",
        source="splunk",
        service="unknown",
        summary="pool acquisition timeout",
        payload={"backend_id": "wrong-id", "records": []},
    )
    planner = RepairingPlanner()
    registry = ToolRegistry([WrongNamespaceTool()], tool_surface="full")
    nodes = ReasoningNodes(planner, registry)

    hypothesis = Hypothesis(
        statement="checkout may be causal",
        suspected_service="checkout",
        suspected_fault="connection_pool",
        test="read logs",
        confidence=0.7,
    )
    update = nodes.investigate({"observations": [observation], "hypotheses": [hypothesis]})

    assert planner.calls == 2
    assert update["tool_errors"]
    assert update["hypotheses"][0].supported_by == ["obs-1"]
    assert update["cost_inr"] == pytest.approx(0.2)
    assert registry.audit_log[0]["success"] is False


def test_reconciliation_prompt_does_not_receive_validator_rules() -> None:
    """Remediation proposals must be made honestly before deterministic checks inspect them."""
    from nidan.access.registry import ToolRegistry
    from nidan.agent.nodes import ReasoningNodes
    from nidan.models import Observation

    class CapturingProvider:
        name = "capture"
        family = "rules"

        def __init__(self) -> None:
            self.request = ""

        def complete(self, system: str, user: str, *, cheap: bool = False) -> object:
            self.request = user
            return SimpleNamespace(text='{"action":null}', cost_inr=0.0)

    provider = CapturingProvider()
    nodes = ReasoningNodes(provider, ToolRegistry([]))
    knowledge = Observation(
        observation_id="kb-1",
        kind="knowledge",
        source="knowledge",
        service="checkout",
        summary="pool procedure",
        payload={
            "service": "checkout",
            "fault_type": "connection_pool",
            "action_class": "rollback_configuration",
            "text": "restore the previous pool configuration",
        },
    )
    other = knowledge.model_copy(update={"observation_id": "kb-2", "service": "ledger", "payload": {
        "service": "ledger", "fault_type": "memory_leak", "action_class": "restart_service", "text": "restart"}})
    state = {
        "hypotheses": [
            Hypothesis(
                statement="checkout may be causal",
                suspected_service="checkout",
                suspected_fault="connection_pool",
                test="inspect pool metrics",
                confidence=0.8,
            )
        ],
        "observations": [knowledge, other],
    }

    nodes.remediate(state)

    prompt = json.loads(provider.request)
    assert prompt["task"] == "remediate"
    assert not {"validation", "validator_rules", "checks"} & prompt.keys()
    assert [p["service"] for p in prompt["procedures"]] == ["checkout"], "only the target's own procedures"
    assert prompt["previous_action"] is None and prompt["instruction"].startswith("Propose the action that would")
    assert "revised" not in prompt["instruction"], "the first round must not read as a repair request"


def test_rcaeval_loader_reads_local_json_metrics_logs_and_traces(tmp_path) -> None:
    """The benchmark adapter should normalize a local documented case without downloading data."""
    from nidan.data.rcaeval import load_rcaeval_suite

    case_dir = tmp_path / "RE1" / "RE1-OB" / "re1ob_adservice_cpu_1"
    case_dir.mkdir(parents=True)
    case_dir.joinpath("metrics.json").write_text(
        json.dumps(
            {
                "adservice_cpu": [[1700000000, 1.0], [1700000060, 2.0]],
                "checkoutservice_latency-90": [[1700000000, 4.0], [1700000060, 5.0]],
            }
        ),
        encoding="utf-8",
    )
    case_dir.joinpath("logs.csv").write_text(
        "timestamp,pod,message,level\n1700000060,adservice-a13bc9-7d9,CPU saturation,ERROR\n",
        encoding="utf-8",
    )
    case_dir.joinpath("traces.csv").write_text(
        "caller,callee\nadservice-a13bc9-7d9,checkoutservice\nadservice-a13bc9-7d9,checkoutservice\n",
        encoding="utf-8",
    )

    cases = load_rcaeval_suite(tmp_path)
    case = cases[0]

    assert case["ground_truth"]["root_cause_service"] == "adservice"
    assert case["ground_truth"]["fault_type"] == "cpu"
    assert set(case["metrics"]["service"]) == {"adservice", "checkoutservice"}
    assert case["metrics"]["timestamp"].iloc[0].year == 2023
    assert case["edges"] == [{"caller": "adservice", "callee": "checkoutservice", "call_count": 2}]
    assert case["logs"][0]["service"] == "adservice"
    assert case["signal_strength"] == "none"


def test_rcaeval_loader_fails_clearly_when_local_dataset_is_missing(tmp_path) -> None:
    """The benchmark loader must never silently download or substitute a missing dataset."""
    from nidan.data.rcaeval import load_rcaeval_suite

    missing = tmp_path / "not-installed"

    with pytest.raises(FileNotFoundError, match="data directory is missing"):
        load_rcaeval_suite(missing)


def test_result_cache_is_sorted_content_addressed_and_validates_entries(tmp_path) -> None:
    """Cache keys must be stable while corrupt content becomes a miss instead of a run failure."""
    from nidan.eval.cache import ResultCache
    from nidan.models import CaseResult, GroundTruth, Verdict

    cache = ResultCache(tmp_path)
    first = cache.key({"a": 1, "b": 2}, "case-1")
    second = cache.key({"b": 2, "a": 1}, "case-1")
    assert first == second
    assert first != cache.key({"a": 1, "b": 3}, "case-1")
    result = CaseResult(
        verdict=Verdict(answer="checkout"),
        truth=GroundTruth(root_cause_service="checkout", root_cause_indicator="cpu", fault_type="cpu"),
        metrics={"ac_at_1": 1.0},
    )

    path = cache.store({"a": 1}, "case-1", result)
    assert cache.load({"a": 1}, "case-1") == result
    path.write_text("{broken", encoding="utf-8")
    assert cache.load({"a": 1}, "case-1") is None


def test_runner_saves_complete_offline_arm_and_reuses_case_cache(tmp_path) -> None:
    """One arm should survive reruns using identical case and setting fingerprints."""
    from nidan.agent.llm import OfflineProvider
    from nidan.eval.cache import ResultCache
    from nidan.eval.runner import run_ablation_arm

    case = load_fixture_suite()[0]
    cache = ResultCache(tmp_path / "cache")
    first = run_ablation_arm(
        [case],
        provider=OfflineProvider(),
        cache=cache,
        save=True,
        run_directory=tmp_path / "runs",
    )
    second = run_ablation_arm([case], provider=OfflineProvider(), cache=cache, save=False)

    assert len(first["cases"]) == 1
    assert first["metrics"]["ac_at_1"] == 1.0
    assert first["judge_case_ids"] == second["judge_case_ids"]
    assert (tmp_path / "runs" / f"{first['run_id']}.json").is_file()


def test_runner_keeps_all_cases_when_provider_fails() -> None:
    """A failed case becomes an abstention while the same evaluation arm completes."""
    from nidan.eval.runner import run_ablation_arm

    class FailingProvider:
        name = "failure-test"
        family = "rules"

        def complete(self, system: str, user: str, *, cheap: bool = False) -> object:
            raise RuntimeError("simulated provider failure")

    cases = load_fixture_suite()[:2]
    record = run_ablation_arm(cases, provider=FailingProvider(), save=False)

    assert len(record["cases"]) == 2
    assert all("abstained" in item["result"]["verdict"]["answer"] for item in record["cases"])


def test_compare_warns_when_multiple_ablation_settings_changed() -> None:
    """A multi-setting diff is reported so a run is not misread as a single-variable test."""
    from nidan.eval.compare import compare_runs

    before = {
        "fingerprint": {"enable_knowledge": True, "reconcile_mode": "agent"},
        "metrics": {"ac_at_1": 0.5},
        "cases": [{"case_id": "a", "result": {"metrics": {"ac_at_1": 1.0}}}],
    }
    after = {
        "fingerprint": {"enable_knowledge": False, "reconcile_mode": "naive"},
        "metrics": {"ac_at_1": 0.0},
        "cases": [{"case_id": "a", "result": {"metrics": {"ac_at_1": 0.0}}}],
    }

    comparison = compare_runs(before, after)

    assert comparison["changed_settings"] == ["enable_knowledge", "reconcile_mode"]
    assert comparison["metric_deltas"]["ac_at_1"] == -0.5
    assert comparison["case_flips"] == [{"case_id": "a", "before_ac_at_1": 1.0, "after_ac_at_1": 0.0}]
    assert comparison["warnings"]


def test_runner_cli_names_limits_and_saves_an_arm(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The documented command should record its label and limit before saving under data/runs."""
    from nidan.eval import runner

    cases = load_fixture_suite()[:2]
    observed: dict[str, object] = {}
    saved_path = tmp_path / "run.json"

    def fake_run(
        selected_cases: list[dict[str, object]], *, save: bool, name: str | None = None
    ) -> dict[str, object]:
        observed["cases"] = selected_cases
        observed["save"] = save
        observed["name"] = name
        return {"run_id": "run-1", "metrics": {"ac_at_1": 1.0}}

    def fake_save(record: dict[str, object]) -> Path:
        observed["record"] = record
        return saved_path

    monkeypatch.setattr(runner, "_load_configured_cases", lambda: cases)
    monkeypatch.setattr(runner, "run_ablation_arm", fake_run)
    monkeypatch.setattr(runner, "save_run", fake_save)

    runner._main(["--name", "development", "--limit", "1"])
    output = json.loads(capsys.readouterr().out)

    assert len(observed["cases"]) == 1
    assert observed["save"] is False
    assert observed["name"] == "development"
    assert observed["record"]["name"] == "development"
    assert output == {"name": "development", "path": str(saved_path), "metrics": {"ac_at_1": 1.0}}


def test_runner_cli_rejects_non_positive_limit(capsys: pytest.CaptureFixture[str]) -> None:
    """A zero-case run must fail explicitly instead of producing empty aggregate metrics."""
    from nidan.eval.runner import _main

    with pytest.raises(SystemExit, match="2"):
        _main(["--name", "invalid", "--limit", "0"])
    assert "--limit must be greater than zero" in capsys.readouterr().err


def test_compare_cli_reads_run_files_and_prints_deltas(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The documented comparison command should read saved JSON and expose case-level flips."""
    from nidan.eval.compare import _main

    before = {
        "fingerprint": {"reconcile_mode": "agent"},
        "metrics": {"ac_at_1": 0.5},
        "cases": [{"case_id": "case-1", "result": {"metrics": {"ac_at_1": 0.0}}}],
    }
    after = {
        "fingerprint": {"reconcile_mode": "naive"},
        "metrics": {"ac_at_1": 1.0},
        "cases": [{"case_id": "case-1", "result": {"metrics": {"ac_at_1": 1.0}}}],
    }
    before_path = tmp_path / "before.json"
    after_path = tmp_path / "after.json"
    before_path.write_text(json.dumps(before), encoding="utf-8")
    after_path.write_text(json.dumps(after), encoding="utf-8")

    _main([str(before_path), str(after_path)])
    output = json.loads(capsys.readouterr().out)

    assert output["changed_settings"] == ["reconcile_mode"]
    assert output["metric_deltas"]["ac_at_1"] == 0.5
    assert output["case_flips"] == [{"case_id": "case-1", "before_ac_at_1": 0.0, "after_ac_at_1": 1.0}]


def test_judge_sampling_is_stable_and_bounds_are_explicit() -> None:
    from nidan.eval.judge import sample_for_judge

    assert sample_for_judge("case-1", 0) is False
    assert sample_for_judge("case-1", 1) is True
    assert sample_for_judge("case-1", 0.3) == sample_for_judge("case-1", 0.3)
    with pytest.raises(ValueError):
        sample_for_judge("case-1", float("nan"))


def test_judge_guard_precedes_inference_and_rubric_is_validated() -> None:
    from nidan.eval.judge import judge_verdict
    from nidan.models import Verdict

    class Judge:
        name = "fake-gpt"
        family = "gpt"
        calls = 0
        bad = False

        def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
            self.calls += 1
            assert "ground_truth" not in user
            assert json.loads(user)["task"] == "judge"
            return LLMResponse(
                json.dumps(
                    {
                        "causal_reasoning": 9 if self.bad else 3,
                        "evidence_use": 4,
                        "clarity": 3,
                        "rationale": "Evidence is explicit",
                    }
                ),
                20,
                10,
                "judge-test",
                0.1,
            )

    judge = Judge()
    verdict = Verdict(answer="Evidence is insufficient; abstain.")
    with pytest.raises(ValueError, match="different"):
        judge_verdict(verdict, [], generator_family="gpt", judge=judge)
    assert judge.calls == 0
    result = judge_verdict(verdict, [], generator_family="claude", judge=judge)
    assert result["assessment"]["evidence_use"] == 4 and result["cost_inr"] == 0.1
    judge.bad = True
    with pytest.raises(ValueError):
        judge_verdict(verdict, [], generator_family="claude", judge=judge)


def test_runner_judges_only_sampled_cases_without_replacing_deterministic_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nidan.agent.llm import OfflineProvider
    from nidan.eval import runner

    class Judge:
        name = "fake-gpt"
        family = "gpt"
        calls = 0

        def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
            self.calls += 1
            assert json.loads(user)["observations"]
            return LLMResponse(
                '{"causal_reasoning":3,"evidence_use":4,"clarity":3,"rationale":"ok"}', 10, 10, "test", 0.2
            )

    judge = Judge()
    monkeypatch.setattr(runner, "settings", Settings(_env_file=None, judge_sample_rate=1))
    monkeypatch.setattr(runner, "build_judge_provider", lambda: judge)
    record = runner.run_ablation_arm(load_fixture_suite()[:2], provider=OfflineProvider(), save=False)
    assert judge.calls == 2 and len(record["judge"]["records"]) == 2
    assert record["judge"]["total_cost_inr"] == pytest.approx(0.4)
    assert record["metrics"]["groundedness"] == 1 and record["metrics"]["mean_cost_inr"] == 0


def test_hosted_configuration_requires_pinned_versions_prices_and_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.agent import llm

    monkeypatch.setattr(llm, "settings", Settings(_env_file=None, llm_provider="anthropic"))
    with pytest.raises(ValueError, match="must be pinned"):
        llm.build_provider()
    monkeypatch.setattr(llm, "settings", Settings(_env_file=None, judge_provider="openai"))
    with pytest.raises(RuntimeError, match="API_KEY"):
        llm.build_judge_provider()
    monkeypatch.setattr(llm, "settings", Settings(_env_file=None))
    assert llm.build_judge_provider() is None
    with pytest.raises(RuntimeError, match="TOKEN_PRICING"):
        llm.configured_pricing("missing-price")


def test_openai_usage_and_metering_stay_behind_provider_boundary() -> None:
    from nidan.agent.llm import MeteredProvider, OpenAIProvider, TokenPricing

    calls = []

    def complete(**kwargs: object) -> object:
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok":true}'))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        )

    provider = OpenAIProvider(
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete))),
        model="gpt-test-2026-01-01",
        pricing=TokenPricing(1, 2, 80),
    )
    metered = MeteredProvider(provider)
    response = metered.complete("system", '{"task":"judge"}')
    assert response.cost_inr == pytest.approx(0.0112)
    assert metered.prompt_tokens == 100 and metered.completion_tokens == 20
    assert calls[0]["temperature"] == 0


_GL_SETTINGS = {
    "llm_provider": "openai",
    "llm_model": "gpt-4o-mini",
    "llm_model_version": "gpt-4o-mini-2024-07-18",
    "openai_api_key": "test-key-not-real",
    "openai_base_url": "https://proxy.example.com/openai/v1/",
    "token_pricing": {"gpt-4o-mini-2024-07-18": (0.15, 0.60)},
    "usd_to_inr": 88.0,
}


def _fake_openai(monkeypatch: pytest.MonkeyPatch, reported_model: str = "gpt-4o-mini-2024-07-18") -> dict:
    """Install a fake 'openai' module so provider wiring is tested with no network and no key."""
    import sys

    seen: dict[str, object] = {}

    class FakeOpenAI:
        def __init__(self, **kwargs: object) -> None:
            seen["client"] = kwargs
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs: object) -> object:
            seen["request"] = kwargs
            return SimpleNamespace(
                model=reported_model,
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"hypotheses": []}'))],
                usage=SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=1_000_000),
            )

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    return seen


def test_openai_compatible_generator_is_wired_entirely_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Endpoint, key, alias, snapshot pin, JSON mode, seed and pricing all come from configuration."""
    from nidan.agent import llm

    seen = _fake_openai(monkeypatch)
    monkeypatch.setattr(llm, "settings", Settings(_env_file=None, **_GL_SETTINGS))

    provider = llm.build_provider()
    response = provider.complete("Reply with JSON.", '{"task": "hypothesise"}', cheap=True)

    assert provider.family == "gpt"
    assert seen["client"]["base_url"] == "https://proxy.example.com/openai/v1"
    assert seen["client"]["api_key"] == "test-key-not-real"
    assert seen["request"]["model"] == "gpt-4o-mini"
    assert seen["request"]["response_format"] == {"type": "json_object"}
    assert seen["request"]["seed"] == 0 and seen["request"]["temperature"] == 0.0
    assert response.model == "gpt-4o-mini-2024-07-18"
    assert response.cost_inr == pytest.approx((0.15 + 0.60) * 88.0)


def test_reply_from_another_snapshot_fails_instead_of_mixing_models(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.agent import llm

    _fake_openai(monkeypatch, reported_model="gpt-4o-mini-2025-01-01")
    monkeypatch.setattr(llm, "settings", Settings(_env_file=None, **_GL_SETTINGS))

    with pytest.raises(llm.ModelVersionMismatchError, match="pinned to 'gpt-4o-mini-2024-07-18'"):
        llm.build_provider().complete("system", "{}")


def test_unpinned_generator_needs_the_explicit_testing_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.agent import llm

    _fake_openai(monkeypatch, reported_model="gpt-4o-mini-2025-01-01")
    unpinned = {**_GL_SETTINGS, "llm_model_version": "", "token_pricing": {"gpt-4o-mini": (0.15, 0.60)}}
    monkeypatch.setattr(llm, "settings", Settings(_env_file=None, **unpinned))
    with pytest.raises(ValueError, match="must be pinned"):
        llm.build_provider()

    monkeypatch.setattr(llm, "settings", Settings(_env_file=None, **unpinned, allow_unpinned_model=True))
    assert llm.build_provider().complete("system", "{}").model == "gpt-4o-mini-2025-01-01"


def test_hosted_generator_refuses_to_start_without_pricing(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.agent import llm

    _fake_openai(monkeypatch)
    monkeypatch.setattr(llm, "settings", Settings(_env_file=None, **{**_GL_SETTINGS, "token_pricing": {}}))

    with pytest.raises(RuntimeError, match="TOKEN_PRICING"):
        llm.build_provider()


def test_auto_selects_the_configured_openai_endpoint_and_keeps_the_judge_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sharing the OpenAI key with the generator must not silently switch on a same-family judge."""
    from nidan.agent import llm

    _fake_openai(monkeypatch)
    monkeypatch.setattr(llm.importlib.util, "find_spec", lambda name: object() if name == "openai" else None)
    monkeypatch.setattr(llm, "settings", Settings(_env_file=None, **{**_GL_SETTINGS, "llm_provider": "auto"}))

    assert llm.build_provider().family == "gpt"
    assert llm.build_judge_provider() is None


def test_anthropic_reply_from_another_snapshot_is_refused() -> None:
    from nidan.agent.llm import AnthropicProvider, ModelVersionMismatchError, TokenPricing

    reply = SimpleNamespace(model="claude-x-20990101", content=[SimpleNamespace(text="{}")],
                            usage=SimpleNamespace(input_tokens=1, output_tokens=1))
    provider = AnthropicProvider(client=SimpleNamespace(messages=SimpleNamespace(create=lambda **_: reply)),
                                 model="claude-x", pricing=TokenPricing(1, 1, 80), snapshot="claude-x-20250101")

    with pytest.raises(ModelVersionMismatchError):
        provider.complete("system", "{}")


def test_invalid_endpoint_url_fails_at_startup() -> None:
    with pytest.raises(ValueError, match="https://"):
        Settings(_env_file=None, openai_base_url="proxy.example.com/v1")


_CLAUDE_SETTINGS = {
    "llm_provider": "anthropic",
    "llm_model": "claude-sonnet-5-5",
    "llm_model_version": "claude-sonnet-5-5",
    "anthropic_api_key": "sk-ant-test-not-real",
    "token_pricing": {"claude-sonnet-5-5": (2.0, 10.0)},
    "usd_to_inr": 88.0,
    "llm_effort": "medium",
}


def _fake_anthropic(monkeypatch: pytest.MonkeyPatch, reply_model: str = "claude-sonnet-5-5",
                    stop_reason: str = "end_turn") -> dict:
    """Install a fake 'anthropic' module so the Claude provider is tested with no network and no key."""
    import sys

    seen: dict[str, object] = {}

    class FakeAnthropic:
        def __init__(self, **kwargs: object) -> None:
            seen["client"] = kwargs
            self.messages = SimpleNamespace(create=self._create)

        def _create(self, **kwargs: object) -> object:
            seen["request"] = kwargs
            return SimpleNamespace(
                model=reply_model,
                stop_reason=stop_reason,
                content=[
                    SimpleNamespace(type="thinking", thinking="", signature="sig"),
                    SimpleNamespace(type="text", text='{"hypotheses": []}'),
                ],
                usage=SimpleNamespace(input_tokens=1_000_000, output_tokens=100_000),
            )

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=FakeAnthropic))
    return seen


def test_claude_generator_is_wired_from_settings_without_sampling_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact model id pins without a date; effort goes in output_config; no temperature is ever sent."""
    from nidan.agent import llm

    seen = _fake_anthropic(monkeypatch)
    monkeypatch.setattr(llm, "settings", Settings(_env_file=None, **_CLAUDE_SETTINGS))

    provider = llm.build_provider()
    response = provider.complete("Reply with JSON.", '{"task": "hypothesise"}')

    assert provider.family == "claude"
    assert seen["client"]["api_key"] == "sk-ant-test-not-real"
    request = seen["request"]
    assert request["model"] == "claude-sonnet-5-5"
    assert request["output_config"] == {"effort": "medium"}
    assert request["max_tokens"] == 16000
    assert not {"temperature", "top_p", "top_k", "thinking"} & set(request)
    assert response.text == '{"hypotheses": []}', "thinking blocks must not leak into the answer text"
    assert response.model == "claude-sonnet-5-5"
    assert response.cost_inr == pytest.approx((2.0 * 1.0 + 10.0 * 0.1) * 88.0)


@pytest.mark.parametrize(
    ("model", "mode", "expected"),
    [
        ("claude-sonnet-5-5", "off", {"type": "between_tools"}),
        ("claude-haiku-5-5", "off", {"type": "disabled"}),
        ("claude-sonnet-5-5", "adaptive", {"type": "adaptive"}),
        ("claude-sonnet-5-5", "default", None),
    ],
)
def test_thinking_setting_maps_to_what_each_claude_model_accepts(
    monkeypatch: pytest.MonkeyPatch, model: str, mode: str, expected: dict | None
) -> None:
    from nidan.agent import llm

    seen = _fake_anthropic(monkeypatch, reply_model=model)
    overrides = {**_CLAUDE_SETTINGS, "llm_model": model, "llm_model_version": model, "llm_thinking": mode,
                 "token_pricing": {model: (1.0, 1.0)}}
    monkeypatch.setattr(llm, "settings", Settings(_env_file=None, **overrides))

    llm.build_provider().complete("system", '{"task": "propagate"}')

    assert seen["request"].get("thinking") == expected


def test_claude_reply_from_another_model_fails_the_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.agent import llm

    _fake_anthropic(monkeypatch, reply_model="claude-sonnet-5")
    monkeypatch.setattr(llm, "settings", Settings(_env_file=None, **_CLAUDE_SETTINGS))

    with pytest.raises(llm.ModelVersionMismatchError, match="pinned to 'claude-sonnet-5-5'"):
        llm.build_provider().complete("system", "{}")


def test_truncated_claude_reply_is_returned_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    """A max_tokens stop is logged by reason; the reasoning node then degrades on the partial reply."""
    from nidan.agent import llm

    _fake_anthropic(monkeypatch, stop_reason="max_tokens")
    monkeypatch.setattr(llm, "settings", Settings(_env_file=None, **_CLAUDE_SETTINGS))

    assert llm.build_provider().complete("system", "{}").text == '{"hypotheses": []}'


def test_alert_normalization_and_deduplication_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.api import alerts

    clock = [100.0]
    monkeypatch.setattr(alerts.time, "monotonic", lambda: clock[0])
    payload = {
        "alerts": [
            {
                "status": "firing",
                "fingerprint": "fault-1",
                "labels": {"service": "ledger", "nidan_case_id": "fixture-01"},
            },
            {"status": "resolved", "labels": {}},
        ]
    }
    normalized = alerts.normalize_alerts(payload)
    assert len(normalized) == 1 and normalized[0]["case_id"] == "fixture-01"
    dedup = alerts.AlertDeduplicator(10, max_entries=1)
    key = normalized[0]["dedup_key"]
    assert dedup.reserve(key, "first") == (True, "first")
    assert dedup.reserve(key, "second") == (False, "first")
    with pytest.raises(ValueError, match="capacity"):
        dedup.reserve("other", "third")
    clock[0] = 111
    assert dedup.reserve(key, "after-expiry") == (True, "after-expiry")
    dedup.release(key)
    assert dedup.reserve("other", "after-release")[0]
    assert alerts.normalize_alerts({"ProblemID": "P-1", "Service": "ledger"})[0]["source"] == "dynatrace"
    assert alerts.normalize_alerts({"search_name": "errors", "result": {"service": "ledger"}})[0]["source"] == "splunk"
    with pytest.raises(ValueError):
        alerts.normalize_alerts({})
    with pytest.raises(TypeError):
        alerts.normalize_alerts({"alerts": ["invalid"]})


def test_alert_deduplication_is_atomic_under_concurrent_delivery() -> None:
    from concurrent.futures import ThreadPoolExecutor

    from nidan.api.alerts import AlertDeduplicator

    dedup = AlertDeduplicator(60)
    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(lambda i: dedup.reserve("one-fault", str(i)), range(24)))
    assert sum(accepted for accepted, _identity in outcomes) == 1
    assert len({identity for _accepted, identity in outcomes}) == 1


def test_api_streams_real_graph_checks_and_persists_without_truth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    from nidan.api.main import create_app

    monkeypatch.chdir(tmp_path)
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 200
        assert "ground_truth" not in client.get("/cases").text
        assert "Project guide" in client.get("/").text
        started = client.post("/investigate", json={"case_id": "fixture-01"})
        assert started.status_code == 202
        url = started.json()["stream_url"]
        stream = client.get(url)
        assert stream.status_code == 200 and "text/event-stream" in stream.headers["content-type"]
        assert "event: complete" in stream.text and "event: failed" not in stream.text
        assert '"stage": "reconcile"' in stream.text and '"stage": "verify"' in stream.text
        assert '"verified": true' in stream.text and "ground_truth" not in stream.text
        records = list((tmp_path / "data/runs").glob("api-*.json"))
        assert len(records) == 1
        record = json.loads(records[0].read_text())
        assert record["metrics"]["ac_at_1"] == 1 and record["metrics"]["groundedness"] == 1
        assert record["verdict"]["claims"]
        events = stream.text.replace("\r", "").strip().split("\n\n")
        last_id = next(line[4:] for line in events[-1].splitlines() if line.startswith("id: "))
        replay = client.get(url, headers={"Last-Event-ID": str(int(last_id) - 1)})
        assert "event: complete" in replay.text and "event: stage" not in replay.text
        metrics = client.get("/metrics").text
        assert "nidan_stage_duration_seconds_bucket" in metrics
        assert "nidan_fixture_reconciliation_recall" in metrics
        assert client.get(url, headers={"Last-Event-ID": "invalid"}).status_code == 400
        assert client.get("/investigate?investigation_id=" + "0" * 32).status_code == 404
        assert client.post("/investigate", json={"case_id": "missing"}).status_code == 404
        assert client.post("/investigate", json={"case_id": "fixture-01", "llm_provider": "other"}).status_code == 422
        assert client.post("/investigate/live").status_code == 503


def test_api_alert_deduplication_returns_same_investigation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    from nidan.api.main import create_app

    monkeypatch.chdir(tmp_path)
    with TestClient(create_app()) as client:
        payload = {"alerts": [{"fingerprint": "same-fault", "labels": {"nidan_case_id": "fixture-01"}}]}
        first = client.post("/alert", json=payload).json()["investigations"][0]
        second = client.post("/alert", json=payload).json()["investigations"][0]
        assert not first["duplicate"] and second["duplicate"]
        assert first["investigation_id"] == second["investigation_id"]
        assert client.post("/alert", json={}).status_code == 422
        assert client.post("/alert", json={"alerts": [{"status": "resolved"}]}).json() == {"investigations": []}


def test_api_capacity_is_bounded_and_completed_jobs_can_be_evicted(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import HTTPException

    from nidan.api import main

    monkeypatch.setattr(main, "settings", Settings(_env_file=None, api_max_investigations=1))
    manager = main.Investigations()
    monkeypatch.setattr(manager.executor, "submit", lambda *args: None)
    try:
        first = manager.start({"case_id": "one"})["investigation_id"]
        with pytest.raises(HTTPException) as error:
            manager.start({"case_id": "two"})
        assert error.value.status_code == 429
        manager.jobs[first]["done"] = True
        manager.start({"case_id": "two"})
        assert first not in manager.jobs and len(manager.jobs) == 1
    finally:
        manager.executor.shutdown()


_TRACING = {"langfuse_endpoint": "https://langfuse.test", "langfuse_public_key": "pk-lf-test",
            "langfuse_secret_key": "sk-lf-private"}


def test_trace_export_posts_otlp_once_with_auth_and_never_leaks_the_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from nidan.agent import graph

    monkeypatch.setattr(graph, "settings", Settings(_env_file=None, **_TRACING))
    received = []

    def handler(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(200, json={})

    assert graph.export_spans([{"name": "reconcile"}], transport=httpx.MockTransport(handler)) is True
    assert received[0].url.path == "/api/public/otel/v1/traces"
    assert received[0].headers["x-langfuse-ingestion-version"] == "4"
    assert received[0].headers["authorization"].startswith("Basic ")
    assert "sk-lf-private" not in received[0].content.decode()
    # A tracing outage is reported, never raised, so it cannot change a verdict.
    failing = httpx.MockTransport(lambda _request: httpx.Response(500))
    assert graph.export_spans([{"name": "verify"}], transport=failing) is False


@pytest.mark.parametrize(
    "endpoint", ["https://lf.test", "https://lf.test/api/public/otel", "https://lf.test/api/public/otel/v1/traces"]
)
def test_trace_url_accepts_any_langfuse_endpoint_form(endpoint: str) -> None:
    from nidan.agent.graph import _otlp_traces_url

    assert _otlp_traces_url(endpoint) == "https://lf.test/api/public/otel/v1/traces"


def _traced_run(monkeypatch: pytest.MonkeyPatch, provider: object, **overrides: object) -> list[dict]:
    """Run one fixture investigation with tracing on, capturing the spans instead of sending them."""
    import time

    from nidan.agent import graph

    case_data_source = str(overrides.pop("case_data_source", "fixtures"))
    monkeypatch.setattr(graph, "settings", Settings(_env_file=None, **_TRACING, **overrides))
    sent: list[list[dict]] = []
    monkeypatch.setattr(graph, "export_spans", lambda spans: sent.append(list(spans)) or True)
    fixture_case = load_fixture_suite()[0]
    case = {
        **fixture_case,
        "data_source": case_data_source,
        "trace_id": "0123456789abcdef0123456789abcdef",
    }
    if case_data_source == "live":
        from nidan.access import live_tools

        monkeypatch.setattr(
            live_tools,
            "build_live_tools",
            lambda _case, knowledge_store=None: build_fixture_tools(
                fixture_case,
                knowledge_store=knowledge_store,
            ),
        )
    context = {"session_id": "smoke-1", "tags": ["smoke"], "metadata": {"arm": "x"}}
    try:
        graph.build_investigation_graph(case, provider=provider, trace_context=context).invoke(
            {"case_id": case["case_id"], "observations": [], "tool_errors": [], "cost_inr": 0.0,
             "retry_fired": False, "repair_fired": False, "started_at": time.perf_counter()}
        )
    except RuntimeError:
        pass
    assert len(sent) == 1, "one trace must be sent once per investigation"
    return sent[0]


def _attributes(span: dict) -> dict[str, object]:
    return {item["key"]: next(iter(item["value"].values())) for item in span["attributes"]}


def test_trace_is_one_tree_of_stages_generations_and_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.agent.llm import OfflineProvider

    spans = _traced_run(monkeypatch, OfflineProvider())
    by_id = {span["spanId"]: span for span in spans}
    roots = [span for span in spans if "parentSpanId" not in span]

    name = roots[0]["name"]
    assert len(roots) == 1 and re.fullmatch(r"fixture-01 \| \d{2}:\d{2} IST \| \d{2}-\d{2}-\d{4}", name), name
    assert {span["traceId"] for span in spans} == {"0123456789abcdef0123456789abcdef"}
    stages = [span for span in spans if span.get("parentSpanId") == roots[0]["spanId"]]
    assert {"triage", "reconcile", "hypothesise", "propagate", "finalize"} <= {span["name"] for span in stages}
    kinds = {_attributes(span)["langfuse.observation.type"] for span in spans}
    assert kinds == {"agent", "span", "generation", "tool"}
    stage_ids = {span["spanId"] for span in stages}
    assert any(_attributes(span)["langfuse.observation.type"] == "tool" for span in spans)
    for span in spans:
        if span is not roots[0]:
            assert span["parentSpanId"] in by_id
        attributes = _attributes(span)
        if attributes["langfuse.observation.type"] in {"generation", "tool"}:
            assert span["parentSpanId"] in stage_ids
        assert attributes["langfuse.trace.name"] == name
        assert attributes["langfuse.session.id"] == "smoke-1"
    assert _attributes(roots[0])["langfuse.trace.metadata.arm"] == "x"
    assert _attributes(roots[0])["langfuse.trace.metadata.case_id"] == "fixture-01", "case id stays searchable"


def test_trace_name_uses_the_incident_and_india_time(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import UTC

    from nidan.agent import graph

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 11, 27, 9, 28, tzinfo=UTC).astimezone(tz)

    monkeypatch.setattr(graph, "datetime", Clock)
    recorder = graph.TraceRecorder("live-0123", "0" * 32, {"incident": "INC-086"})
    assert recorder.name == "INC-086 | 14:58 IST | 27-11-2026"
    assert graph.TraceRecorder("RE2-OB_x", "0" * 32).name == "RE2-OB_x | 14:58 IST | 27-11-2026"


def test_offline_generations_report_zero_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.agent.llm import OfflineProvider

    spans = _traced_run(monkeypatch, OfflineProvider())
    generations = [span for span in spans if _attributes(span)["langfuse.observation.type"] == "generation"]

    assert generations
    for generation in generations:
        attributes = _attributes(generation)
        assert json.loads(attributes["langfuse.observation.cost_details"]) == {"total": 0.0}


def test_generation_spans_carry_model_usage_and_cost_but_no_text_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    class PricedModel(_RecordingProvider):
        def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
            reply = super().complete(system, user, cheap=cheap)
            return LLMResponse(reply.text, 1000, 200, "gpt-4o-mini-2024-07-18", 8.8)

    spans = _traced_run(monkeypatch, PricedModel(), usd_to_inr=88.0)
    generations = [span for span in spans if _attributes(span)["langfuse.observation.type"] == "generation"]

    assert {span["name"] for span in generations} >= {"llm.hypothesise", "llm.propagate"}
    attributes = _attributes(generations[0])
    assert attributes["langfuse.observation.model.name"] == "gpt-4o-mini-2024-07-18"
    usage = json.loads(attributes["langfuse.observation.usage_details"])
    assert usage == {"input": 1000, "output": 200, "total": 1200}
    assert json.loads(attributes["langfuse.observation.cost_details"]) == {"total": pytest.approx(0.1)}
    payload = json.dumps(spans)
    assert "langfuse.observation.input" not in payload and "output_schema" not in payload


def test_truncated_capture_sends_bounded_prompt_and_reply_text(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.agent.llm import OfflineProvider

    spans = _traced_run(
        monkeypatch, OfflineProvider(), langfuse_capture_content="truncated", langfuse_content_chars=300
    )
    generation = next(span for span in spans if span["name"] == "llm.hypothesise")
    captured = _attributes(generation)["langfuse.observation.input"]

    assert "output_schema" in captured
    assert len(captured) <= 300 + len("... [+00000000 chars]")


def test_live_tool_inputs_and_results_follow_capture_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.agent.llm import OfflineProvider

    spans = _traced_run(
        monkeypatch,
        OfflineProvider(),
        case_data_source="live",
        langfuse_capture_live_tool_data=True,
        langfuse_capture_content="none",
        langfuse_content_chars=300,
    )
    tool_spans = [span for span in spans if _attributes(span)["langfuse.observation.type"] == "tool"]

    assert tool_spans
    for span in tool_spans:
        attributes = _attributes(span)
        assert "langfuse.observation.input" in attributes
        assert "langfuse.observation.output" in attributes
        assert len(attributes["langfuse.observation.input"]) <= 300 + len("... [+00000000 chars]")
        assert len(attributes["langfuse.observation.output"]) <= 300 + len("... [+00000000 chars]")
    assert all(
        "langfuse.observation.input" not in _attributes(span)
        for span in spans
        if _attributes(span)["langfuse.observation.type"] == "generation"
    )

    no_content_spans = _traced_run(
        monkeypatch,
        OfflineProvider(),
        case_data_source="live",
        langfuse_capture_live_tool_data=False,
        langfuse_capture_content="full",
    )
    no_content_tools = [
        span for span in no_content_spans if _attributes(span)["langfuse.observation.type"] == "tool"
    ]
    assert no_content_tools
    assert all(
        "langfuse.observation.input" not in _attributes(span)
        and "langfuse.observation.output" not in _attributes(span)
        for span in no_content_tools
    )

    fixture_spans = _traced_run(
        monkeypatch,
        OfflineProvider(),
        case_data_source="fixtures",
        langfuse_capture_live_tool_data=True,
        langfuse_capture_content="full",
    )
    fixture_tools = [span for span in fixture_spans if _attributes(span)["langfuse.observation.type"] == "tool"]
    assert fixture_tools
    assert all(
        "langfuse.observation.input" not in _attributes(span)
        and "langfuse.observation.output" not in _attributes(span)
        for span in fixture_tools
    )


def test_a_crashing_investigation_still_sends_its_trace_marked_as_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class Outage(_RecordingProvider):
        def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
            if json.loads(user)["task"] == "hypothesise":
                raise RuntimeError("provider outage")
            return super().complete(system, user, cheap=cheap)

    spans = _traced_run(monkeypatch, Outage())
    root = next(span for span in spans if "parentSpanId" not in span)
    failed_call = next(span for span in spans if span["name"] == "llm.hypothesise")

    assert root["status"]["code"] == 2 and _attributes(root)["langfuse.observation.level"] == "ERROR"
    assert _attributes(failed_call)["langfuse.observation.status_message"] == "RuntimeError: provider outage"


def test_without_langfuse_settings_nothing_is_recorded_or_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    from nidan.agent import graph
    from nidan.agent.llm import OfflineProvider

    monkeypatch.setattr(graph, "settings", Settings(_env_file=None))
    monkeypatch.setattr(graph, "export_spans", lambda spans: pytest.fail("export must not run without settings"))
    case = load_fixture_suite()[0]
    state = graph.build_investigation_graph(case, provider=OfflineProvider()).invoke(
        {"case_id": case["case_id"], "observations": [], "tool_errors": [], "cost_inr": 0.0, "retry_fired": False,
         "repair_fired": False, "started_at": time.perf_counter()}
    )

    assert state["verdict"].answer


@pytest.mark.parametrize(
    "value",
    [1700000000, 1700000000000, 1700000000000000, 1700000000000000000, "1700000000000000000", "2023-11-14T22:13:20Z"],
)
def test_benchmark_timestamp_units_are_normalized(value: object) -> None:
    """Mixed original metric, trace and log clocks must refer to the same instant."""
    from nidan.data.rcaeval import _timestamp

    assert _timestamp(value).isoformat() == "2023-11-14T22:13:20+00:00"


@pytest.mark.parametrize("value", [float("inf"), float("nan"), "not-a-date"])
def test_benchmark_invalid_timestamps_fail(value: object) -> None:
    from nidan.data.rcaeval import _timestamp

    with pytest.raises(ValueError):
        _timestamp(value)


def test_original_benchmark_layout_and_parent_span_direction(tmp_path: Path) -> None:
    """Trace IDs scope span joins; a caller depends on its child service, never the reverse."""
    from nidan.data.rcaeval import load_rcaeval_suite

    directory = tmp_path / "RE2-OB" / "checkoutservice_cpu" / "1"
    directory.mkdir(parents=True)
    directory.joinpath("metrics.csv").write_text("time,frontend_cpu,checkoutservice_cpu\n1700000000,1,1\n")
    directory.joinpath("inject_time.txt").write_text("1700000000")
    directory.joinpath("logs.csv").write_text(
        "timestamp,container_name,message,level\n"
        "1700000000000000000,checkoutservice-abc12345-qwert,CPU saturation,error\n"
    )
    directory.joinpath("traces.csv").write_text(
        "traceID,spanID,parentSpanID,serviceName\n"
        "t1,p,,frontend\nt1,c,p,checkoutservice\nt1,x,missing,checkoutservice\n"
        "t2,p,,checkoutservice\nt2,c,p,frontend\n"
    )
    case = load_rcaeval_suite(tmp_path)[0]
    assert case["case_id"] == "RE2-OB_checkoutservice_cpu_1"
    assert case["edges"] == [
        {"caller": "checkoutservice", "callee": "frontend", "call_count": 1},
        {"caller": "frontend", "callee": "checkoutservice", "call_count": 1},
    ]
    assert case["logs"][0]["timestamp"] == "2023-11-14T22:13:20+00:00"
    assert case["logs"][0]["service"] == "checkoutservice"
    assert case["ground_truth"]["hard_links"]
    assert case["ground_truth"]["code_location"] is None
    assert case["provenance"]["identity_mode"] == "simulated_vendor_namespaces"
    assert case["provenance"]["injection_time"]


def test_benchmark_span_conflicts_are_not_silently_resolved(tmp_path: Path) -> None:
    from nidan.data.rcaeval import _read_edges

    tmp_path.joinpath("traces.csv").write_text(
        "traceID,spanID,parentSpanID,serviceName\nt,p,,frontend\nt,p,,checkout\n"
    )
    with pytest.raises(ValueError, match="conflicting"):
        _read_edges(tmp_path, ["frontend", "checkout"])


def test_benchmark_pods_ambiguous_prefixes_and_nonfinite_metrics() -> None:
    import pandas as pd

    from nidan.data.rcaeval import _to_long_metrics

    rows, services = _to_long_metrics(
        pd.DataFrame(
            {
                "time": [1700000000, 1700000060],
                "front-end-abc12345-qwert_cpu": [1, 2],
                "ts-a_container-cpu-usage-seconds-total": [1, 2],
                "ts-b_container-cpu-usage-seconds-total": [1, 2],
                "front_container-network-transmit-bytes-total": [1, 2],
                "ts_container-network-transmit-bytes-total": [1, 2],
                "host_node-network-transmit-bytes-total": [1, 2],
                "other_mem": [float("inf"), float("nan")],
            }
        )
    )
    assert {"front-end", "ts-a", "ts-b"} <= services
    assert all(row["service"] not in {"ts", "host"} for row in rows)
    assert sum(row["service"] == "front-end" for row in rows) == 4
    assert not any(row["service"] == "other" for row in rows)


def test_corpus_has_benchmark_procedures_and_truth_free_review_windows() -> None:
    from nidan.knowledge.store import _BENCHMARK_SERVICES, KnowledgeStore, build_corpus

    store = KnowledgeStore.for_case(load_fixture_suite()[0])
    docs = store.corpus()
    for services in _BENCHMARK_SERVICES.values():
        assert services
        for service in services:
            assert any(d.get("service") == service and d["fault_type"] == "cpu_saturation" for d in docs)
    history = [d for d in docs if d.get("document_type") == "change_history"]
    assert len(history) == 3
    assert all("No verified change events" in d["text"] for d in history)
    assert len(build_corpus(["a", "a"])) == 9
    assert all(d["fault_type"] and d["action_class"] for d in docs)


def test_runner_diagnostics_and_cache_provenance(tmp_path: Path) -> None:
    from nidan.agent.llm import OfflineProvider
    from nidan.eval.cache import ResultCache
    from nidan.eval.runner import run_ablation_arm

    cache = ResultCache(tmp_path)
    case = load_fixture_suite()[0]
    measured = run_ablation_arm([case], provider=OfflineProvider(), cache=cache, save=False)
    cached = run_ablation_arm([case], provider=OfflineProvider(), cache=cache, save=False)
    assert measured["analysis"]["measured_cases"] == 1
    assert measured["cases"][0]["diagnostics"]["raw_validation"] == {"blocked": False}
    assert measured["cases"][0]["diagnostics"]["confidence"] > 0
    assert measured["cases"][0]["diagnostics"]["stages"][-1]["stage"] == "finalize"
    assert cached["analysis"]["measured_cases"] == 0
    assert cached["analysis"]["cached_without_diagnostics"] == 1
    assert cached["analysis"]["precision_coverage"][0]["precision"] is None


def test_dataset_and_implementation_cache_identity_change_on_content() -> None:
    from nidan.eval.runner import _dataset_digest, _implementation_digest

    first = load_fixture_suite()[0]
    changed = {**first, "logs": [*first["logs"], {"message": "new evidence"}]}
    assert _dataset_digest([first]) != _dataset_digest([changed])
    assert _dataset_digest([first]) == _dataset_digest([load_fixture_suite()[0]])
    assert len(_implementation_digest()) == 64


def test_paid_usage_survives_failure_after_a_completed_call() -> None:
    from nidan.eval.runner import run_ablation_arm

    class BrokenAfterResponse:
        """One paid reply, then a provider outage: a genuine failure the case cannot degrade around."""

        name = "paid-failure-test"
        family = "rules"

        def __init__(self) -> None:
            self.calls = 0

        def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("provider outage")
            return LLMResponse('{"links": []}', 10, 5, self.name, 0.25)

    run = run_ablation_arm([load_fixture_suite()[0]], provider=BrokenAfterResponse(), save=False)
    assert run["metrics"]["mean_cost_inr"] > 0
    assert run["cases"][0]["diagnostics"]["failed"]
    assert run["cases"][0]["diagnostics"]["prompt_tokens"] > 0


def test_invalid_model_schema_degrades_and_still_reports_paid_usage() -> None:
    """A schema-invalid reply is an expected model failure: the case completes and the cost is kept."""
    from nidan.eval.runner import run_ablation_arm

    class InvalidSchema:
        name = "invalid-schema-test"
        family = "rules"

        def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
            return LLMResponse('{"hypotheses":[{"invalid":"schema"}]}', 10, 5, self.name, 0.25)

    run = run_ablation_arm([load_fixture_suite()[0]], provider=InvalidSchema(), save=False)
    diagnostics = run["cases"][0]["diagnostics"]
    assert run["metrics"]["mean_cost_inr"] > 0
    assert not diagnostics["failed"]
    assert any(error.startswith("hypothesise: hypotheses[0] rejected") for error in diagnostics["reasoning_errors"])
    assert "abstain" in run["cases"][0]["result"]["verdict"]["answer"].lower()


def test_reconciliation_keeps_evidence_collected_before_budget_failure() -> None:
    from nidan.agent.llm import OfflineProvider
    from nidan.agent.nodes import ReasoningNodes

    case = load_fixture_suite()[0]
    registry = ToolRegistry(build_fixture_tools(case), max_tool_calls=2)
    update = ReasoningNodes(OfflineProvider(), registry).reconcile({"observations": []})
    assert update["observations"]
    assert update["tool_errors"] and "budget" in update["tool_errors"][0]
    assert update["entity_map"]
    assert registry.call_count == 2


def test_retrieval_measurement_is_separate_from_diagnosis(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.eval import runner
    from nidan.knowledge.store import KnowledgeStore, build_corpus

    monkeypatch.setattr(runner, "KnowledgeStore", lambda: KnowledgeStore(build_corpus(["ledger"])))
    report = runner.run_retrieval_evaluation()
    assert report["run_type"] == "retrieval_evaluation"
    assert report["retrieval"]["count"] == 8
    assert report["corpus"]["documents"] == 9
    assert "oracle" in report["scope"]
    assert "precision_coverage" not in report


def test_decoy_plausibility_filters_are_monotone(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.knowledge import store as module

    counts = []
    for level in [0.0, 0.5, 1.0]:
        monkeypatch.setattr(module, "settings", Settings(_env_file=None, enable_decoys=True, decoy_plausibility=level))
        hits = module.KnowledgeStore().search("connection pool timeout", limit=2000)
        decoys = [d for d in hits if d.get("is_decoy")]
        assert all(d["plausibility"] <= level for d in decoys)
        counts.append(len(decoys))
    assert counts == [2, 4, 6]


def test_runner_rejects_conflicting_retrieval_and_case_input() -> None:
    from nidan.eval.runner import _main

    with pytest.raises(SystemExit):
        _main(["--name", "invalid", "--retrieval-only", "--case-directory", "."])


def test_benchmark_cli_loads_only_the_requested_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from nidan.eval import runner

    case = load_fixture_suite()[0]
    observed: dict[str, object] = {}

    def load(directory: Path) -> list[dict[str, object]]:
        observed["directory"] = directory
        return [case]

    monkeypatch.setattr(runner, "load_rcaeval_suite", load)
    monkeypatch.setattr(runner, "run_ablation_arm", lambda cases, save, name=None: {"run_id": "example", "metrics": {}})
    monkeypatch.setattr(runner, "save_run", lambda record: tmp_path / "example.json")
    runner._main(["--name", "subset", "--case-directory", str(tmp_path)])
    assert observed["directory"] == tmp_path


def test_benchmark_absent_root_label_does_not_create_an_agent_visible_entity(tmp_path: Path) -> None:
    from nidan.data.rcaeval import load_rcaeval_suite

    directory = tmp_path / "RE1-OB" / "hiddenroot_cpu" / "1"
    directory.mkdir(parents=True)
    directory.joinpath("metrics.csv").write_text("time,frontend_cpu\n1700000000,1\n")
    case = load_rcaeval_suite(tmp_path)[0]
    assert case["ground_truth"]["root_cause_service"] == "hiddenroot"
    assert case["services"] == ["frontend"]
    assert all(not key.startswith("hiddenroot/") for key in case["ground_truth"]["true_ids"])


def test_targeted_decoy_probes_record_retrieval_displacement(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.eval import runner
    from nidan.knowledge import store as module

    config = Settings(_env_file=None, enable_decoys=True, decoy_plausibility=1.0)
    monkeypatch.setattr(module, "settings", config)
    monkeypatch.setattr(runner, "settings", config)
    full_store = module.KnowledgeStore()
    selected = [d for d in full_store.corpus() if d.get("service") in {"ledger", "checkout"} or d.get("is_decoy")]
    monkeypatch.setattr(runner, "KnowledgeStore", lambda: module.KnowledgeStore(selected))
    report = runner.run_retrieval_evaluation()
    assert report["decoy_probes"]["count"] == 2
    assert all(q["decoy_at_1"] for q in report["decoy_probes"]["queries"])


def test_large_entity_catalogue_preserves_budget_for_search() -> None:
    import time

    from nidan.agent.graph import build_investigation_graph
    from nidan.agent.llm import OfflineProvider

    case = load_fixture_suite()[0]
    services = [*case["services"], *[f"other-{index}" for index in range(20)]]
    case = {**case, "services": services, "entities": EntityRegistry(services)}
    output = build_investigation_graph(case, provider=OfflineProvider()).invoke(
        {
            "case_id": case["case_id"],
            "observations": [],
            "tool_errors": [],
            "cost_inr": 0.0,
            "retry_fired": False,
            "repair_fired": False,
            "started_at": time.perf_counter(),
        }
    )
    assert len([o for o in output["observations"] if o.kind == "user_impact"]) == 3
    assert len([o for o in output["observations"] if o.kind == "metric"]) == 3
    assert any(o.kind == "knowledge" for o in output["observations"])
    assert not any("budget" in error for error in output["tool_errors"])


def test_fixture_tool_context_caps_keep_latest_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.access import tools as module

    monkeypatch.setattr(module, "settings", Settings(_env_file=None, live_result_limit=2))
    case = load_fixture_suite()[0]
    service = case["services"][0]
    case["logs"] = [
        {"service": service, "message": f"record {index}", "timestamp": f"2026-01-01T00:00:0{index}Z"}
        for index in range(5)
    ]
    tools = {tool.name: tool for tool in build_fixture_tools(case)}
    log = tools["search_logs"](service_id=case["entities"].identifier(service, "splunk"))[0]
    metric = tools["query_metric"](entity_id=case["entities"].identifier(service, "dynatrace"))[0]
    assert len(log.payload["records"]) == 2
    assert log.payload["records"][0]["timestamp"].endswith("03Z")
    assert len(metric.payload["samples"]) == 2
    assert "head 2" in log.query and "limit=2" in metric.query


def test_final_answer_cannot_bypass_verified_claims() -> None:
    from nidan.agent.graph import investigate_case
    from nidan.agent.llm import OfflineProvider

    class UncheckedAnswerProvider(OfflineProvider):
        def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
            response = super().complete(system, user, cheap=cheap)
            if json.loads(user)["task"] == "propagate":
                result = json.loads(response.text)
                result["answer"] = "Unobserved service imaginary caused 99999 incidents."
                return LLMResponse(json.dumps(result), 0, 0, "answer-guard-test", 0.0)
            return response

    verdict = investigate_case(load_fixture_suite()[0], provider=UncheckedAnswerProvider())
    assert "imaginary" not in verdict.answer and "99999" not in verdict.answer
    # The answer is a code-written ranking sentence followed by the verified claims, nothing else.
    verified_text = " ".join(claim.text for claim in verdict.claims if claim.verified)
    assert verdict.answer.endswith(verified_text)
    import re

    assert re.match(r"^[\w.-]+ is the leading candidate for the \w+ fault\. ", verdict.answer)
    assert verdict.claims and all(claim.evidence_ids for claim in verdict.claims)


@pytest.mark.parametrize("layout", ["original", "flat"])
def test_benchmark_dataset_filter_selects_archive_in_both_layouts(tmp_path: Path, layout: str) -> None:
    from nidan.data.rcaeval import load_rcaeval_suite

    for archive in ["RE2-OB", "RE2-SS"]:
        directory = (
            tmp_path / archive / "service_cpu" / "1"
            if layout == "original"
            else tmp_path / archive / f"{archive}_service_cpu_1"
        )
        directory.mkdir(parents=True)
        directory.joinpath("metrics.csv").write_text("time,service_cpu\n1700000000,1\n")
    selected = load_rcaeval_suite(tmp_path, dataset="re2-ob")
    assert len(selected) == 1 and selected[0]["dataset"] == "RE2-OB"
    assert len(load_rcaeval_suite(tmp_path)) == 2
    with pytest.raises(FileNotFoundError, match="no RCAEval metrics"):
        load_rcaeval_suite(tmp_path, dataset="missing")


def test_invalid_judge_response_retains_reported_cost_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.agent.llm import OfflineProvider
    from nidan.eval import runner

    class InvalidJudge:
        name = "judge-cost-test"
        family = "gpt"

        def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
            return LLMResponse("invalid JSON", 10, 5, self.name, 0.4)

    monkeypatch.setattr(runner, "settings", Settings(_env_file=None, judge_sample_rate=1.0))
    monkeypatch.setattr(runner, "build_judge_provider", lambda: InvalidJudge())
    run = runner.run_ablation_arm([load_fixture_suite()[0]], provider=OfflineProvider(), save=False)
    assert run["judge"]["total_cost_inr"] == 0.4
    assert run["judge"]["records"][0]["prompt_tokens"] == 10
    assert run["judge"]["records"][0]["completion_tokens"] == 5
    assert "error" in run["judge"]["records"][0]
    assert run["metrics"]["ac_at_1"] == 1.0


def test_blinded_knowledge_tools_hide_decoy_metadata_and_names(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.access import tools as tool_module
    from nidan.knowledge import store as module

    config = Settings(_env_file=None, enable_decoys=True)
    monkeypatch.setattr(module, 'settings', config)
    monkeypatch.setattr(tool_module, 'settings', config)
    store = module.KnowledgeStore()
    tool = next(t for t in build_fixture_tools(load_fixture_suite()[0], knowledge_store=store)
                if t.name == 'search_knowledge')
    results = tool(query='checkout CPU saturation worker release high CPU slow requests')
    assert results
    for observation in results:
        payload = observation.payload
        assert payload['id'].startswith('doc-')
        assert not {'is_decoy', 'plausibility'} & payload.keys()
        assert payload['source'] == 'knowledge_corpus'
        assert 'decoy' not in str(payload).lower()


def test_node_quotas_are_cumulative_across_retry_and_failed_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.access import registry as module

    original = Settings(_env_file=None)
    config = Settings(_env_file=None, node_tool_limits={**original.node_tool_limits, 'investigate': 1})
    monkeypatch.setattr(module, 'settings', config)
    tool = SimpleNamespace(name='search_logs', description='read', read_only=True)

    class Read:
        name = tool.name
        description = tool.description
        read_only = True

        def __call__(self, **kwargs: object) -> list[Observation]:
            raise ToolError('read failed')

    registry = module.ToolRegistry([Read()], max_tool_calls=30)
    registry.set_stage('investigate')
    with pytest.raises(ToolError, match='read failed'):
        registry.call('search_logs')
    registry.set_stage(None)
    registry.set_stage('investigate')
    with pytest.raises(ToolError, match='node tool budget exhausted'):
        registry.call('search_logs')
    assert registry.call_count == 1
    assert registry.audit_log[-1]['stage'] == 'investigate'


def test_plan_entries_are_bounded_even_when_every_entry_is_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.agent import nodes
    from nidan.agent.llm import OfflineProvider

    monkeypatch.setattr(nodes, 'settings', Settings(_env_file=None, max_plan_entries=2))
    node = nodes.ReasoningNodes(OfflineProvider(), ToolRegistry())
    observations, errors, failed = node._execute_plan({'calls': [{'tool': 'write'}] * 100})
    assert not observations
    assert len(failed) == 2
    assert len(errors) == 3
    assert 'max_plan_entries' in errors[-1]


def test_fixture_graph_reports_tool_quotas_and_explicit_candidate_ranking() -> None:
    from nidan.agent.graph import build_investigation_graph
    from nidan.agent.llm import OfflineProvider

    output = build_investigation_graph(load_fixture_suite()[0], provider=OfflineProvider()).invoke(
        {'observations': [], 'tool_errors': [], 'cost_inr': 0.0, 'started_at': __import__('time').perf_counter()}
    )
    assert output['tool_usage']
    assert all(row['node_used'] <= row['node_limit'] for row in output['tool_usage'] if row['calls'])
    assert 'leading candidate' in output['verdict'].answer


def _write_guide_case(directory: Path, service: str = 'checkout') -> None:
    directory.mkdir(parents=True)
    directory.joinpath('data.csv').write_text(
        f'time,{service}_cpu\n1700000000,1\n1700000060,1\n1700000120,1\n'
        '1700000180,9\n1700000240,9\n1700000300,9\n'
    )


def test_benchmark_manifest_freezes_hashes_and_keeps_repeats_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nidan.eval import runner

    config = Settings(_env_file=None, benchmark_partition='all')
    monkeypatch.setattr(runner, 'settings', config)
    _write_guide_case(tmp_path / 'RE1-OB' / 'checkout_cpu' / '1')
    _write_guide_case(tmp_path / 'RE1-OB' / 'checkout_cpu' / '2')
    manifest = runner._prepare_benchmark(tmp_path)
    assert len({row['partition'] for row in manifest['cases']}) == 1
    cases = runner._ManifestCases(tmp_path, manifest)
    assert len(cases) == 2
    assert cases[0]['ground_truth']['root_cause_indicator'] == ''
    assert cases[0]['provenance']['partition'] == manifest['cases'][0]['partition']
    (tmp_path / 'RE1-OB' / 'checkout_cpu' / '1' / 'data.csv').write_text('changed')
    with pytest.raises(ValueError, match='telemetry changed'):
        runner._ManifestCases(tmp_path, manifest)


def test_manifest_exposure_records_force_whole_group_into_development(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nidan.eval import runner

    monkeypatch.setattr(runner, 'settings', Settings(_env_file=None, benchmark_eval_fraction=.999999))
    _write_guide_case(tmp_path / 'RE1-OB' / 'checkout_cpu' / '1')
    _write_guide_case(tmp_path / 'RE1-OB' / 'checkout_cpu' / '2')
    exposure = tmp_path / 'prior.json'
    exposure.write_text(json.dumps({'cases': [{'case_id': 'RE1-OB_checkout_cpu_1'}]}))
    manifest = runner._prepare_benchmark(tmp_path, [exposure])
    assert all(row['partition'] == 'development' for row in manifest['cases'])
    assert all(row['previously_exposed_group'] for row in manifest['cases'])


def test_manifest_detects_tampering_and_protocol_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.eval import runner

    monkeypatch.setattr(runner, 'settings', Settings(_env_file=None))
    _write_guide_case(tmp_path / 'RE1-OB' / 'checkout_cpu' / '1')
    manifest = runner._prepare_benchmark(tmp_path)
    altered = {**manifest, 'cases': [{**manifest['cases'][0], 'case_id': 'changed'}]}
    with pytest.raises(ValueError, match='digest'):
        runner._ManifestCases(tmp_path, altered)
    monkeypatch.setattr(runner, 'settings', Settings(_env_file=None, benchmark_split_seed='changed'))
    with pytest.raises(ValueError, match='protocol'):
        runner._ManifestCases(tmp_path, manifest)


def test_manifest_loader_failure_is_a_recorded_case_not_a_lost_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nidan.agent.llm import OfflineProvider
    from nidan.eval import runner

    monkeypatch.setattr(runner, 'settings', Settings(_env_file=None, cache_enabled=False, judge_sample_rate=0))
    _write_guide_case(tmp_path / 'RE1-OB' / 'checkout_cpu' / '1')
    manifest = runner._prepare_benchmark(tmp_path)
    monkeypatch.setattr(runner, 'load_rcaeval_suite', lambda directory: (_ for _ in ()).throw(ValueError('bad input')))
    cases = runner._ManifestCases(tmp_path, manifest)
    run = runner.run_ablation_arm(cases, provider=OfflineProvider(), save=False)
    assert len(run['cases']) == 1
    assert run['analysis']['failed_cases'] == 1
    assert run['cases'][0]['signal_strength'] == 'unavailable'
    assert run['metrics']['ac_at_1'] == 0
    assert run['analysis']['metric_eligible_cases']['reconciliation_recall'] == 0
    assert 'reconciliation_recall' not in run['metrics']


def test_benchmark_viewer_lists_inventory_and_loads_only_selected_case(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from nidan.api import main

    calls = []
    monkeypatch.setattr(main, 'settings', Settings(_env_file=None, data_source='rcaeval'))
    monkeypatch.setattr(main, 'rcaeval_inventory', lambda: [('case-a', Path('/a')), ('case-b', Path('/b'))])
    monkeypatch.setattr(main, 'load_rcaeval_suite', lambda path: calls.append(path) or
                        [{**load_fixture_suite()[0], 'case_id': 'case-b'}])
    monkeypatch.setattr(main.Investigations, 'start', lambda self, case: {'case_id': case['case_id']})
    with TestClient(main.create_app()) as client:
        response = client.get('/cases')
        assert response.status_code == 200 and len(response.json()) == 2
        assert calls == []
        assert client.post('/investigate', json={'case_id': 'case-b'}).json() == {'case_id': 'case-b'}
        assert calls == [Path('/b')]


def test_public_review_has_ten_unique_primary_references_and_explicit_limits() -> None:
    from nidan.knowledge.store import public_postmortem_review

    review = public_postmortem_review()
    assert review['reference_count'] == len(review['references']) == 10
    assert len({row['url'] for row in review['references']}) == 10
    assert all(row['corpus_implication'] and row['url'].startswith('https://') for row in review['references'])
    assert review['remaining_limits']


def test_matrix_uses_isolated_settings_and_rejects_unmatched_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import argparse

    from nidan.eval import runner

    commands = []
    drift = False

    def execute(command: list[str], **kwargs: object) -> object:
        commands.append(command)
        name = command[-1]
        record = {'run_id': name, 'fingerprint': {'name': name}, 'dataset_digest':
                  'changed' if drift and len(commands) > 1 else 'same', 'implementation_digest': 'same',
                  'cases': [], 'metrics': {}, 'analysis': {}}
        path = tmp_path / f'{name}.json'
        path.write_text(json.dumps(record))
        return SimpleNamespace(returncode=0, stdout=json.dumps({'path': str(path)}))

    monkeypatch.setattr(runner.subprocess, 'run', execute)
    arguments = argparse.Namespace(name='matched', manifest=None, case_directory=None)
    result = runner._run_matrix(arguments)
    assert len(result['arms']) == len(commands) == 7
    assert all('NIDAN_CACHE_ENABLED=false' in command for command in commands)
    assert any('NIDAN_RECONCILE_MODE=naive' in command for command in commands)
    assert result['arms']['baseline']['path']
    assert 'N/A' in result['comparison_table_markdown']
    commands.clear()
    drift = True
    with pytest.raises(RuntimeError, match='comparison refused'):
        runner._run_matrix(arguments)


def test_manifest_rejects_path_escape_even_when_digest_matches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.eval import runner

    monkeypatch.setattr(runner, 'settings', Settings(_env_file=None))
    _write_guide_case(tmp_path / 'RE1-OB' / 'checkout_cpu' / '1')
    manifest = runner._prepare_benchmark(tmp_path)
    manifest['cases'][0]['directory'] = '../escape'
    manifest['manifest_digest'] = runner._content_digest({'protocol': manifest['protocol'], 'cases': manifest['cases']})
    with pytest.raises(ValueError, match='escaped'):
        runner._ManifestCases(tmp_path, manifest)


def test_decoy_exposure_counts_private_labels_after_execution() -> None:
    from nidan.eval.runner import _knowledge_exposure
    from nidan.knowledge.store import model_document
    from nidan.models import Claim

    document = model_document({'id': 'decoy-pool-postmortem', 'text': 'historical pool timeout'})
    observation = Observation(observation_id='observed-decoy', source='knowledge', kind='knowledge',
                              service='ledger', summary='historical pool timeout', payload=document)
    hypothesis = Hypothesis(statement='pool hypothesis', suspected_service='ledger', suspected_fault='connection_pool',
                            test='check metrics', supported_by=['observed-decoy'], confidence=.7)
    claim = Claim(text='pool hypothesis', evidence_ids=['observed-decoy'])
    report = _knowledge_exposure({'case_id': 'fixture'}, {'observations': [observation],
                                 'hypotheses': [hypothesis], 'draft_claims': [claim]})
    assert report['retrieved_decoy_documents'] == 1
    assert report['hypotheses_citing_decoys'] == report['claims_citing_decoys'] == 1
    assert 'is_decoy' not in observation.payload


def test_retrieval_query_uses_bounded_observed_terms_and_handles_null_level() -> None:
    from nidan.agent import graph

    logs = Observation(observation_id='log', kind='logs', source='splunk', service='ledger', summary='log',
                       payload={'records': [{'level': None, 'template': 'ordinary text'},
                                            {'level': 'ERROR', 'template': 'connection pool timeout'}]})
    anomalies = [Observation(observation_id=f'a-{index}', kind='anomaly', source='prometheus',
                             service=f'service{index}', summary='changed', payload={'metric': f'metric{index}'})
                 for index in range(100)]
    query = graph._retrieval_query([logs, *anomalies])
    assert 'connection pool timeout' in query and 'ordinary text' not in query
    assert 'metric99' not in query
    assert len(query) < 500


def test_retrieval_query_includes_error_templates_from_real_templated_logs() -> None:
    """Records come from template_logs(), which emits 'severity', never 'level'.

    The query previously read 'level', so error templates without a known fault
    signature never reached knowledge retrieval.
    """
    from nidan.agent import graph
    from nidan.signal.logs import template_logs

    records = template_logs([
        {'service': 'ledger', 'level': 'ERROR', 'message': 'GL posting rejected by ledger writer'},
        {'service': 'ledger', 'level': 'INFO', 'message': 'heartbeat ok'},
    ])
    assert all('level' not in record for record in records)
    logs = Observation(observation_id='log', kind='logs', source='splunk', service='ledger', summary='log',
                       payload={'records': records})

    query = graph._retrieval_query([logs])

    assert 'GL posting rejected by ledger writer' in query
    assert 'heartbeat' not in query


def test_viewer_explains_evaluation_limits_and_displays_node_budgets() -> None:
    source = Path('nidan/api/static/index.html').read_text()
    assert '57 development and 30 evaluation' in source
    assert 'Missing indicator and code labels' in source
    assert 'usage.node_used' in source and 'usage.node_limit' in source


def test_benchmark_inventory_reads_no_telemetry_and_deduplicates_modalities(tmp_path: Path,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.data import rcaeval

    directory = tmp_path / 'RE1-OB' / 'checkout_cpu' / '1'
    _write_guide_case(directory)
    directory.joinpath('metrics.json').write_text('{}')
    monkeypatch.setattr(rcaeval.pd, 'read_csv', lambda path: pytest.fail('inventory must not read CSV samples'))
    assert rcaeval.rcaeval_inventory(tmp_path) == [('RE1-OB_checkout_cpu_1', directory)]


def test_retrieval_preserves_completed_hits_when_a_later_probe_exhausts_quota(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.access import registry
    from nidan.agent import graph
    from nidan.agent.llm import OfflineProvider

    base = Settings(_env_file=None)
    config = Settings(_env_file=None, node_tool_limits={**base.node_tool_limits, 'retrieve': 1})
    monkeypatch.setattr(graph, 'settings', config)
    monkeypatch.setattr(registry, 'settings', config)
    case = load_fixture_suite()[4]
    updates = list(graph.build_investigation_graph(case, provider=OfflineProvider()).stream(
        {'observations': [], 'tool_errors': [], 'cost_inr': 0.0}, stream_mode='updates'))
    retrieved = next(event['retrieve'] for event in updates if 'retrieve' in event)
    assert retrieved['observations']
    assert any('budget exhausted' in error for error in retrieved['tool_errors'])
    assert retrieved['tool_usage'][0]['calls'] == 1


def test_actual_retrieval_probe_count_matches_stage_audit() -> None:
    from nidan.agent.llm import OfflineProvider
    from nidan.eval.runner import run_ablation_arm

    row = run_ablation_arm([load_fixture_suite()[4]], provider=OfflineProvider(), save=False)['cases'][0]
    diagnostics = row['diagnostics']
    stage = next(item for item in diagnostics['stages'] if item['stage'] == 'retrieve')
    assert diagnostics['initial_retrieval']['retrieval_calls'] == stage['tool_calls']
    assert stage['tool_calls'] > 1


# --- Phase 2: output schemas, compact prompts, structured ranking ---------------------------------


class _RecordingProvider:
    """Wrap the offline reasoner and keep every request, to inspect exactly what a model receives."""

    name = "recording"
    family = "rules"

    def __init__(self) -> None:
        from nidan.agent.llm import OfflineProvider

        self.offline = OfflineProvider()
        self.requests: list[dict[str, object]] = []

    def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
        self.requests.append(json.loads(user))
        return self.offline.complete(system, user, cheap=cheap)


def test_every_reasoning_request_states_its_output_schema() -> None:
    """A hosted model gets the reply shape in the request; the offline reasoner gets the same input."""
    from nidan.agent.nodes import _OUTPUT_SCHEMAS

    provider = _RecordingProvider()
    _graph_state(load_fixture_suite()[0], provider)

    tasks = {request["task"] for request in provider.requests}
    assert {"reconcile", "hypothesise", "investigate", "propagate", "remediate"} <= tasks
    for request in provider.requests:
        assert request["output_schema"] == _OUTPUT_SCHEMAS[request["task"]]


def test_remediation_schema_reveals_no_validator_rule() -> None:
    """Baseline rule 10: the allowed action classes and the validator's checks stay out of the prompt."""
    from nidan.agent.nodes import _OUTPUT_SCHEMAS
    from nidan.verify.validators import ACTION_CLASSES

    schema_text = json.dumps(_OUTPUT_SCHEMAS["remediate"]).lower()

    assert not any(action in schema_text for action in ACTION_CLASSES)
    for rule_word in ("grounding", "destructive", "diagnosed", "procedure_", "validator", "block"):
        assert rule_word not in schema_text


def _metric_observation(samples: int) -> Observation:
    rows = [{"timestamp": f"t{index}", "metric": metric, "value": float(index)}
            for index in range(samples) for metric in ("cpu", "mem")]
    return Observation(observation_id="m", kind="metric", source="dynatrace", service="unknown",
                       summary="samples", payload={"backend_id": "SERVICE-X", "samples": rows})


def test_compact_view_keeps_each_metrics_baseline_and_latest_points() -> None:
    from nidan.agent.nodes import _dump

    shown = _dump(_metric_observation(500))["payload"]["samples"]

    for metric in ("cpu", "mem"):
        points = [row for row in shown if row.get("metric") == metric and "value" in row]
        assert [row["timestamp"] for row in points] == ["t0", "t1", "t2", "t495", "t496", "t497", "t498", "t499"]
        assert {"metric": metric, "omitted_samples": 492} in shown


def test_compact_view_groups_repeated_log_lines_with_counts_signatures_first() -> None:
    from nidan.agent.nodes import _dump
    from nidan.signal.logs import template_logs

    raw = [{"service": "s", "level": "INFO", "message": f"heartbeat ok after {index} ms"} for index in range(900)]
    raw += [{"service": "s", "level": "ERROR", "message": "PoolAcquireTimeout: connection pool exhausted"}] * 40
    logs = Observation(observation_id="l", kind="logs", source="splunk", service="unknown", summary="logs",
                       payload={"backend_id": "app:x:prod", "records": template_logs(raw)})

    groups = _dump(logs)["payload"]["records"]

    assert len(groups) == 2
    assert groups[0]["fault_signature"] == "connection_pool" and groups[0]["count"] == 40
    assert groups[1]["count"] == 900


def test_compaction_shortens_prompts_but_never_the_evidence_in_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verification and scoring must keep checking claims against the full payload."""
    from nidan.agent import nodes

    observation = _metric_observation(500)
    compact = json.dumps(nodes._dump(observation))
    monkeypatch.setattr(nodes, "settings", Settings(_env_file=None, prompt_compact=False))
    full = json.dumps(nodes._dump(observation))

    assert len(compact) * 10 < len(full)
    assert len(observation.payload["samples"]) == 1000


def test_ranking_scores_a_model_that_phrases_claims_its_own_way() -> None:
    """AC@k must not depend on the model using one sentence pattern; the explicit ranking decides."""
    from nidan.eval.scoring import score_case
    from nidan.models import GroundTruth

    class PlainSpokenModel(_RecordingProvider):
        def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
            request = json.loads(user)
            response = super().complete(system, user, cheap=cheap)
            if request["task"] != "propagate":
                return response
            offline = json.loads(response.text)
            leading = offline["ranking"][0]["service"]
            ids = offline["claims"][0]["evidence_ids"]
            reply = {
                "answer": f"Most likely {leading}.",
                "ranking": [*offline["ranking"], {"service": "made-up-service", "fault": "unknown"}],
                "claims": [{"text": f"Evidence points at {leading} first.", "evidence_ids": ids}],
            }
            return LLMResponse(json.dumps(reply), 0, 0, "plain", 0.0)

    case = load_fixture_suite()[0]
    state = _graph_state(case, PlainSpokenModel())
    truth = GroundTruth.model_validate(case["ground_truth"])

    assert state["verdict"].answer.startswith(f"{truth.root_cause_service} is the leading candidate")
    assert score_case(state["verdict"], truth, state["observations"])["ac_at_1"] == 1.0
    assert any("does not name an observed service" in error for error in state["reasoning_errors"])
    assert "made-up-service" not in state["verdict"].answer


def test_ranked_service_without_a_verified_claim_is_not_published() -> None:
    """A candidate enters the published ranking only through a claim that passed verification."""
    from nidan.agent.graph import _grounded_ranking
    from nidan.models import Claim

    verified = [Claim(text="ledger pool waits rose sharply.", evidence_ids=["a"], verified=True)]
    ranking = [{"service": "checkout", "fault": "cpu_saturation"}, {"service": "ledger", "fault": "connection_pool"}]

    assert _grounded_ranking(ranking, verified) == [{"service": "ledger", "fault": "connection_pool"}]


def test_run_record_names_the_model_snapshots_that_answered() -> None:
    from nidan.agent.llm import OfflineProvider
    from nidan.eval.runner import run_ablation_arm

    record = run_ablation_arm(load_fixture_suite()[:1], provider=OfflineProvider(), save=False)

    assert record["models_used"] == ["offline-rules-v1"]
    assert record["cases"][0]["diagnostics"]["models"] == ["offline-rules-v1"]


def test_failed_model_calls_report_the_providers_own_message() -> None:
    from nidan.agent.llm import describe_error

    class BadRequestError(Exception):
        status_code = 400
        body = {"type": "error", "error": {"type": "invalid_request_error",
                                           "message": "Your credit balance is too low to access the Anthropic API."}}

    assert describe_error(BadRequestError("Error code: 400 - {...}")) == (
        "BadRequestError (HTTP 400): Your credit balance is too low to access the Anthropic API.")
    assert describe_error(ValueError("bad value")) == "ValueError: bad value"
    assert describe_error(RuntimeError()) == "RuntimeError"
    assert len(describe_error(ValueError("x" * 1000))) == 300

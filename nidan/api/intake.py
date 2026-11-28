"""Turn a free-text incident report into a live investigation target, with a user-friendly guardrail.

    "go and check cpu issue"       -> symptom CPU, any application -> scan the last 30 minutes of every
                                      application's CPU metrics -> investigate the strongest match
    "checkout is slow since 10 min"-> symptom latency, service checkoutservice (online-boutique), window 10 min
    "what's the weather today"     -> refused: not an incident description

The report only ROUTES the investigation: which application, which symptoms to look for, how far back. It is
never sent to the reasoning model, so a crafted message cannot steer the diagnosis, and the agent still
reasons from evidence alone. "Pulling CPU-related incidents" means finding CPU anomalies in the live
telemetry now, as an on-call engineer would, never looking anything up in the replay's private answer key.

Deterministic keyword rules (free, offline, predictable). Unusual wording may be refused; the message says
what a usable report looks like.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from nidan.knowledge.store import _BENCHMARK_SERVICES
from nidan.models import ToolError

APPLICATIONS = ("online-boutique", "sock-shop", "train-ticket")
_APP_CODES = {"OB": "online-boutique", "SS": "sock-shop", "TT": "train-ticket"}
_APP_WORDS = {
    "online-boutique": ("online-boutique", "online boutique", "boutique", "hipstershop"),
    "sock-shop": ("sock-shop", "sock shop", "sockshop"),
    "train-ticket": ("train-ticket", "train ticket", "trainticket"),
}
# Symptom -> (label, words in a report). Word stems match inside words (throttl -> throttling).
SYMPTOMS: dict[str, tuple[str, tuple[str, ...]]] = {
    "cpu": ("CPU", (r"\bcpu", r"processor", r"throttl", r"saturat", r"\bcompute\b")),
    "memory": ("Memory", (r"memory", r"\bmem\b", r"\boom", r"leak", r"\bheap", r"\bram\b")),
    "disk": ("Disk I/O", (r"\bdisk", r"storage", r"filesystem", r"\bi/?o\b", r"\biops\b", r"\bvolume")),
    "latency": ("Latency / slowness", (r"\bslow", r"latenc", r"delay", r"\blag", r"time ?out", r"timed? out",
                                       r"timing out",
                                       r"response time", r"sluggish", r"\bhang")),
    "network": ("Network / packet loss", (r"network", r"packet", r"\bdrop", r"\bloss\b", r"retransmi",
                                          r"connection reset", r"socket")),
    "errors": ("Errors / code faults", (r"\berror", r"exception", r"\bcrash", r"\b5\d\d\b", r"\b5xx\b", r"\bfail",
                                        r"\bbug", r"stack ?trace", r"null ?pointer", r"unavailable", r"\bdown\b",
                                        r"not (?:starting|responding|working)", r"outage", r"broken")),
    "traffic": ("Traffic", (r"traffic", r"\brequests?\b", r"throughput", r"\brps\b", r"\bload\b")),
}
_INCIDENT_WORDS = (r"\bincident", r"\bissue", r"\bproblem", r"\balert", r"\bdegrad", r"anomal", r"\bspike",
                   r"\bwrong\b", r"\bunhealthy", r"\bsymptom")
_ACTION_WORDS = (r"\brestart", r"\breboot", r"\bdelete", r"\bremove\b", r"\bscale\b", r"\bdeploy", r"\broll ?back",
                 r"\bkill\b", r"\bshut ?down", r"\bdrop (?:the )?(?:table|database)", r"\bmodify", r"\bupdate\b",
                 r"\bfix\b")
_WINDOW = re.compile(r"(?:last|past|since|for)\s+(\d{1,3})\s*(m|min|mins|minutes?|h|hrs?|hours?)\b")
MAX_CHARS = 500
EXAMPLES = ("check the CPU issue", "checkout is slow", "errors in sock-shop for the last 20 minutes",
            "memory keeps growing in train-ticket")
OUT_OF_CONTEXT = ("This request is out of context for Nidan and can't be processed. "
                  "Please reach out to technical support.")
VAGUE = ("Please say what is wrong (for example slow, errors, CPU or memory) and, if you know, which application. "
         f'For example: "{EXAMPLES[0]}" or "{EXAMPLES[1]}".')

# Subjects outside the monitored applications: other companies' products and outages, news and world events,
# personal devices, chit-chat. Refused unless the report also names one of our applications or services
# ("an AWS outage is slowing our checkout" is in context).
_EXTERNAL = re.compile(r"\b(?:" + "|".join((
    "microsoft", "google", "gmail", "youtube", "amazon", "aws", "azure", "facebook", "meta", "instagram", "whatsapp",
    "apple", "icloud", "iphone", "android", "crowdstrike", "cloudflare", "akamai", "fastly", "twitter", "netflix",
    "openai", "chatgpt", "slack", "zoom", "github", "gitlab", "oracle", "ibm", "salesforce", "okta", "windows",
    "outlook", "jio", "airtel", "vodafone", "paytm", "irctc", "sbi", "hdfc", "icici",
    "weather", "news", "poem", "story", "joke", "song", "recipe", "movie", "film", "cricket", "football", "match",
    "election", "politics?", "political", "government", "minister", "president", "army", "military", "war",
    "attacks?", "terror\\w*", "militants?", "bomb\\w*", "blast", "earthquake", "flood\\w*", "cyclone", "tsunami",
    "accident", "stocks?", "shares?", "bitcoin", "crypto\\w*", "celebrity", "sports?", "history",
    "laptop", "phone", "mobile", "computer", "pc", "printer", "wifi", "router", "keyboard",
)) + r")\b")
# Words a report about our systems uses, besides symptom, incident, action, application and service words.
_ORDINARY = frozenset("""
a an the and or but is are was were be been being am i we you it its it's this that these those there here of in on at
to for from with by about as into over under after before since during until my our your their me us them please pls
can could would should will shall may might must do does did done have has had not no any some all very too so just
now today tonight yesterday again still also up out off more most much many lot lots why what whats what's when where
which who how tell show give let know see look find get getting got gets keep keeps kept go going check checking
investigate analyse analyze analysis help need needs seems seem looks look looking feel feels felt started starting
start began ago last past minute minutes min mins m hour hours hr hrs h second seconds high higher low lower increase
increasing increased growing grows grow grew rising rose rise really suddenly constantly often sometimes frequent
frequently reported report reports says said saying someone everyone people user users customer customers client clients
team service services app apps application applications system systems server servers site website web page pages prod
production staging cluster clusters pod pods container containers node nodes host hosts api apis endpoint endpoints
backend database db queue cache request requests response responses call calls usage utilization resource resources
performance health metric metrics log logs trace traces alerts monitoring dashboard payment payments pay paying order
orders ordering cart carts login logging signup search ticket tickets booking bookings shop store catalogue catalog
product products shipping email ads recommendation recommendations currency auth authentication working works work
stuck unable cannot can't cant won't wont isn't doesn't don't anymore everything something anything nothing since
right same other another new old big small whole entire end between among across around through while because due
caused causing cause affecting affected affects impact impacted impacting everywhere anywhere somewhere each every few
several both either than then once twice already yet even only almost mostly totally completely intermittent
intermittently sporadic sporadically happen happened happening happens occur occurring occurred seeing seen noticed
notice observe observed hello hey thanks thank morning afternoon evening night week since until""".split())


def _out_of_context(lowered: str, ours: bool) -> bool:
    """True for a report about something other than the monitored applications.

    An external subject (another company, news, a device, chit-chat) or a vocabulary that is a third or more
    unfamiliar words ("Pulwama incident") is out of context, unless one of our applications or services is named.
    """
    if ours:
        return False
    if _EXTERNAL.search(lowered):
        return True
    remainder = lowered
    for pattern in [*(word for _, words in SYMPTOMS.values() for word in words), *_INCIDENT_WORDS, *_ACTION_WORDS]:
        remainder = re.sub(pattern + r"\w*", " ", remainder)  # drop recognised words, whole (throttl -> throttling)
    known = _ORDINARY | {part for words in _APP_WORDS.values() for word in words for part in re.split(r"[\s-]+", word)}
    known |= {part for service in _services() for part in re.split(r"-", service)}
    content = [word for word in re.findall(r"[a-z0-9']+", remainder) if len(word) > 1 and not word.isdigit()]
    unknown = [word for word in content if word not in known and word.strip("'") not in known]
    return bool(unknown) and len(unknown) * 3 >= len(content)


@dataclass
class Intake:
    """What a report asked for. accepted False carries a friendly message instead."""

    accepted: bool
    message: str = ""
    applications: list[str] = field(default_factory=list)
    services: list[str] = field(default_factory=list)
    symptoms: list[str] = field(default_factory=list)
    minutes: int = 30
    notes: list[str] = field(default_factory=list)

    def view(self) -> dict[str, Any]:
        return {"accepted": self.accepted, "message": self.message, "applications": self.applications,
                "services": self.services, "symptoms": self.symptoms,
                "symptom_labels": [SYMPTOMS[name][0] for name in self.symptoms], "minutes": self.minutes,
                "notes": self.notes}


def _services() -> dict[str, str]:
    """Known service -> its application, from the monitored applications' service lists."""
    return {service: _APP_CODES[code] for code, services in _BENCHMARK_SERVICES.items() for service in services}


# Service names that are also everyday words ("the user says...", "payment failed") are not taken as service names
# on their own: the report must name them unmistakably (e.g. "paymentservice", "ts-user-service").
_GENERIC = {"user", "users", "payment", "payments", "order", "orders", "shipping", "frontend", "front-end", "email",
            "cart", "carts", "catalogue", "queue", "session", "redis", "rabbitmq", "currency", "ad", "ads"}


def _mentioned_services(text: str) -> list[str]:
    """Services named in the report: by full name (checkoutservice, ts-auth-service), without the 'service'
    suffix when distinctive (checkout -> checkoutservice), or a train-ticket name as "<name> service"."""
    words = set(re.findall(r"[a-z0-9][a-z0-9-]*", text))
    found = []
    for service in _services():
        stem = service.removesuffix("service").removesuffix("-")
        core = service.removeprefix("ts-").removesuffix("-service")
        named = service in words and service not in _GENERIC
        by_stem = service.endswith("service") and not service.startswith("ts-") and len(stem) >= 5 \
            and stem in words and stem not in _GENERIC
        by_core = service.startswith("ts-") and (f"{core} service" in text or f"{core}-service" in text)
        if named or by_stem or by_core:
            found.append(service)
    return sorted(found)


def parse_report(text: str, *, default_minutes: int = 30) -> Intake:
    """Read a report; refuse it, kindly, when it does not describe an incident Nidan can investigate."""
    raw = (text or "").strip()
    example = f'For example: "{EXAMPLES[0]}" or "{EXAMPLES[1]}".'
    if len(raw) < 3:
        return Intake(False, "Please describe the incident in a few words. " + example)
    if len(raw) > MAX_CHARS:
        return Intake(False, f"Please keep the report under {MAX_CHARS} characters: what is wrong, and where.")
    lowered = raw.lower()
    symptoms = [name for name, (_, words) in SYMPTOMS.items() if any(re.search(word, lowered) for word in words)]
    applications = [app for app, words in _APP_WORDS.items() if any(word in lowered for word in words)]
    services = _mentioned_services(lowered)
    applications += [app for app in sorted({_services()[service] for service in services}) if app not in applications]
    incident = any(re.search(word, lowered) for word in _INCIDENT_WORDS)
    action = any(re.search(word, lowered) for word in _ACTION_WORDS)
    # 1. About something else entirely (another company, news, a device, chit-chat, unfamiliar subject)?
    if _out_of_context(lowered, ours=bool(applications)) or not (symptoms or applications or incident):
        return Intake(False, OUT_OF_CONTEXT)
    # 2. Only an incident word, no symptom and no application ("there is an issue"): ask for the what or where.
    if not (symptoms or applications):
        return Intake(False, VAGUE)
    # 3. Only asks for a change ("restart checkoutservice").
    if action and not (symptoms or incident):
        return Intake(False, "Nidan investigates and proposes remediation for human review; it never changes a "
                             "system. Describe the problem to investigate instead, e.g. \"checkoutservice is slow\".")
    minutes = default_minutes
    notes = []
    match = _WINDOW.search(lowered)
    if match:
        value = int(match[1]) * (60 if match[2].startswith("h") else 1)
        minutes = min(120, max(10, value))
        if minutes != value:
            notes.append(f"Time window limited to {minutes} minutes (Nidan looks back 10 to 120 minutes).")
    if action:
        notes.append("Nidan only investigates and proposes; it will not change anything.")
    if not symptoms:
        notes.append("No specific symptom named: every metric family is checked.")
    if not applications:
        notes.append("No application named: all monitored applications are checked.")
    return Intake(True, applications=applications or list(APPLICATIONS), services=services, symptoms=symptoms,
                  minutes=minutes, notes=notes)


def metric_category(metric: str) -> str:
    """The symptom a replayed metric family speaks to (its counter-rate suffix ignored)."""
    name = metric.split(":", 1)[0]
    if "cpu" in name:
        return "cpu"
    if "memory" in name or name == "mem":
        return "memory"
    if "_fs_" in name:
        return "disk"
    if "latency" in name:
        return "latency"
    if "network" in name or "sockets" in name:
        return "network"
    if "error" in name:
        return "errors"
    return "traffic"


def families_for(symptoms: Sequence[str], names: Sequence[str]) -> tuple[str, ...] | None:
    """The metric families that show the reported symptoms; None (all) when no symptom was named."""
    if not symptoms:
        return None
    return tuple(name for name in names if metric_category(name) in symptoms)


@dataclass
class Scanner:
    """Scan applications' recent telemetry for anomalies (and, for errors, failed spans) matching a report.

    detect(namespace, start, end, families) -> anomaly observations; error_spans(namespace, start, end) -> {service:
    failed spans}; replay_for(namespace, start, end) -> the agent-safe incident number of a replay playing then.
    """

    detect: Callable[[str, datetime, datetime, tuple[str, ...] | None], list[Any]]
    error_spans: Callable[[str, datetime, datetime], dict[str, int]] | None
    replay_for: Callable[[str, datetime, datetime], str | None]

    def scan(self, intake: Intake, *, now: datetime | None = None) -> list[dict[str, Any]]:
        """One candidate per application with matching signals, strongest first."""
        return self.scan_with_problems(intake, now=now)[0]

    def scan_with_problems(self, intake: Intake, *,
                           now: datetime | None = None) -> tuple[list[dict[str, Any]], list[str]]:
        """(candidates, problems): problems name each application whose telemetry could not be read, so a
        broken connection is not reported as a quiet system (INC-077 on the hosted app)."""
        end = now or datetime.now(UTC)
        start = end - timedelta(minutes=intake.minutes)
        with ThreadPoolExecutor(max_workers=len(intake.applications) or 1, thread_name_prefix="intake") as pool:
            results = list(pool.map(lambda app: self._one(app, intake, start, end), intake.applications))
        candidates = [item for item in results if item["signals"]]
        problems = [f"{item['namespace']}: {item['note']}" for item in results if item["note"]]
        return sorted(candidates, key=lambda item: -item["strength"]), problems

    def _one(self, namespace: str, intake: Intake, start: datetime, end: datetime) -> dict[str, Any]:
        from nidan.access.live_tools import live_metric_names

        signals: list[dict[str, Any]] = []
        note = ""
        families = families_for(intake.symptoms, live_metric_names())
        if families is None or families:
            try:
                for item in self.detect(namespace, start, end, families):
                    payload = item.payload
                    signals.append({"kind": "metric", "service": item.service, "metric": payload["metric"],
                                    "category": metric_category(payload["metric"]), "onset": payload["onset"],
                                    "z_score": round(float(payload["z_score"]), 1),
                                    "direction": payload["direction"]})
            except ToolError as exc:
                note = f"metrics: {exc}"
        if (not intake.symptoms or "errors" in intake.symptoms) and self.error_spans is not None:
            try:
                for service, count in self.error_spans(namespace, start, end).items():
                    signals.append({"kind": "failed_spans", "service": service, "category": "errors",
                                    "count": count, "z_score": None})
            except ToolError as exc:
                note = (note + "; " if note else "") + f"traces: {exc}"
        if intake.services:  # named services first
            signals.sort(key=lambda signal: signal["service"] not in intake.services)
        strength = max([abs(signal["z_score"]) for signal in signals if signal["z_score"] is not None]
                       + [math.log10(1 + signal["count"]) * 10 for signal in signals if signal.get("count")]
                       + [0.0])
        top = sorted(signals, key=lambda signal: -(abs(signal["z_score"]) if signal["z_score"] is not None
                                                   else math.log10(1 + signal.get("count", 0)) * 10))
        return {"namespace": namespace, "window_start": start.isoformat(), "window_end": end.isoformat(),
                "minutes": intake.minutes, "strength": round(strength, 1), "signals": top[:8],
                "signal_count": len(signals), "replay": self.replay_for(namespace, start, end), "note": note,
                "summary": summarise(top)}


def summarise(signals: Sequence[Mapping[str, Any]]) -> str:
    """One line for the page, e.g. 'CPU on checkoutservice (z 25.7); failed spans: frontendservice x1740'."""
    parts = []
    for signal in signals[:3]:
        if signal["kind"] == "failed_spans":
            parts.append(f"failed spans on {signal['service']} ×{signal['count']}")
        else:
            label = SYMPTOMS[signal["category"]][0]
            # A rise from a flat (often zero) baseline has an astronomically large z: say what it means instead.
            strength = f"z {signal['z_score']}" if abs(signal["z_score"]) < 1e6 else "from a flat baseline"
            parts.append(f"{label} on {signal['service']} ({strength})")
    return "; ".join(parts)

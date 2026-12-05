# ROS 2 Deep Research Integration — Design & Implementation Plan

**Status:** Implemented. See the phase checklist in §13 for the completed work.
**Scope:** cross-repo. Changes span:
- `~/dev/deep_research` — the research agent and the new ROS 2 node.
- `~/ros2_ws/src/pyride` — PyRIDE custom actions, intention routing, generic notification manager + channel adapters, Discord workflow.
- `~/ros2_ws/src/pyride_common_msgs` — used as-is; no message changes are required.

**Goal:** Let a PyRIDE workflow (initially the Discord bot, later any workflow) ask the
deep research agent to research a question over ROS 2, receive a quick answer inline,
or receive an immediate “research in progress” acknowledgement for a long run and a
later completion notification containing a link to the archived report.

---

## 1. Executive summary

The design has five moving parts:

1. **A ROS 2 deep-research node** that subscribes to `/pyride/node_message`
   (`NodeMessage`) and publishes to `/pyride/node_status` (`NodeStatus`). It runs the
   async research agent on a background asyncio loop, uses a thread-safe outbound queue
   drained by a ROS timer to publish status messages, and never blocks the executor.
2. **A small, versioned JSON protocol** carried inside `NodeMessage.command` and
   `NodeStatus.status_text`. A `request_id` correlates request, progress, completion,
   failure, and cancellation. The protocol distinguishes **quick** (inline result) from
   **sophisticated** (long-running, archived, link-only) research.
3. **A persistence policy in the agent**: quick research runs with `persist=False` and
   returns the answer; deep/academic/applied/url_source research keeps today’s archival
   behaviour.
4. **PyRIDE custom actions**:
   - `resolve_intention` — generic LLM intention resolver (name + description + action +
     parameters), reusable by any workflow.
   - `dispatch_intention` — generic action dispatcher for a resolved intention.
   - `research_request` — the PyRIDE-side ROS 2 client. It publishes a research request,
     waits for acknowledgement or quick completion, stores results in the KB, and
     completes.
   - A global `AsyncNotificationManager` owned by `Mind` that survives Discord
     session eviction and dispatches completion notifications through pluggable
     channel adapters (Discord DM, speech, webhook, log, …). It is not research-specific:
     any long-running service can emit the same generic notification envelope.
5. **Discord workflow changes** in `discord_bot.json`: user message → intention
   resolution → research branch → `research_request` → quick answer or “in progress”
   acknowledgement, with a later channel notification for long runs (Discord DM by
   default; the manager can also deliver via speech, webhook, or log).

The recommended first cut is deliberately small: one research intent, one ROS 2 node,
one request custom, and one generic notification manager with a Discord DM adapter plus
a log fallback. The intention registry and channel adapters are designed so more intents,
more workflows, and more channels can be added without changing the manager.

---

## 2. Current-state facts that constrain the design

| Fact | Consequence |
|---|---|
| `NodeMessage` has only `header`, `node_id`, `priority`, `command` | Correlation must live inside the JSON `command` payload (`request_id`). |
| `NodeStatus` has only `header`, `node_id`, `for_console`, `priority`, `status_text` | Responses must be JSON inside `status_text`; set `for_console=False`. |
| `PyRIDE.sendMessageToNode(node, message, priority)` publishes `NodeMessage` with `node_id=node` and `command=message` | A PyRIDE custom can send a request without importing `rclpy`. |
| PyRIDE’s `NodeStatus` callback delivers a dict `{node, timestamp, priority, message}` | A custom can filter by `node` and parse `message`. |
| `NodeStatusUpdateManager` routes to listeners registered with `interests=[node_id]` | `research_request` can register for `["deep_research"]` only; the generic notifier registers with `interests=None`. |
| `nodemsg_manager._process_message` already special-cases `node_id="discord_messenger"` for signed guard OTPs and calls `DiscordMessenger` directly | The generic notification layer should share delivery/dedupe/channel adapters with this path; keep its HMAC/trusted-source gate. |
| Custom `run()` must not block; completion is later via `succeeded()`/`failed()` | `research_request` must register interest, publish, and return. |
| A custom that stays open blocks workflow progression | For long research, complete after the acknowledgement and rely on the global async notification manager. |
| Discord sessions are per-user and evicted after 10 minutes idle | A completion notification must not depend on the user’s session still existing. |
| `ActivityManager.send_message()` sends to `CURRENT_TURN_CONTEXT` and chunks at 1800 chars | Quick answers can be sent via the normal `text` action; deep completion uses a DM. |
| The agent’s `run_research()` currently archives every path when `pdl.enabled` | Add an explicit `persist` parameter and pass `persist=False` for quick. |
| The web UI report route is `#/report/<run_id>` | The completion link can be built from a configurable base URL plus `run_id`. |
| `pyride` CMake installs the entire `scripts/` directory | New custom files and `intentions.json` are installed automatically; no CMake edit is needed unless a new executable is added. |

---

## 3. Goals and non-goals

### Goals

- Deep research can be invoked from a PyRIDE workflow over ROS 2.
- Quick research returns the actual answer and does **not** archive a report.
- Sophisticated research keeps today’s archival behaviour, acknowledges immediately,
  and later notifies the user with a **link**, not the full report.
- Long research survives Discord session eviction and still notifies the user.
- Intention routing is a generic PyRIDE custom usable by non-Discord workflows.
- The protocol is explicit, versioned, idempotent, and testable without ROS 2 in the
  unit-test layer.

### Non-goals (first implementation)

- Multi-user report sharing/SSO integration for the completion link. The first cut
  assumes a single-user library or a trusted LAN; see §15.
- A full distributed job queue. The node keeps jobs in memory; deep research already
  writes per-iteration checkpoints, which can be used for future resume.
- Streaming the full report through `NodeStatus`. Deep completion carries a short
  summary and a link.
- A new PyRIDE built-in action. Everything is a custom action plus workflow JSON.
- Changing `pyride_common_msgs` message definitions.

---

## 4. Target architecture

```text
Discord user
   │ message
   ▼
PyRIDE Discord session (per-user ActivityManager)
   │ workflow_interaction userdata
   ▼
agent_input behaviour
   │ query_knowledgebase → USER_MESSAGE
   ▼
resolve_intention  (generic LLM custom)
   │ INTENT_NAME, INTENT_ARGS, bound RESEARCH_QUERY/RESEARCH_MODE
   ▼
compare / dispatch_intention
   ├── chat intent  ───────────────► existing invoke_llm path
   └── research intent
          ▼
   research_request custom
          │ PyRIDE.sendMessageToNode("deep_research", JSON, priority)
          ▼
   /pyride/node_message  (NodeMessage)
          ▼
   deep_research ROS 2 node
          │ pre-classify / run agent in background asyncio loop
          ├── quick      → /pyride/node_status research.completed (answer)
          └── sophisticated
                 ├── accepted immediately
                 ├── progress (optional)
                 └── completed later (summary + report_url)
          ▼
   /pyride/node_status (NodeStatus)
          ├── research_request custom (quick result / ack)
          └── global AsyncNotificationManager
                 ├── DiscordDMChannel
                 ├── SpeechChannel
                 ├── WebhookChannel
                 └── LogChannel (fallback)
```

Two independent notification paths exist for good reason:

- **Quick** is handled inside the `research_request` custom because the answer arrives in
  seconds and the workflow can send it.
- **Sophisticated** is handled by a global `AsyncNotificationManager` because the Discord
  session may be gone by the time the report is ready. The service includes a generic
  `notify` target in the completion payload; the manager selects a channel adapter
  (`discord_dm`, `speech`, `webhook`, `log`, …) and delivers the notification. This is
  deliberately not research-specific: any future long-running service can use the same
  envelope.

The existing signed guard path fits the same delivery layer:

```text
guard → NodeStatus(discord_messenger, signed auth.otp)
      → SignedEnvelopeVerifier (HMAC/expiry/dedupe)
      → AsyncNotificationManager.dispatch(channel="discord_dm", ...)
```

See §8.5 for the security-preserving consolidation.

---

## 5. ROS 2 JSON protocol

### 5.1 Transport mapping

| Field | Request (`NodeMessage`) | Response (`NodeStatus`) |
|---|---|---|
| `node_id` | target node id: `"deep_research"` | source node id: `"deep_research"` |
| `priority` | request priority (default `1`) | echo request priority, or `1` |
| `command` / `status_text` | JSON envelope | JSON envelope |
| `for_console` | n/a | **must be `False`** |
| `header.stamp` | sender’s clock | responder’s clock |

The node ignores messages whose `node_id` does not equal its configured node id.
The PyRIDE custom filters responses with `interests=["deep_research"]` and checks
`data["node"] == "deep_research"`.

### 5.2 Common envelope

Every payload carries:

```json
{
  "v": 1,
  "request_id": "<stable id, uuid4 hex>",
  "type": "<message type>",
  "state": "<optional state>",
  "sent_at": "<ISO-8601 UTC, optional>"
}
```

`request_id` is the idempotency and correlation key. If a request omits it, the node
generates one and echoes it. Duplicate requests with the same `request_id` return the
last known status rather than starting a second job.

### 5.3 Request: `research.request`

```json
{
  "v": 1,
  "request_id": "r-7f3a9c1d2e4b",
  "type": "research.request",
  "source_node": "pyride",
  "query": "Survey recent advances in RLHF",
  "mode": "auto",
  "options": {
    "persist": null,
    "max_iterations": null,
    "max_papers": null,
    "language": "en"
  },
  "client": {
    "node_id": "pyride",
    "session_id": "CURRENT_SESSION_ID",
    "user_id": "USER_ID",
    "user_name": "USER_NAME"
  },
  "notify": {
    "channel": "discord_dm",
    "target": {"user": "USER_NAME"},
    "on_complete": true,
    "on_failure": true
  },
  "deadline_s": 0
}
```

- `mode`: `auto` | `quick` | `deep` | `academic` | `applied` | `url_source`.
- `options`: reserved protocol field. The node does not map `options.persist`,
  `max_iterations`, `max_papers`, or `language` to agent overrides. Persistence is
  selected by the resolved mode and `integration.ros2.persist_paths`; `quick` is
  always non-persistent.
- `notify` is echoed on sophisticated completion/failure. PyRIDE's manager only
  delivers it when the initiating workflow registered a matching
  `expect(request_id, notify)`; the stored spec, not the echoed payload, selects
  channel/target. Quick results carry no notification block.
- `deadline_s` is reserved. Quick work is bounded by the node's `quick_timeout_s`;
  sophisticated work uses `job_timeout_s` (`0` = no hard deadline).

### 5.4 Request: `research.cancel`

```json
{"v":1, "request_id":"r-7f3a9c1d2e4b", "type":"research.cancel"}
```

Cancels the matching job. The node publishes `research.cancelled`. Cancellation is
best-effort: the agent’s blocking `asyncio.to_thread` work may finish in the background.

### 5.5 Request: `research.status`

```json
{"v":1, "request_id":"r-7f3a9c1d2e4b", "type":"research.status"}
```

Returns the current status for that request (`accepted`, `running`, `done`, `failed`,
`cancelled`, or `unknown`).

### 5.6 Response: `research.accepted`

Sent immediately for **sophisticated** research after the node has decided the path
(quick, deep, academic, applied, url_source).

```json
{
  "v": 1,
  "request_id": "r-7f3a9c1d2e4b",
  "type": "research.accepted",
  "state": "accepted",
  "mode": "deep",
  "long_running": true,
  "research_id": "a1b2c3d4e5f6",
  "message": "I've started a deep research run on your question. It can take a while; I'll send you a link to the finished report when it's ready.",
  "eta_s": null
}
```

- `long_running=true` tells `research_request` to store the acknowledgement and complete
  immediately (do not hold the workflow open for hours).
- `research_id` is the agent’s `run_id`; it is the stable key for the report link.
- For a queued request, use the same type with `state="queued"` and a queued message;
  `long_running=true` still tells the custom to complete after storing the ack.

### 5.6.1 Response: `research.rejected`

Sent when the node cannot accept the request (queue full, per-user cap, invalid query,
unsupported mode). The custom treats it as a failure.

```json
{
  "v": 1,
  "request_id": "r-7f3a9c1d2e4b",
  "type": "research.rejected",
  "state": "busy",
  "error_code": "BUSY",
  "error": "research queue is full; retry in a moment",
  "retryable": true
}
```

### 5.7 Response: `research.progress`

Optional; emitted on phase changes, throttled to at most one every
`progress_interval_s` (default `0` = disabled for Discord, but still useful for logs).

```json
{
  "v": 1,
  "request_id": "r-7f3a9c1d2e4b",
  "type": "research.progress",
  "state": "running",
  "phase": "deep.critic",
  "detail": "critic review, iteration 2",
  "progress": 0.6
}
```

Progress messages must not complete the `research_request` custom and must not generate
Discord messages unless explicitly configured.

### 5.8 Response: `research.completed` — quick

```json
{
  "v": 1,
  "request_id": "r-7f3a9c1d2e4b",
  "type": "research.completed",
  "state": "done",
  "mode": "quick",
  "long_running": false,
  "persisted": false,
  "path": "quick",
  "title": "Recent RLHF advances",
  "answer_markdown": "<full quick answer markdown>",
  "citations": [
    {"url": "https://...", "title": "...", "confidence_score": 0.8}
  ]
}
```

`answer_markdown` is the actual result. The PyRIDE custom stores it in
`RESEARCH_RESULT`; the workflow sends it with `["text", "RESEARCH_RESULT"]`. The node
caps this field (suggested 32 KiB) and logs a warning if truncation occurs. PyRIDE’s
`send_message` already chunks long text at 1800 characters.

### 5.9 Response: `research.completed` — sophisticated

```json
{
  "v": 1,
  "request_id": "r-7f3a9c1d2e4b",
  "type": "research.completed",
  "state": "done",
  "mode": "deep",
  "long_running": true,
  "persisted": true,
  "path": "deep",
  "research_id": "a1b2c3d4e5f6",
  "title": "Recent advances in RLHF safety",
  "summary": "<short abstract, <= 2 KiB>",
  "report_url": "http://jetpack2:8080/research/#/report/a1b2c3d4e5f6",
  "citations_count": 12,
  "word_count": 5200,
  "notify": {
    "channel": "discord_dm",
    "target": {"user": "alison"},
    "on_complete": true,
    "on_failure": true
  },
  "notification": {
    "service": "research",
    "id": "a1b2c3d4e5f6",
    "status": "done",
    "title": "Recent advances in RLHF safety",
    "summary": "<short abstract, <= 2 KiB>",
    "link": "http://jetpack2:8080/research/#/report/a1b2c3d4e5f6"
  }
}
```

No full markdown is included. The result is already archived in the personal library;
the link is the delivery mechanism. The `notification` block is generic and reusable by
any long-running service; the research-specific fields (`title`, `summary`, `report_url`,
`research_id`) are convenience aliases for the `research_request` custom. If archival
failed, `persisted=false` and the node should include a truncated fallback
(`answer_markdown` capped at 4 KiB) plus a warning so the user is not left with nothing.

### 5.10 Response: `research.failed`

```json
{
  "v": 1,
  "request_id": "r-7f3a9c1d2e4b",
  "type": "research.failed",
  "state": "error",
  "error_code": "LLM_UNAVAILABLE",
  "error": "classifier LLM call failed; no research path could be selected",
  "retryable": true,
  "notify": {"channel": "discord_dm", "target": {"user": "alison"}, "on_failure": true},
  "notification": {
    "service": "research",
    "id": "a1b2c3d4e5f6",
    "status": "failed",
    "title": "Research failed",
    "summary": "classifier LLM call failed"
  }
}
```

### 5.11 Response: `research.cancelled`

```json
{
  "v": 1,
  "request_id": "r-7f3a9c1d2e4b",
  "type": "research.cancelled",
  "state": "cancelled",
  "reason": "cancelled by client",
  "notify": {"channel": "discord_dm", "target": {"user": "alison"}, "on_cancel": true},
  "notification": {
    "service": "research",
    "id": "a1b2c3d4e5f6",
    "status": "cancelled",
    "title": "Research cancelled"
  }
}
```

### 5.12 State machine

```text
research.request
   ├─ rejected/busy      → research.rejected
   ├─ quick/unclear      → research.completed (inline, persisted=false)
   └─ sophisticated      → research.accepted (or accepted with state="queued")
                              ├─ research.progress*
                              ├─ research.completed (summary + link)
                              ├─ research.failed
                              └─ research.cancelled
research.cancel → research.cancelled
research.status → research.status (snapshot)
```

### 5.13 Generic long-running notification contract

The notification layer must not be research-specific. Any service (research, media
generation, long automation, …) can request a completion notification by including the
same two blocks in its terminal status:

```json
{
  "notify": {
    "channel": "discord_dm",
    "target": {"user": "alison"},
    "on_complete": true,
    "on_failure": true,
    "on_cancel": false
  },
  "notification": {
    "service": "research",
    "id": "a1b2c3d4e5f6",
    "status": "done",
    "title": "Recent advances in RLHF safety",
    "summary": "<short abstract>",
    "link": "http://jetpack2:8080/research/#/report/a1b2c3d4e5f6"
  }
}
```

Rules:

- `notify.channel` names a registered PyRIDE channel adapter (`discord_dm`, `speech`,
  `webhook`, `log`, …); `notify.target` is channel-specific.
- `notification` is the structured payload the adapter renders; `notification.service`
  is free-form (`"research"`, `"media"`, …).
- The manager is **type-agnostic**: it looks for `notify` + `notification` in any
  terminal status. Service-specific types (`research.completed`, `media.completed`) and a
  shared `job.completed` type are all acceptable.
- The service echoes the request’s `notify` block into its terminal status; it does not
  need to know which channel adapters exist.
- A direct notification (e.g. the guard’s signed `auth.otp`) can call the same
  `AsyncNotificationManager.dispatch()` after its own verification, bypassing the
  generic NodeStatus parse.
- Non-Discord examples:
  ```json
  "notify": {"channel": "speech", "target": {}, "on_complete": true}
  ```
  ```json
  "notify": {"channel": "webhook", "target": {"url": "https://example.com/hook"}, "on_complete": true}
  ```
  The service payload is unchanged; only the channel adapter changes.

---

## 6. Deep research ROS 2 node

### 6.1 Package location and naming

Recommended: add a small ament_python package under the ROS 2 workspace:

```text
~/ros2_ws/src/deep_research_ros/
├── package.xml
├── setup.py
├── setup.cfg
├── deep_research_ros/
│   ├── __init__.py
│   ├── protocol.py        # envelopes, validation, serialization
│   ├── job_manager.py     # async job manager, pre-classification, persistence
│   ├── progress.py        # ProgressReporter → outbound status events
│   └── node.py            # rclpy node, subscription, timer, lifecycle
├── launch/
│   └── deep_research.launch.py
└── test/
    ├── test_protocol.py
    └── test_job_manager.py
```

The executable is `deep_research_node`; the node name is `deep_research`; the
`NodeMessage` target id is `deep_research`.

Why a separate package instead of putting the node inside `pyride`:
- `deep_research` is a standalone Python project with its own venv and dependencies.
- PyRIDE is a C++/ament_cmake package; mixing a Python research service into its build
  would couple unrelated deployments.
- A separate package can be launched independently and tested with `rclpy`.

The ROS Python environment must contain both `rclpy` and `deep_research`. Two supported
deployment shapes:

1. **Dedicated ROS venv** (`~/ros2_ws/.venv-ros`) with ROS 2 Python packages available
   and `deep_research` installed editable:
   `uv pip install --python ~/ros2_ws/.venv-ros/bin/python -e ~/dev/deep_research`.
2. **System ROS Python** with `deep_research` installed into it (or on `PYTHONPATH`).
   Less isolated but simpler on a robot.

Document the chosen shape in the launch file and deployment README.

### 6.2 Node parameters

```python
node_id: str = "deep_research"
config_path: str = "config.yaml"          # absolute path in production
public_base_url: str = "http://127.0.0.1:8080"
report_url_template: str = "{base}/#/report/{run_id}"
max_concurrent_jobs: int = 2
max_jobs_per_user: int = 1
max_queue: int = 32
quick_timeout_s: int = 180
job_timeout_s: int = 0                    # 0 = no hard deadline
progress_interval_s: int = 0              # 0 = no progress messages
request_ttl_s: int = 3600
auto_mode: bool = true
persist_paths: list[str] = ["deep", "academic", "applied", "url_source"]
```

`public_base_url` and `report_url_template` are deployment-specific. Do not hardcode a
hostname in Python.

### 6.3 Threading model

`rclpy` publishing is not thread-safe. Use the pattern already proven in
`pyride_dev_console`:

```text
ROS executor thread
  ├── NodeMessage callback: parse + enqueue request into asyncio loop
  ├── ROS timer (50 ms): drain outbound queue → build NodeStatus → publish
  └── shutdown

Background asyncio thread
  ├── ResearchJobManager.submit()
  ├── run_research(...) with a ProgressReporter that enqueues status events
  └── completion/failure → enqueue status event
```

The callback never runs research and never blocks. The background loop never touches
`rclpy` directly; it only puts JSON events on a `queue.Queue`. The ROS timer owns all
publishing.

### 6.4 Job manager

`ResearchJobManager` (async) owns:

- `jobs: dict[request_id, ResearchJob]`
- `queue: asyncio.Queue` with a bounded size
- `running_by_user: dict[user_key, int]`
- `status_cache: OrderedDict[request_id, last_status]` with TTL

`submit(request)`:

1. Validate envelope and query (non-empty, max length e.g. 4000 chars).
2. If `request_id` is already known and terminal, republish the cached status.
3. If the queue is full or the user is at `max_jobs_per_user`, publish
   `research.rejected` with `retryable=true` (or queue with a `research.queued` status).
4. Resolve the mode:
   - explicit `mode` wins;
   - `auto` + URL in query → `url_source`;
   - `auto` → run `classify_query()` with a timeout; on failure default to `deep`
     (safer for an unknown research request).
5. For **quick**: no accepted message; run `run_research` with
   `path_override="quick"` and `persist=False`; publish `research.completed` with the
   inline answer. For **unclear**, do not run the agent: publish a `research.completed`
   with `path="unclear"`, the classifier’s clarifying questions rendered as markdown,
   and `persisted=false` (no library record).
6. For **sophisticated**: generate `run_id`, publish `research.accepted` immediately,
   then run `run_research` with `path_override=mode`,
   `persist=mode in persist_paths`, `run_id=run_id`, and a progress reporter;
   publish `research.completed` with summary + link.
7. On exception: publish `research.failed`; keep a short error code and message.
8. On cancel: cancel the task and publish `research.cancelled`.
9. On optional `job_timeout_s`: `asyncio.wait_for` around the job; timeout → failed.

The job manager must not hold a lock across an `await` that runs the research. Use the
queue + per-user counters; protect only short bookkeeping sections.

### 6.5 Pre-classification and the quick/sophisticated split

The requirement is “quick returns the answer; sophisticated acknowledges immediately”.
The node therefore needs to know the path **before** it runs the agent. It can:

- use `mode` supplied by the intention resolver, or
- call `classify_query()` once (the same classifier the agent uses), or
- detect a URL and use `url_source`.

Then it passes an explicit `path_override` to `run_research`, so the agent does not
classify a second time. This also guarantees the persistence decision matches the path.

Policy table:

| Resolved path | Persist? | Immediate response | Completion payload |
|---|---:|---|---|
| `quick` | no | no ack; run inline | full answer markdown |
| `unclear` | no | no ack | clarifying questions as inline markdown |
| `deep` | yes | `research.accepted` | summary + link |
| `academic` | yes | `research.accepted` | summary + link |
| `applied` | yes | `research.accepted` | summary + link |
| `url_source` | yes | `research.accepted` | summary + link |

If the classifier fails, default to `deep` and acknowledge; never silently run an
expensive path without an ack.

### 6.6 Progress reporting

Implement a `RosProgressReporter` with the existing `ProgressReporter` protocol
(`phase`, `step`, `complete`) that enqueues `research.progress` events. Throttle:

- emit on phase changes always;
- emit on steps at most every `progress_interval_s` seconds;
- do not emit `complete()` as a progress event (the completion path owns that).

Progress events are for observability and optional future Discord edits; they must not
flood `NodeStatus`. Default `progress_interval_s=0` disables them.

### 6.7 Completion payload construction

`_summarize(report)`:

- `title`: first markdown heading (strip `#` and inline formatting); fallback to the
  query.
- `summary`: first paragraph after the heading, stripped of markdown, capped at ~2 KiB.
- `report_url`: `report_url_template.format(base=public_base_url.rstrip("/"), run_id=run_id)`.
- `citations_count`: `len(report.citations)`.
- `word_count`: rough `len(report.markdown.split())`.
- `persisted`: whether the library row exists for `run_id`.

The completion payload includes both the research-specific convenience fields and the
**generic** notification blocks:

```json
{
  "title": "<title>",
  "summary": "<summary>",
  "report_url": "<url>",
  "research_id": "<run_id>",
  "notify": "<the request's notify block, echoed>",
  "notification": {
    "service": "research",
    "id": "<run_id>",
    "status": "done",
    "title": "<title>",
    "summary": "<summary>",
    "link": "<url>"
  }
}
```

The generic blocks are what make the notification layer reusable by any future service;
the research fields are what the `research_request` custom consumes. The echoed
`notify` block is informational only: PyRIDE ignores unsolicited notification blocks
and delivers only when the initiating workflow registered the matching request id via
`AsyncNotificationManager.expect`; the stored spec selects channel/target.

If `persisted=false`, include `answer_markdown` truncated to 4 KiB and an
`archive_error` warning. This is a last-resort fallback; the normal path is link-only.

### 6.8 Cancellation and idempotency

- `research.cancel` looks up `request_id`, cancels the asyncio task, and publishes
  `research.cancelled` (echoing `notify` and a generic `notification` when
  `notify.on_cancel` is set).
- Duplicate `research.request` with the same `request_id` must not start a second job.
  Re-publish the last status.
- The status cache is bounded (`request_ttl_s`, max entries e.g. 256) and cleared on
  shutdown.
- The node does not log `status_text` bodies; it logs `request_id`, `type`, `mode`, and
  error codes only.

### 6.9 QoS and message sizes

- Subscribe `NodeMessage` with depth 10, reliable.
- Publish `NodeStatus` with depth 10, reliable.
- Cap request `query` at 4000 chars and reject oversized `command`.
- Cap quick `answer_markdown` at 32 KiB; cap deep `summary` at 2 KiB.
- Set `for_console=False` always; setting it true bypasses Python and sends the string
  to the console.

### 6.10 Launch and deployment

`deep_research.launch.py`:

```python
Node(
    package="deep_research_ros",
    executable="deep_research_node",
    name="deep_research",
    output="screen",
    parameters=[{
        "config_path": "/home/researcher/deep_research/config.yaml",
        "public_base_url": "http://jetpack2:8080/research",
        "report_url_template": "{base}/#/report/{run_id}",
        "max_concurrent_jobs": 2,
    }],
)
```

Optional: include this launch from `pyride.launch.py` behind an argument
`deep_research:=true`. Keep it optional so a robot without the research service can
still launch PyRIDE.

Deployment checklist:

1. Build `deep_research_ros` with `colcon build --packages-select deep_research_ros`.
2. Install `deep_research` into the same Python environment that has `rclpy`.
3. Ensure the web UI is running (`deep-research-web.service` on port 8080) so report
   links resolve.
4. Ensure `config_path`, `pdl.root_dir`, search keys, and LLM endpoint are correct.
5. Start the node and verify with `ros2 topic echo /pyride/node_status`.

---

## 7. Deep research agent changes

### 7.1 Add `persist` to `run_research`

Change signature in `deep_research/agent.py`:

```python
async def run_research(
    query: str,
    config: AgentTopConfig,
    *,
    path_override: PathOverride | None = None,
    progress: ProgressReporter | None = None,
    run_id: str = "",
    persist: bool | None = None,
) -> Report:
```

Semantics:

| `persist` | Behaviour |
|---|---|
| `None` | current behaviour: archive every path when `pdl.enabled` |
| `True` | archive (same as current) |
| `False` | no writer, no `begin_report`, no archive, no glossary/auto-tag, no cited-PDF archive |

When `persist=False`:

- do not create the `LibraryWriter`/storage backend;
- do not call `begin_report`;
- pass `writer=None` to the paths (quick recall is skipped; deep analysis library cache
  is unavailable, but this path is only used for quick);
- skip `_archive_cited_arxiv_pdfs`, glossary extraction, `_archive_report`, and
  auto-tagging;
- still call `reporter.complete()` and return the `Report`.

The node calls `persist=False` for quick/unclear. Sophisticated paths pass
`persist=mode in integration.ros2.persist_paths` (default deep/academic/applied/
url_source), so their existing archival, glossary, tagging, and cited-PDF
behaviour is unchanged unless the operator excludes the mode.

Implemented: the ROS node owns `integration.ros2.persist_paths` (default deep,
academic, applied, url_source; `quick` is rejected). A CLI `--no-library` flag is
not part of this integration.

### 7.2 Report metadata for linking

Add optional fields to `Report` (backward-compatible defaults):

```python
artifact_id: str | None = None
persisted: bool | None = None
```

In `agent.py`, after `_archive_report`, set `report.artifact_id = artifact_id` and
`report.persisted = artifact_id is not None`. This is not strictly required for the
link (run_id is enough) but makes the completion payload and tests simpler. If adding
fields is undesirable, the node can query the library by `run_id` instead.

### 7.3 Quick path

The existing `quick_search` already returns a `Report` with markdown and citations.
With `persist=False`, it runs without a writer. The node sends:

- `answer_markdown = report.markdown`
- `citations = [c.model_dump(mode="json") for c in report.citations]`
- `title` derived from the first heading
- `persisted = False`

No `research_id`, no `report_url`.

### 7.4 Sophisticated paths

`deep`, `academic`, `applied`, `url_source` keep the current pipeline. The node supplies
`run_id` so the library row and the link agree. The agent archives and returns the
report; the node summarizes and sends the link.

### 7.5 Tests to add in `deep_research`

- `test_agent.py`: `run_research(..., persist=False)` does not create a library row;
  quick returns markdown/citations; `persist=True` still archives.
- `test_library_writer.py`: no regression in `archive_report`.
- A new `test_ros2_protocol.py` in the ROS package: envelope parse/validate, duplicate
  request idempotency, status serialization, quick vs deep payload shape.
- A new `test_job_manager.py`: fake runner returning quick/deep reports; assert ack,
  completion, failure, cancellation, queue limits, and persistence flags.

---

## 8. PyRIDE custom actions

### 8.1 `resolve_intention` — generic LLM intention resolver

File: `~/ros2_ws/src/pyride/scripts/custom/resolve_intention.py`
Class name: `resolve_intention`.

Purpose: given a user input string and a registry of intentions, choose the best intent,
extract arguments, and store them in the knowledge base. It must be usable by any
workflow (Discord, robot speech, automation), not just Discord.

Suggested args:

| Arg | Type | Default | Meaning |
|---|---|---|---|
| `input` | str | `USER_MESSAGE` | KB key or literal text to resolve. |
| `intentions` | str/list | load `intentions.json` | KB key or inline registry. |
| `output` | str | `INTENT_NAME` | KB key for the chosen intent name. |
| `arguments_output` | str | `INTENT_ARGS` | KB key for the arguments dict. |
| `confidence_output` | str | `INTENT_CONFIDENCE` | KB key for confidence. |
| `reason_output` | str | `INTENT_REASON` | KB key for the LLM rationale. |
| `matched_output` | str | `INTENT_MATCHED` | bool: a real intent matched. |
| `fallback_intent` | str | registry fallback | Intent to use on failure. |
| `threshold` | float | `0.55` | Below this, use fallback. |
| `history` | str/list | none | Optional conversation history. |
| `llm_base_url` | str | required | OpenAI-compatible endpoint. |
| `llm_api_key` | str | required | API key. |
| `llm_model` | str | required | Model name. |
| `temperature` | float | `0.0` | Keep deterministic. |
| `max_tokens` | int | `512` | Small classification response. |
| `success_action` / `failed_action` | list | none | Routing. |

Outputs:

- `INTENT_NAME`
- `INTENT_ARGS` (dict)
- `INTENT_CONFIDENCE` (float)
- `INTENT_REASON` (str)
- `INTENT_MATCHED` (bool)
- flattened `INTENT_ARG_<UPPER>` for each argument
- optional bound keys from the intent’s `bind` map (e.g. `RESEARCH_QUERY`,
  `RESEARCH_MODE`)

Implementation notes:

- Build a system prompt that lists every intent’s `name`, `description`, `examples`, and
  parameter schema. Ask for JSON only:
  `{"intent":"...", "confidence":0.0, "arguments":{...}, "reason":"..."}`.
- Parse tolerantly (`intent`/`name`, `arguments`/`args`, numeric confidence).
- Validate the intent name against the registry; unknown → fallback.
- Validate arguments against the parameter schema: required fields, types, enum values.
  Missing required → fallback with `INTENT_MATCHED=false` and a diagnostic.
- Clamp confidence to `[0,1]`; below threshold → fallback.
- Store outputs and call `succeeded()`. On missing input or LLM failure, use the
  fallback (if configured) or call `failed()`.
- Never log secrets or full conversation history.
- Keep the LLM call bounded (client timeout ~30 s, small `max_tokens`). Network calls in
  customs are the accepted interim, but keep them short.

### 8.2 `dispatch_intention` — generic action dispatcher

File: `~/ros2_ws/src/pyride/scripts/custom/dispatch_intention.py`
Class name: `dispatch_intention`.

Purpose: take the resolved intent name + arguments, look up the intent’s `action`, bind
arguments into the KB, and play the action through the owning `ActivityManager`.

Suggested args:

| Arg | Type | Default | Meaning |
|---|---|---|---|
| `intentions` | str/list | load `intentions.json` | Registry. |
| `intent` | str | `INTENT_NAME` | KB key holding the chosen intent. |
| `arguments` | str | `INTENT_ARGS` | KB key holding the arguments dict. |
| `action_output` | str | `INTENT_ACTION` | Optional KB key for the action. |
| `fallback_action` | list | none | Action if no intent matches. |
| `success_action` / `failed_action` | list | none | Routing. |

Implementation notes:

- Resolve the intent, apply `bind` mappings (set KB keys from arguments), and validate
  the action structurally.
- If `action` is a flat actionlet chain, wrap it in an Action and call
  `manager.play_or_queue_action("intent_dispatch", [action])`.
- If `action` is a behaviour target string, play `["play_behaviour", target]`.
- Complete immediately after queueing. `play_or_queue_action` queues if the workflow is
  busy; this is expected.
- If no intent matches, use `fallback_action` or call `failed()`.

The Discord workflow can use either `dispatch_intention` (generic) or an explicit
`compare` + `play_behaviour` branch (easier to read and review). Both are valid.

### 8.3 `research_request` — PyRIDE ROS 2 client custom

File: `~/ros2_ws/src/pyride/scripts/custom/research_request.py`
Class name: `research_request`.

Purpose: publish a `research.request` `NodeMessage`, register for `NodeStatus` updates,
wait for an acknowledgement or a quick completion, store results in the KB, and
complete.

Suggested args:

| Arg | Type | Default | Meaning |
|---|---|---|---|
| `query` | str | `RESEARCH_QUERY` or `USER_MESSAGE` | KB key or literal query. |
| `mode` | str | `auto` | `auto`/`quick`/`deep`/`academic`/`applied`/`url_source`. |
| `node_id` | str | `deep_research` | Target ROS 2 node id. |
| `priority` | int | `1` | NodeMessage priority (>0). |
| `request_id` | str | generated | Stable correlation id; stored for status/cancel. |
| `request_id_output` | str | `RESEARCH_REQUEST_ID` | KB key for the generated request id. |
| `result_output` | str | `RESEARCH_RESULT` | Quick answer markdown. |
| `status_output` | str | `RESEARCH_STATE` | `done`/`accepted`/`failed`/`cancelled`. |
| `mode_output` | str | `RESEARCH_MODE_RESULT` | Resolved quick/deep/academic/... |
| `research_id_output` | str | `RESEARCH_ID` | Deep `run_id`. |
| `report_url_output` | str | `RESEARCH_REPORT_URL` | Deep completion link. |
| `summary_output` | str | `RESEARCH_SUMMARY` | Deep summary. |
| `ack_message_output` | str | `RESEARCH_ACK_MESSAGE` | In-progress message. |
| `error_output` | str | `RESEARCH_ERROR` | Error text. |
| `notify` | dict | built from convenience args | Full generic notification spec; overrides the convenience args below. |
| `notify_channel` | str | `discord_dm` | Channel adapter name (`discord_dm`, `speech`, `webhook`, `log`, …). |
| `notify_target` | dict | `{"user": notify_user}` | Channel-specific target; values may be KB keys. |
| `notify_user` | str | `USER_NAME` | Convenience Discord DM target alias. |
| `notify_on_complete` | bool | `true` | Notify on completion. |
| `notify_on_failure` | bool | `true` | Notify on failure. |
| `ack_timeout_s` | float | `30` | Optional tighter ack bound when `mode` is explicitly sophisticated; after accepted it is cancelled. |
| `quick_timeout_s` | float | `180` | Overall wait for a quick completion; also the default initial wait when `mode` is `auto`. |
| `success_action` / `failed_action` | list | none | Routing. |

Implementation shape (text_input-like):

```python
class research_request(CustomBehaviour):
    def run(self):
        query = self.parse_simple_input(key="query", check_for_type="str")
        if not query:
            self.failed()
            return
        self.request_id = self.details.get("request_id") or uuid.uuid4().hex
        self.node_id = self.details.get("node_id") or "deep_research"
        # Generic notification spec: any long-running service can reuse this
        # shape. The convenience args keep the Discord workflow simple.
        notify = self.details.get("notify") or {
            "channel": self.details.get("notify_channel", "discord_dm"),
            "target": self.details.get("notify_target")
            or {"user": self.details.get("notify_user", "USER_NAME")},
            "on_complete": self.details.get("notify_on_complete", True),
            "on_failure": self.details.get("notify_on_failure", True),
        }
        request = {..., "notify": notify}
        self.register_for_node_status_updates(interests=[self.node_id])
        PyRIDE.sendMessageToNode(self.node_id, json.dumps(request), priority)
        # Arm the overall wait first: quick requests do not send an accepted
        # message, so an ack-only timeout would fire before a legitimate quick
        # result arrives. If the caller explicitly requested a sophisticated
        # mode, it may use ack_timeout_s until accepted, then cancel/rearm.
        self.set_timeout(quick_timeout_s)
        # return; completion arrives in on_node_status_update

    def on_node_status_update(self, data):
        if data.get("node") != self.node_id:
            return True
        payload = json.loads(data.get("message", "{}"))
        if payload.get("request_id") != self.request_id:
            return True
        typ = payload.get("type")
        if typ == "research.accepted":
            store mode/research_id/message
            if payload.get("long_running"):
                cancel timeout
                self.succeeded()
            else:
                # keep waiting for completion within quick_timeout_s
                cancel timeout
                self.set_timeout(quick_timeout_s)
        elif typ == "research.completed":
            store result/summary/link; cancel timeout; self.succeeded()
        elif typ == "research.rejected":
            store error; cancel timeout; self.failed()
        elif typ == "research.failed":
            store error; cancel timeout; self.failed()
        elif typ == "research.cancelled":
            store error; cancel timeout; self.failed()
        elif typ == "research.progress":
            optionally store phase; keep waiting
        return True

    def fini(self):
        self.cancel_node_status_updates()
        super().fini()
```

Key points:

- `run()` registers interest and publishes; it does not block.
- For `long_running=true`, the custom completes immediately after storing the ack. The
  workflow sends the in-progress message and returns to the main loop.
- For quick, the custom waits for `research.completed`; default 180 s.
- For deep completion, the global `AsyncNotificationManager` handles the later
  notification; the custom is no longer alive and does not need to hold the workflow
  open.
- `on_node_status_update` returns `True` so the global async notification manager also
  sees the completion.
- The `notify` block is generic: a future long-running service custom can copy the same
  convenience-arg → `notify` construction and reuse the manager without changes.
- Resolve `notify_target` values through the KB when they are strings that name KB keys
  (e.g. `{"user": "USER_NAME"}` → the alias), so the request carries literal values.
- Store `RESEARCH_REQUEST_ID` so a future `research_cancel` custom can cancel.
- Do not log `status_text` bodies; log request id/type only.

Optional companion custom (later): `research_cancel` sends a `research.cancel`
NodeMessage for a stored request id.

### 8.4 Global `AsyncNotificationManager` (generic, channel-agnostic)

Files:
- `~/ros2_ws/src/pyride/scripts/async_notify.py` — manager, request model, dedupe, dispatch.
- `~/ros2_ws/src/pyride/scripts/notify_channels.py` — channel adapters.

Classes:

```python
@dataclass
class NotificationRequest:
    channel: str
    target: dict
    message: str = ""              # raw text, when the sender already rendered it
    title: str = ""
    summary: str = ""
    link: str = ""
    notification_id: str = ""
    status: str = "done"           # done | failed | cancelled
    service: str = ""              # e.g. "research", "media", "automation"
    dedupe_key: str = ""
    metadata: dict = {}
    delete_after: float | None = None
    expires_at: float | None = None


class NotificationChannel(Protocol):
    name: str
    def available(self) -> bool: ...
    def send(self, request: NotificationRequest) -> bool: ...
```

`AsyncNotificationManager(NodeStatusListener)`:

- `register_channel(adapter)` — adds a channel by `adapter.name`.
- `dispatch(request)` — public entry point used by the NodeStatus listener **and** by
  the signed OTP path. Selects `request.channel`; if unavailable, logs and uses the
  configured fallback channel (default `log`).
- `on_node_status_update(data)`:
  - parse `status_text` JSON; ignore non-terminal/non-notification payloads;
  - require a generic `notify` block and a `notification` block (or derive one from the
    service-specific payload);
  - honour `notify.on_complete` / `notify.on_failure` / `notify.on_cancel`;
  - dedupe by `(source_node, request_id, notification.id, status)` with a bounded
    ordered set;
  - build `NotificationRequest` and call `dispatch`;
  - return `True` so other listeners still see the message.
- Never log `status_text`, `summary`, `message`, or `link`; log source node, channel,
  notification id, and status only.
- If no channel is available, fall back to `log` so the event is at least visible.
- Delivery must not block the NodeStatus thread. Discord DM schedules onto the bot loop;
  speech is single-flight; webhook delivery runs on a small bounded worker/queue (or
  `asyncio.to_thread`) with a timeout. A failed delivery is logged, never retried
  indefinitely.

Channel adapters (`notify_channels.py`):

| Adapter | `notify.channel` | `target` | Delivery |
|---|---|---|---|
| `DiscordDMChannel` | `discord_dm` | `{"user": "<alias>"}` | `DiscordMessenger.send_message_to_user`, supports `delete_after`. |
| `DiscordChannelChannel` | `discord_channel` | `{"channel": "<name>"}` | Add `send_message_to_channel` to `DiscordMessenger`; optional first cut. |
| `SpeechChannel` | `speech` | optional voice/language | `speech_engine.speak`; shorter text; best effort; single-flight. |
| `WebhookChannel` | `webhook` | `{"url": "<http(s)>"}` | POST JSON with title/summary/link/id/status; uses the existing HTTP utility. |
| `LogChannel` | `log` | none | Structured log; always available fallback. |
| Future | `email`, `sms`, … | channel-specific | Register a new adapter; no manager change. |

Formatting is per adapter. The manager passes a structured `NotificationRequest`; the
adapter decides how to render it (Discord: title + summary + link + id; speech: short
sentence; webhook: JSON). `WebhookChannel` validates the target is `http(s)` and applies
a bounded timeout; in untrusted deployments add an allowlist for private hosts.

Registration in `Mind.__init__` (after `nodemsg_manager.init(self)`):

```python
from async_notify import AsyncNotificationManager
from notify_channels import DiscordDMChannel, SpeechChannel, WebhookChannel, LogChannel

self.notifier = AsyncNotificationManager(self)
for adapter in (
    DiscordDMChannel(self),
    SpeechChannel(self),
    WebhookChannel(self),
    LogChannel(self),
):
    self.notifier.register_channel(adapter)
nodemsg_manager.register_for_node_status_update(self.notifier, interests=None)
nodemsg_manager.set_notification_manager(self.notifier)   # for the verified OTP path
```

`interests=None` receives all NodeStatus messages; the manager filters for notification
payloads. `set_notification_manager` is a small injection hook so the existing signed OTP
handler can call `dispatch` without importing `Mind`.

Generic terminal payload shape (any service may use it):

```json
{
  "v": 1,
  "request_id": "r-...",
  "type": "research.completed",
  "state": "done",
  "notify": {
    "channel": "discord_dm",
    "target": {"user": "alison"},
    "on_complete": true,
    "on_failure": true
  },
  "notification": {
    "service": "research",
    "id": "a1b2c3d4e5f6",
    "status": "done",
    "title": "Recent advances in RLHF safety",
    "summary": "<short abstract>",
    "link": "http://jetpack2:8080/research/#/report/a1b2c3d4e5f6"
  }
}
```

The manager is **type-agnostic**: it looks for `notify` + `notification`, not for
`research.*`. A future media service can emit `media.completed`, or a shared
`job.completed` with `notification.service="media"`, and the same manager delivers it.

This is the key answer to “deep research takes hours”: the user’s Discord session can be
evicted, but the manager is global and still delivers through the chosen channel.

### 8.5 Consolidation with the guard → NodeStatus → DiscordMessenger path

The existing guard OTP path is a specialised notification pipeline:

```text
guard (Go)
  → NodeStatus(node_id="discord_messenger", status_text=<signed auth.otp envelope>)
  → nodemsg_manager._process_message special-case
      → HMAC verify + expiry + duplicate check
      → resolve alias
      → DiscordMessenger.send_message_to_user(delete_after=...)
```

It is deliberately **not** a `NodeStatusListener` because it is a security-sensitive,
trusted-source path. It nevertheless shares the same concepts as the generic notifier:
channel, target, dedupe, expiry, delivery, `delete_after`, and “never log the body”.

Recommended consolidation (incremental, security-preserving):

1. **Extract the signed-envelope verifier** into a small helper
   (`scripts/signed_notify.py` or inside `async_notify.py`):
   - HMAC key read/decode (same `discord.hmac` rules);
   - signature check over the guard’s exact signing input;
   - expiry and duplicate checks;
   - return a verified envelope or a reason (never log `code`/`text`).
2. **Keep the trusted-source gate** in `nodemsg_manager._process_message`: only
   `node_id == "discord_messenger"` enters the signed path; verification happens before
   any delivery.
3. **Route delivery through `AsyncNotificationManager.dispatch`**:
   ```python
   request = NotificationRequest(
       channel="discord_dm",
       target={"user": alias},
       message=env["text"],
       notification_id=env["id"],
       dedupe_key=env["id"],
       status="done",
       service="auth.otp",
       delete_after=delete_after,
       expires_at=expires,
       metadata={"kind": "auth.otp"},
   )
   self._notification_manager.dispatch(request)   # injected via set_notification_manager
   ```
   `DiscordDMChannel.send` passes `delete_after` to
   `DiscordMessenger.send_message_to_user`.
4. **Share dedupe and channel selection**: the manager dedupes by
   `(source, request_id/notification id, status)`; the OTP path's envelope id is the
   dedupe key. A future signed notification reuses the same verifier + dispatch.
5. **Do not weaken the security contract**: verify before dispatch; only accept the
   trusted guard source; keep expiry/duplicate rejection; never log `status_text`,
   `code`, `text`, `summary`, or `link`; keep the existing OTP regression tests and add
   manager-dispatch tests.
6. **Future direction**: if more signed notifications appear, the OTP handler becomes
   “verifier → channel mapping” and the generic manager owns all delivery. If no other
   signed notifications appear, this still removes duplicated delivery code.

The resulting notification topology is:

```text
NodeStatus
  ├── generic job completion (notify + notification) ──► AsyncNotificationManager
  └── signed auth.otp (discord_messenger) ──► SignedEnvelopeVerifier ──► AsyncNotificationManager
```

This is the consolidation the design should aim for: **one delivery/dedupe/channel layer,
with a verifier plug-in for trusted signed notifications.**

### 8.6 Custom test pattern

Follow `tests/test_cron_custom.py`:

- install a fake `PyRIDE` module (`sendMessageToNode`, `onNodeStatusUpdate`, timers);
- fake `nodemsg_manager` with `register_for_node_status_update`/`deregister`;
- fake timer manager with manual `fire`;
- fake `ActivityManager` with `play_or_queue_action`;
- fake OpenAI client for `resolve_intention` (monkeypatch the client constructor or use a
  local fake);
- fake channel adapters and a fake `DiscordMessenger` for the notification manager.

Cover:

- `resolve_intention`: valid match, unknown intent, low confidence, missing required
  argument, LLM failure, fallback, argument binding/flattening.
- `dispatch_intention`: valid action, missing intent, fallback action, queueing.
- `research_request`: ack quick, ack long-running, quick completed, deep completed,
  failed, cancelled, timeout, duplicate/mismatched request_id, `fini()` cleanup.
- `AsyncNotificationManager`: generic terminal payload, no notify, non-terminal ignored,
  duplicate suppression, channel selection, channel unavailable → fallback, no body logs.
- `DiscordDMChannel` / `SpeechChannel` / `WebhookChannel` / `LogChannel`: formatting,
  availability, delivery failure, `delete_after` passthrough.
- Guard OTP consolidation: verified envelope → manager dispatch → DM with
  `delete_after`; bad signature/expired/duplicate rejected before dispatch; no
  `code`/`text` logging.

---

## 9. Intention routing

### 9.1 Registry format

Store a generic registry at `~/ros2_ws/src/pyride/scripts/intentions.json` (installed
with the scripts directory). A workflow may override it with a KB key or an inline
list.

```json
{
  "version": 1,
  "intents": [
    {
      "name": "research",
      "description": "The user wants a question answered by searching and reading sources on the internet, including surveys, comparisons, literature reviews, or fact-finding that needs fresh web evidence.",
      "examples": [
        "Find recent papers about RLHF safety",
        "What changed in the latest transformer architectures?",
        "Compare vLLM and SGLang for serving"
      ],
      "action": ["play_behaviour", "research:0"],
      "parameters": {
        "query": {
          "type": "string",
          "required": true,
          "description": "The research question, preserving the user's wording."
        },
        "mode": {
          "type": "string",
          "required": false,
          "enum": ["auto", "quick", "deep", "academic", "applied", "url_source"],
          "default": "auto"
        }
      },
      "bind": {
        "query": "RESEARCH_QUERY",
        "mode": "RESEARCH_MODE"
      },
      "confidence_threshold": 0.55
    },
    {
      "name": "chat",
      "description": "Conversational reply, opinion, or simple task that does not need internet research.",
      "action": ["play_behaviour", "chat:0"],
      "parameters": {},
      "fallback": true
    }
  ]
}
```

Schema rules:

- `name`: non-empty, unique.
- `description`: non-empty, clear about **when** the intent applies.
- `examples`: optional, short user phrasings.
- `action`: one flat actionlet chain or a behaviour target string.
- `parameters`: optional map; each parameter has `type`, `required`, `description`,
  optional `enum`/`default`.
- `bind`: optional map from argument name → KB key (e.g. `RESEARCH_QUERY`).
- `fallback`: at most one intent; used when no match or confidence is low.
- `confidence_threshold`: optional per-intent override.
- `enabled`: optional bool.

### 9.2 LLM output contract

```json
{
  "intent": "research",
  "confidence": 0.92,
  "arguments": {
    "query": "Survey recent advances in RLHF",
    "mode": "auto"
  },
  "reason": "The user asks for a survey that needs web sources."
}
```

`resolve_intention` validates the name against the registry, coerces arguments, applies
`bind`, and stores the outputs described in §8.1.

### 9.3 Reuse outside Discord

The custom has no Discord dependency:

- input can be `USER_MESSAGE` (Discord), `USER_SPEECH` (robot), or any KB key;
- output keys are configurable;
- the registry is a file or a KB value;
- `dispatch_intention` plays any action through the owning `ActivityManager`.

A robot human-interaction workflow can call `resolve_intention` on `USER_SPEECH` and
branch to `say`/`listen_for_speech` behaviours; the same registry works.

### 9.4 Initial intent set

Start with:

- `research` — the research intent.
- `chat` — fallback conversational intent.

Later additions (examples, not required now):

- `url_summary` — user supplies a URL and asks to summarize/verify.
- `research_status` — user asks about a running research job.
- `research_cancel` — user asks to cancel a running research job.
- `clarify` — ambiguous request that needs a follow-up question.

---

## 10. Discord workflow changes

### 10.1 New/changed behaviours

Add to `discord_bot.json`:

- `__init__` initializes `INTENT_*`, `RESEARCH_*` keys.
- `agent_input` extracts `USER_MESSAGE`, calls `resolve_intention`, branches to
  `research` or `chat`.
- `research` calls `research_request`.
- `research_reply` branches on `RESEARCH_STATE`.
- `research_answer` sends `RESEARCH_RESULT` and caches history.
- `research_ack` sends `RESEARCH_ACK_MESSAGE` and caches history.
- `research_error` sends `RESEARCH_ERROR`.
- `chat` keeps the existing LLM path (`invoke_llm` → `send_save_conversation`).

### 10.2 Sketch

```json
{
  "default": "__init__",
  "behaviours": [
    {
      "name": "__init__",
      "actions": [
        [
          ["knowledge", {
            "CONV_HISTORY": [],
            "USER_MESSAGE": "",
            "INTENT_NAME": "",
            "INTENT_ARGS": {},
            "INTENT_CONFIDENCE": 0,
            "INTENT_REASON": "",
            "INTENT_MATCHED": false,
            "RESEARCH_QUERY": "",
            "RESEARCH_MODE": "auto",
            "RESEARCH_STATE": "",
            "RESEARCH_RESULT": "",
            "RESEARCH_ACK_MESSAGE": "",
            "RESEARCH_ID": "",
            "RESEARCH_REPORT_URL": "",
            "RESEARCH_SUMMARY": "",
            "RESEARCH_ERROR": "",
            "RESEARCH_REQUEST_ID": ""
          }],
          ["play_behaviour", "main"]
        ]
      ]
    },
    {
      "name": "main",
      "actions": [
        [
          ["workflow_interaction", {
            "userdata": ["play_behaviour", "agent_input:0"]
          }]
        ]
      ]
    },
    {
      "name": "agent_input",
      "actions": [
        [
          ["custom", {
            "name": "query_knowledgebase",
            "args": {
              "knowledge_key": "USER_DATA",
              "query_arg": "message",
              "query_output": "USER_MESSAGE",
              "failed_action": ["text", "system error: unable to parse input message"]
            }
          }],
          ["play_behaviour", "next"]
        ],
        [
          ["custom", {
            "name": "resolve_intention",
            "args": {
              "input": "USER_MESSAGE",
              "output": "INTENT_NAME",
              "arguments_output": "INTENT_ARGS",
              "confidence_output": "INTENT_CONFIDENCE",
              "reason_output": "INTENT_REASON",
              "matched_output": "INTENT_MATCHED",
              "fallback_intent": "chat",
              "llm_base_url": "http://titan:8080/v1",
              "llm_api_key": "kkkye",
              "llm_model": "Qwen3.8 Flash",
              "failed_action": ["play_behaviour", "chat:0"]
            }
          }],
          ["play_behaviour", "next"]
        ],
        [
          ["compare", {
            "operand1": "INTENT_NAME",
            "operand2": "research",
            "comparison_operator": "=",
            "true_action": ["play_behaviour", "research:0"],
            "false_action": ["play_behaviour", "chat:0"]
          }]
        ]
      ]
    },
    {
      "name": "research",
      "actions": [
        [
          ["custom", {
            "name": "research_request",
            "args": {
              "query": "RESEARCH_QUERY",
              "mode": "RESEARCH_MODE",
              "node_id": "deep_research",
              "priority": 1,
              "result_output": "RESEARCH_RESULT",
              "status_output": "RESEARCH_STATE",
              "mode_output": "RESEARCH_MODE_RESULT",
              "research_id_output": "RESEARCH_ID",
              "report_url_output": "RESEARCH_REPORT_URL",
              "summary_output": "RESEARCH_SUMMARY",
              "ack_message_output": "RESEARCH_ACK_MESSAGE",
              "error_output": "RESEARCH_ERROR",
              "request_id_output": "RESEARCH_REQUEST_ID",
              "notify_channel": "discord_dm",
              "notify_user": "USER_NAME",
              "notify_on_complete": true,
              "notify_on_failure": true,
              "ack_timeout_s": 30,
              "quick_timeout_s": 180,
              "success_action": ["play_behaviour", "research_reply:0"],
              "failed_action": ["play_behaviour", "research_error:0"]
            }
          }]
        ]
      ]
    },
    {
      "name": "research_reply",
      "actions": [
        [
          ["compare", {
            "operand1": "RESEARCH_STATE",
            "operand2": "done",
            "comparison_operator": "=",
            "true_action": ["play_behaviour", "research_answer:0"],
            "false_action": ["play_behaviour", "research_ack:0"]
          }]
        ]
      ]
    },
    {
      "name": "research_answer",
      "actions": [
        [
          ["text", "RESEARCH_RESULT"],
          ["custom", {
            "name": "cache_conversation_history",
            "args": {
              "user_input": "USER_MESSAGE",
              "llm_output": "RESEARCH_RESULT",
              "history": "CONV_HISTORY",
              "max_tokens": 4096
            }
          }],
          ["play_behaviour", "main"]
        ]
      ]
    },
    {
      "name": "research_ack",
      "actions": [
        [
          ["text", "RESEARCH_ACK_MESSAGE"],
          ["play_behaviour", "main"]
        ]
      ]
    },
    {
      "name": "research_error",
      "actions": [
        [
          ["text", "RESEARCH_ERROR"],
          ["play_behaviour", "main"]
        ]
      ]
    },
    {
      "name": "chat",
      "actions": [
        [
          ["play_behaviour", "invoke_llm:0"]
        ]
      ]
    }
  ]
}
```

Notes:

- **Actionlets in one Action run concurrently.** Keep `resolve_intention` and the
  `compare` that reads `INTENT_NAME` in **separate Actions** (the sketch does this:
  resolver action → `play_behaviour next` → compare action). Never place a consumer in
  the same Action as the producer it reads from.
- `resolve_intention` binds `RESEARCH_QUERY`/`RESEARCH_MODE` from the intent arguments.
  If no bound query exists, `research_request` should fall back to `USER_MESSAGE`.
- Keep the existing `invoke_llm` and `send_save_conversation` behaviours; `chat` points
  at them. Factor the current image-attachment extraction (`query_knowledgebase` →
  `file_loader`) into a `chat_input` behaviour if you want images to keep working on the
  chat path; the sketch is intentionally focused on the research branch.
- `compare` supports string equality (`operand1`/`operand2` resolved from KB).
- `text` is the Discord/client output path; it chunks long quick answers at 1800 chars.
- Do not use `say` here; Discord is text output, not robot TTS.
- This is a **merge sketch**, not a complete replacement: it omits the existing
  `invoke_llm` / `send_save_conversation` / image-loading behaviours. Merge the new
  behaviours into the real `discord_bot.json` and keep the existing chat path intact.
- Validate the final JSON with `behaviour_validation.validate_behaviour` and ensure every
  custom exists (`resolve_intention`, `research_request`, etc.).

### 10.3 In-progress message content

The node’s `research.accepted.message` should be user-facing:

> “I've started a deep research run on your question. It can take a while; I'll send you
> a link to the finished report when it's ready.”

For a queued request, the node may send:

> “Your research request is queued. I'll send you a link when the report is ready.”

The `research_request` custom stores this in `RESEARCH_ACK_MESSAGE`; `research_ack`
sends it with `text`. The workflow returns to `main` immediately.

### 10.4 Completion notification content

The global `AsyncNotificationManager` receives the generic `notification` block and
delegates formatting to the selected channel adapter.

**Discord DM (`discord_dm`)**:

```text
Deep research finished: <title>

<summary>

Full report: <link>
Research ID: <id>
```

If no link is configured:

```text
Deep research finished: <title>

<summary>

Research ID: <id> (open the library to read it)
```

Failure (`status="failed"`):

```text
Research failed: <error>
```

**Speech (`speech`)**: a short sentence, e.g.
`"Deep research finished: <title>. The full report is in the library."`

**Webhook (`webhook`)**: POST a JSON body with
`{"service","id","status","title","summary","link"}`.

**Log (`log`)**: structured log line with `service`, `id`, `status`, `channel` — no
summary/link body.

The same adapter contract applies to any future service; only the `notification.service`
and content differ.

---

## 11. Configuration and deployment

### 11.1 Agent config additions

Add a strict pydantic block in `deep_research/config.py`:

```yaml
integration:
  ros2:
    enabled: true
    node_id: "deep_research"
    config_path: "/home/researcher/deep_research/config.yaml"
    public_base_url: "http://127.0.0.1:8080"
    report_url_template: "{base}/#/report/{run_id}"
    max_concurrent_jobs: 2
    max_jobs_per_user: 1
    max_queue: 32
    quick_timeout_s: 180
    job_timeout_s: 0
    progress_interval_s: 0
    request_ttl_s: 3600
    auto_mode: true
    persist_paths: ["deep", "academic", "applied", "url_source"]
```

If the block is omitted, the node uses its ROS parameters/defaults. The web UI and CLI
ignore it.

Optional `pdl.persist_quick: false` for a global “quick never archives” policy. The first
cut uses the `persist` parameter from the node instead.

### 11.2 PyRIDE config / secrets

- `resolve_intention` and `research_request` must not embed secrets in generated
  behaviour JSON. Pass the LLM endpoint/key from knowledge or environment.
- The Discord token and HMAC key remain in their existing files; do not copy them into
  `intentions.json` or behaviour examples.
- Optional knowledge config for the notification manager:
  ```json
  "NotificationChannels": {
    "default": "discord_dm",
    "fallback": "log",
    "enabled": ["discord_dm", "speech", "webhook", "log"]
  }
  ```
  Adapters register only when their dependency is available (e.g. Discord online); the
  manager falls back to `log` if the requested channel is unavailable.
- NodeStatus bodies may contain report content; never log `status_text`.

### 11.3 Launch and service

- Add `deep_research.launch.py` to the new ROS package.
- Optionally include it from `pyride.launch.py` behind `deep_research:=true`.
- Keep the web UI service (`deep-research-web.service`) running; it serves the report
  links.
- If the web UI is mounted under a path prefix, set `public_base_url` accordingly
  (e.g. `http://jetpack2:8080/research`) and keep the trailing slash out of the
  template.
- Ensure `pdl.root_dir` is writable by the node’s user.
- Ensure the LLM endpoint and search keys are available to the node process.

### 11.4 Security notes

- ROS 2 has no built-in publisher authentication. Any node on the graph could publish a
  `NodeMessage` with `node_id="deep_research"`. Validate query length, rate-limit, and
  optionally add a shared-secret field (`auth`) or HMAC for production.
- Do not enable `for_console=true` in responses; it bypasses Python and sends the string
  to the console.
- Keep the node on the robot’s trusted ROS domain; do not expose it to untrusted
  networks.
- The report link may require login in `multi_user` mode; see §15.

---

## 12. Testing and verification

### 12.1 Unit tests (no ROS required)

`deep_research`:

- `run_research(persist=False)` quick: no library row, markdown/citations returned.
- `run_research(persist=True)` deep: library row archived (mock backend).
- `Report.artifact_id`/`persisted` set when archive succeeds.
- Link builder: base URL, trailing slash, missing run_id, prefix mount.

`pyride`:

- `resolve_intention`: valid, fallback, low confidence, missing required arg, LLM error,
  binding/flattening.
- `dispatch_intention`: action chain, behaviour target, fallback, manager missing.
- `research_request`: ack quick, ack long-running, quick completion, deep completion,
  failure, cancellation, timeout, duplicate/mismatched request_id, `fini()` cleanup.
- `AsyncNotificationManager`: generic terminal payload, no notify, non-terminal ignored,
  duplicate suppression, channel selection, channel unavailable → fallback, no body logs.
- Channel adapters: `DiscordDMChannel` (DM + `delete_after`), `SpeechChannel`,
  `WebhookChannel`, `LogChannel`; offline/unmapped/failure paths.
- Guard OTP consolidation: verified envelope → manager dispatch → DM; bad signature,
  expired, duplicate rejected before dispatch; no `code`/`text` logs.
- Workflow validation: `validate_behaviour(discord_bot.json)` and all customs exist.
- Run `python3 -m pytest tests -q` and `python3 -m compileall -q scripts`.

### 12.2 ROS 2 integration test

- Start the node with a test config and a fake/quick LLM.
- Publish a `NodeMessage` with `node_id="deep_research"` and a `research.request`.
- Assert a `NodeStatus` with `research.completed` for quick and `research.accepted` for
  deep.
- Publish `research.cancel`; assert `research.cancelled`.
- Publish a duplicate request_id; assert no second job and the same status.
- Verify `for_console=false` and `node_id="deep_research"`.

### 12.3 Manual end-to-end

1. Start the deep research node and the web UI.
2. Start PyRIDE with `PYRIDE_BEHAVIOUR=discord_bot`.
3. Send a quick question in Discord: expect the answer inline, no new library report.
4. Send a deep research question: expect the in-progress message immediately, then a
   DM with a link after completion; open the link and confirm the report is archived.
5. Confirm the Discord session can be idle/evicted during the deep run and the DM still
   arrives (global `AsyncNotificationManager`).
6. Repeat the completion path with a non-Discord adapter (e.g. `log` or `webhook`) to
   prove the notification layer is channel-agnostic.
7. Confirm an unsupported/busy request returns a useful error and does not wedge the
   workflow.

---

## 13. Phased implementation checklist

### Phase 0 — decisions and scaffolding

- [x] Choose the ROS Python environment shape (dedicated venv vs system ROS Python).
- [x] Confirm the report link base URL and whether the link must work in `multi_user`
      mode.
- [x] Confirm the intention registry location (`scripts/intentions.json` recommended).
- [x] Create `deep_research_ros` package skeleton and `intentions.json`.

### Phase 1 — agent persistence and report metadata

- [x] Add `persist` to `run_research`; skip writer/archive/glossary/tagging when false.
- [x] Add optional `Report.artifact_id`/`persisted`; set them after archive.
- [x] Add config block `integration.ros2` (or node-only params).
- [x] Add tests for quick no-archive and deep archive.

### Phase 2 — protocol and node job manager

- [x] Implement `protocol.py`: envelope validation, request/response dataclasses, status
      serialization, error codes.
- [x] Implement `job_manager.py`: pre-classification, quick/sophisticated split, queue,
      per-user cap, idempotency cache, cancellation, progress reporter, link builder.
- [x] Implement `node.py`: subscription, outbound queue, ROS timer, lifecycle, shutdown.
- [x] Add unit tests for protocol and job manager with a fake runner.

### Phase 3 — PyRIDE research client

- [x] Implement `research_request.py` following the `text_input` registration pattern.
- [x] Implement `research_cancel.py` (optional but recommended for hours-long jobs).
- [x] Add fake-PyRIDE tests for ack/quick/deep/failure/timeout/dedup.
- [x] Verify `fini()` cancels node-status registration and timers.

### Phase 4 — generic async notification manager

- [x] Implement `async_notify.py` (`NotificationRequest`, `AsyncNotificationManager`,
      dedupe, dispatch, fallback).
- [x] Implement `notify_channels.py` adapters (`DiscordDMChannel`, `SpeechChannel`,
      `WebhookChannel`, `LogChannel`; optional `DiscordChannelChannel`).
- [x] Register the manager and adapters in `Mind.__init__` after
      `nodemsg_manager.init(self)` with `interests=None`.
- [x] Add tests with fake channel adapters; verify session-independence and
      channel-agnostic delivery.
- [x] Ensure it never logs status bodies, summaries, links, or secrets.
- [x] Consolidate the guard OTP path: extract the signed-envelope verifier and route
      verified OTP delivery through `AsyncNotificationManager.dispatch`; keep the
      security gate and existing OTP regression tests.

### Phase 5 — intention routing

- [x] Implement `intentions.json` with `research` and `chat`.
- [x] Implement `resolve_intention.py` (LLM, validation, binding, fallback).
- [x] Implement `dispatch_intention.py` (action/behaviour dispatch).
- [x] Add fake-LLM tests.
- [x] Document the registry schema for future workflows.

### Phase 6 — Discord workflow

- [x] Update `discord_bot.json` with `resolve_intention`, `research`, reply/ack/error
      behaviours.
- [x] Keep the existing chat/LLM path intact.
- [x] Validate the workflow structurally and with a runtime smoke test.
- [x] Verify quick answer and deep ack + DM link end to end.

### Phase 7 — deployment and docs

- [x] Add `deep_research.launch.py`; optionally include from `pyride.launch.py`.
- [x] Document the Python environment and `colcon build` steps.
- [x] Update `docs/AGENTS.md` with the persistence parameter and ROS 2 node layout.
- [x] Update `behaviour_programming_primer.md` / `custom/README.md` with the new customs.
- [x] Add a deployment note for `public_base_url` and the web UI service.

---

## 13.1 Review hardening (2026-12-06)

An independent adversarial review (`nvidia/z-ai/glm-5.3-flash`) produced
2 HIGH, 6 MEDIUM, and 10 LOW findings. Every finding was verified against the
code before fixing; there were no refuted findings.

- **F1 HIGH — quick deadline**: `quick_timeout_s` was stored but unused. Quick
  jobs now run under `asyncio.wait_for(..., timeout=quick_timeout_s)` and publish
  `research.failed` with `TIMEOUTERROR` on expiry.
- **F2 HIGH — submit TOCTOU**: duplicate and per-user checks read state before
  the classification await. Both are re-checked after the await and before the
  job is enqueued; concurrent duplicate/per-user tests pin the behaviour.
- **F3 MEDIUM — unbounded jobs / dead TTL**: terminal `_jobs` and
  `_status_cache` entries are lazily evicted after `request_ttl_s`.
- **F4 MEDIUM — cross-thread status read**: node status queries now marshal
  through `manager.status_async` on the asyncio loop.
- **F5 MEDIUM — unauthenticated notify injection**: PyRIDE now requires
  `AsyncNotificationManager.expect(request_id, notify)` before delivery; the
  stored spec selects channel/target and unsolicited `NodeStatus` notify blocks
  are ignored. `research_request` registers the expectation before publishing.
  Residual limitation: an attacker that knows an outstanding request id could
  spoof notification content, but not channel/target; full content signing was
  deferred.
- **F6 MEDIUM — dedupe before delivery**: failed sends remove the dedupe mark in
  both the manager and the OTP path, so a redelivered terminal/envelope can retry.
- **F7 MEDIUM — raw alias outranked mapping**: mapped `DiscordUserMap` targets
  are resolved first. *(Superseded 2026-12-06 by §13.2 F1: the raw-alias fallback
  was removed entirely; unmapped/missing mapped targets return `None`.)*
- **F8 MEDIUM — anonymous cap collapse**: an absent client identity no longer
  consumes a shared per-user slot.
- **F9 LOW — ack before enqueue**: the queue slot is reserved before the
  `research.accepted` payload is published.
- **F10 LOW — no-op ternary**: simplified to `path_override=job.mode`.
- **F11 LOW — duplicate cancel publish**: `cancel()` is pure; the node's
  future-result path owns publication.
- **F12 LOW — phantom type**: `research.error` removed from the PyRIDE client.
- **F13 LOW — quick persisted mismatch**: `quick` is rejected from
  `persist_paths` at startup, keeping the policy single-sourced.
- **F14 LOW — dropped options/deadline**: documented as reserved protocol fields
  and removed from the PyRIDE request surface.
- **F15 LOW — progress phase throttle**: `phase()` now honours
  `progress_interval_s`.
- **F16 LOW — cancellation opt-in**: `research_request` accepts
  `notify_on_cancel` and forwards it.
- **F17 LOW — dropped session delivery**: a failed listener enqueue is logged.
- **F18 LOW — unbounded shutdown join**: the Discord bot thread join is bounded
  at 5 s.

Validation: `deep_research_ros` 31 tests, PyRIDE 298 tests, compileall, colcon
build, and a runtime quick/deep smoke with a persisted deep report and no quick
library row.

---

## 13.2 Second review hardening (2026-12-06)

A second full adversarial review produced 2 HIGH, 15 MEDIUM, and 9 LOW findings.
All were verified against the code; none were refuted.

- **F1 HIGH — OTP raw-alias fallback**: `get_user_by_name` now resolves only
  explicit `DiscordUserMap` targets and returns `None` when a mapped member is
  absent. A raw alias can no longer match an attacker-controlled username.
- **F2 HIGH — expectation race**: `AsyncNotificationManager` guards `_expected`
  and `_seen` with locks; `_expected_for` no longer iterates a live OrderedDict
  outside a lock.
- **F3 MEDIUM — status for queued quick jobs**: `status()` synthesizes
  `research.status` from the live job state and no longer caches progress
  payloads.
- **F4 MEDIUM — submit/shutdown race**: `submit()` re-checks `_closed` after the
  classifier await before enqueueing.
- **F5 MEDIUM — unbounded terminal jobs**: terminal `_jobs` are hard-capped at
  256 (oldest completed first) in addition to TTL eviction.
- **F6 MEDIUM — timeout budget mismatch**: pre-classification is bounded by
  `min(30s, quick_timeout_s)`; a quick job's deadline starts at submit and
  includes classification/queue wait. The PyRIDE client adds 5 s headroom.
- **F7 MEDIUM — stale expectations**: only sophisticated/auto requests register
  an expectation; quick completion, rejection, and notification-free failures
  call `forget`.
- **F8 MEDIUM — late callbacks**: `research_request` has a `_done` guard;
  late NodeStatus/timeout callbacks cannot double-complete.
- **F9 MEDIUM — timer armed after publish**: the timer is armed before publish
  and guarded by `_done`; an inline cached completion cannot leave it running.
- **F10 MEDIUM — Discord online bool**: `_discord_online` uses the boolean
  `is_online` property instead of falling back to stale `is_running`.
- **F11 MEDIUM — Discord length cap**: DM formatting is bounded to 1900 chars.
- **F12 MEDIUM — numeric Discord IDs inbound**: message routing matches the
  author id as well as username against `DiscordUserMap`.
- **F13 MEDIUM — OTP exception retry**: dispatch exceptions remove the
  `_discord_seen` mark so a redelivered signed envelope can retry.
- **F14 MEDIUM — archive fallback answer**: the generic manager copies a deep
  completion's bounded `answer_markdown` fallback into the notification message.
- **F15 MEDIUM — force_path url_source**: `_dispatch_classified` handles
  `QueryPlan.url_source` and dispatches the URL path.
- **F16 MEDIUM — oversize commands**: `parse_request` rejects commands over
  64 KiB and caps options/client/notify payloads.
- **F17 MEDIUM — quick failure notifications**: quick failures/cancellations no
  longer carry generic notify/notification blocks; the waiting workflow handles
  them.
- **F18 LOW — registry version**: invalid version values default to 1.
- **F19 LOW — unused config fields**: the node rejects
  `integration.ros2.enabled: false` and uses `config_path` as a default-path
  fallback.
- **F20 LOW — standalone cache TTL**: status entries carry their own expiry and
  duplicate rejected/unclear requests return the cached terminal payload.
- **F21 LOW — cancel/status version**: both parsers enforce the protocol version
  and bounded request ids.
- **F22 LOW — missing-manager errors**: node errors use the parsed request id.
- **F23 LOW — string booleans**: notify flags are normalized in both the custom
  and the manager (`"false"`, `0`, `"no"` → false).
- **F24 LOW — dispatcher return**: `dispatch_intention` fails when
  `play_or_queue_action` returns false.
- **F25 LOW — request id/priority validation**: request ids are stripped and
  bounded; parsed priority is clamped to 1..127.
- **F26 LOW — stale docs**: `persist=None` default and `persist_paths` policy
  documented.

Validation: `deep_research_ros` 42 tests, PyRIDE 315 tests, compileall, colcon
build, and a runtime quick/deep smoke with a persisted deep report and no quick
library row.

---

## 14. File-change map

| Repo / file | Change |
|---|---|
| `deep_research/agent.py` | `persist` parameter; skip archive when false; set report metadata. |
| `deep_research/config.py` | Optional `integration.ros2` config block. |
| `deep_research/state.py` | Optional `Report.artifact_id`/`persisted`. |
| `deep_research/docs/ROS2_INTEGRATION_PLAN.md` | This plan. |
| `ros2_ws/src/deep_research_ros/` | New ament_python package: protocol, job manager, progress, node, launch, tests. |
| `ros2_ws/src/pyride/scripts/custom/research_request.py` | New custom: ROS 2 request/response client. |
| `ros2_ws/src/pyride/scripts/custom/research_cancel.py` | Optional companion cancel custom. |
| `ros2_ws/src/pyride/scripts/custom/resolve_intention.py` | New generic intention resolver. |
| `ros2_ws/src/pyride/scripts/custom/dispatch_intention.py` | New generic intention dispatcher. |
| `ros2_ws/src/pyride/scripts/async_notify.py` | New generic notification manager (`NotificationRequest`, dispatch, dedupe, fallback). |
| `ros2_ws/src/pyride/scripts/notify_channels.py` | New channel adapters: Discord DM, speech, webhook, log (optional Discord channel). |
| `ros2_ws/src/pyride/scripts/signed_notify.py` | Extracted signed-envelope verifier for the guard OTP path (or helpers in `async_notify.py`). |
| `ros2_ws/src/pyride/scripts/nodemsg_manager.py` | Route verified OTP delivery through `AsyncNotificationManager.dispatch`; keep trusted-source gate. |
| `ros2_ws/src/pyride/scripts/mind.py` | Register the notification manager and channel adapters. |
| `ros2_ws/src/pyride/scripts/services/discord_messenger.py` | Add channel-send helper if `discord_channel` adapter is implemented; preserve DM `delete_after`. |
| `ros2_ws/src/pyride/scripts/intentions.json` | New generic intent registry. |
| `ros2_ws/src/pyride/scripts/discord_bot.json` | Intention branch + research behaviours. |
| `ros2_ws/src/pyride/tests/` | Tests for new customs, notification manager, channel adapters, OTP consolidation. |
| `ros2_ws/src/pyride/docs/behaviour_programming_primer.md` | Document new customs. |
| `ros2_ws/src/pyride/scripts/custom/README.md` | Document new customs. |
| `deep_research/docs/AGENTS.md` | Document `persist` and ROS node. |
| `deep_research/config.example.yaml` | Add the optional integration block. |
| `deep_research/deploy/` | Note the web UI link base / service dependency. |

`pyride_common_msgs` is unchanged: `NodeMessage` and `NodeStatus` already carry the
required fields.

---

## 15. Open questions / decisions requested

These are the decisions where a small choice changes the implementation. Recommended
defaults are marked.

1. **ROS 2 node location**: new `deep_research_ros` package under `ros2_ws/src`
   (**recommended**) vs a module inside the `deep_research` repo launched via a wrapper
   vs a script inside `pyride`. Recommendation: separate package.
2. **Python environment**: dedicated ROS venv with `deep_research` installed
   (**recommended**) vs system ROS Python vs a `PYTHONPATH` shim. This affects launch
   and deployment.
3. **Quick persistence scope**: should quick skip the library only for ROS 2 requests
   (**recommended**) or globally for the CLI too? Global is a behaviour change; ROS-only
   is safer.
4. **Link base URL**: what host/path will the Discord user open? e.g.
   `http://jetpack2:8080/research/#/report/<run_id>` vs `http://127.0.0.1:8080`.
   Also: in `multi_user` mode, the link needs a session; should the node mint a
   share token, or is a login acceptable?
5. **Notification channels**: which adapters are in the first cut? Discord DM + log
   (**recommended**) vs also speech/webhook/Discord channel. The manager is
   channel-agnostic; the adapters can be added incrementally. Default channel for
   research: `discord_dm`.
6. **Intention registry location**: `scripts/intentions.json` (**recommended**) vs
   `discord_bot_knowledge.json` vs a separate KB file. A shared file keeps it reusable.
7. **Which paths persist**: `deep`, `academic`, `applied`, `url_source`
   (**recommended**) vs only `deep`/`academic`. `applied` fetches blog artifacts, so it
   is sophisticated.
8. **Concurrency policy**: 2 concurrent jobs globally + 1 per user (**recommended**) vs
   reject when busy vs unbounded queue.
9. **NodeMessage authentication**: none for the trusted ROS domain (**recommended first
   cut**) vs a shared-secret/HMAC field. Add later if the graph is untrusted.
10. **Progress messages**: disabled for Discord by default (**recommended**) vs periodic
    edits/messages. Progress is still useful in logs.
11. **Guard OTP consolidation**: do it now (**recommended**, but keep the security gate
    and tests) vs leave the OTP path untouched and only share channel adapters later.
    The minimal version routes verified OTP delivery through
    `AsyncNotificationManager.dispatch` without changing verification.
12. **Generic notification type**: keep service-specific terminal types (`research.completed`)
    with a generic `notify`/`notification` block (**recommended**) vs also introduce a
    shared `job.completed` type. The manager is type-agnostic either way.

---

## 16. Risks and mitigations

| Risk | Mitigation |
|---|---|
| LLM classifier adds latency before the ack | Use the intention resolver’s `mode` when available; keep a short classifier timeout; default to deep on failure. |
| NodeStatus completion is lost | The report is in the library; the global notification manager logs; add `research.status` polling or a retry/status query later. |
| Discord session eviction kills the waiter | Global `AsyncNotificationManager` is owned by `Mind`, not the session. |
| Requested channel unavailable | Fall back to `log` (or a configured fallback) and log the notification id/status; the report/link remains in the library. |
| Generic notification manager receives unrelated NodeStatus | It parses only payloads with a valid `notify` + `notification`; it never logs or acts on other status bodies. |
| OTP consolidation weakens security | Keep HMAC verification before dispatch, trusted-source gate, expiry/duplicate rejection, and the existing OTP regression tests. |
| Node restart loses in-memory jobs | Deep research checkpoints already exist; future work can restore/reconcile. Document that a restart requires retry. |
| Duplicate NodeMessage / duplicate notification | `request_id` idempotency in the node; `(source, request_id/notification id, status)` dedupe in the notification manager. |
| NodeMessage spoofing | Validate and rate-limit; optional HMAC/shared secret for production. |
| Webhook notification SSRF | Validate `http(s)` and apply a timeout; add a private-host allowlist/denylist for untrusted deployments. |
| Notification delivery blocks NodeStatus thread | Discord DM schedules on the bot loop; webhook uses a bounded worker/queue with a timeout; speech is single-flight best effort. |
| Link requires login in multi-user mode | Decide share-token vs login; document the limitation. |
| Quick answer too large for NodeStatus/Discord | Cap at 32 KiB; PyRIDE `send_message` chunks at 1800; fallback summary. |
| Archive failure for deep | `persisted=false` + truncated fallback answer + warning; never leave the user empty-handed. |
| Custom never completes | `research_request` completes after ack/quick completion; timer/timeout failure path; `fini()` cleanup. |
| Same custom tag in one Action | Put `research_request` in its own Action; do not call it twice in one Action. |
| Blocking in `run()`/callback | Publish/register/return; never wait inside `run()`; status callbacks only parse/store. |

---

## 17. Recommended first-cut scope

If we want the smallest reviewable implementation first:

1. Add `persist` to `run_research` (quick no archive).
2. Build the `deep_research_ros` node with `quick` + `deep` only (defer academic/applied
   to the existing mode enum; they work but are not the first test target).
3. Add `research_request` custom + generic `AsyncNotificationManager` with
   `DiscordDMChannel` and `LogChannel`.
4. Add `resolve_intention` + `intentions.json` with `research`/`chat`.
5. Wire the Discord workflow.
6. Test quick inline, deep ack + DM link, duplicate/idempotency, and a `log` channel
   delivery to prove channel-agnosticism.
7. Consolidate the verified OTP path through `AsyncNotificationManager.dispatch`
   (security gate unchanged).

This keeps the first PR reviewable while leaving the protocol and registry extensible for
academic/applied/url_source and non-Discord workflows.

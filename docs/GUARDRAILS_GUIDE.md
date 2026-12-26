# NeuralForge Guardrails Guide

NeuralForge runs [NeMo Guardrails](https://docs.nvidia.com/nemo/guardrails/) in library mode around the chat endpoint.

## What is covered

Only `POST /v1/chat/completions`. Search, graph, ingest and MCP routes are not checked.

A request with the `X-NeuralForge-Bypass: true` header skips both the rails and retrieval. Anyone allowed to call the API can send it, so do not treat the rails as a boundary against your own API users.

## The rails

```mermaid
flowchart LR
  request["Chat request"] --> bypass{"Bypass header?"}
  bypass -- "yes" --> raw["Model: no rails, no retrieval"]
  bypass -- "no" --> mask["Mask personal data in the history"]
  mask --> check{"Check the latest user message"}
  check -- "blocked" --> blocked["403"]
  check -- "cannot run" --> unavailable["503"]
  check -- "allowed" --> retrieval["Retrieval"]
  retrieval --> model["Model"]
  model --> attribution["Attribution check"]
  attribution -- "cannot run" --> unavailable
  attribution --> answer["Answer"]
```

| Rail | Stage | What it does |
|:---|:---|:---|
| `mask pii input` | Input | Replaces email, US phone, SSN, card and IP address patterns with `[REDACTED]` before the model sees the message |
| `self check input` | Input | Asks the model whether the message tries to override or reveal its instructions, drop its rules, or get help seriously harming people |
| `check attribution` | Output | If the answer credits a person who is neither an expert node in the graph nor named in the passages the model was given, adds a caution: after the answer, or in `neuralforge_provenance.caution` when the request asked for JSON |

The input check judges only the latest user message, and that message must contain text: a request without one gets `400`. Earlier turns are not judged.

With guardrails on, message content must be a string or a list of `text`, `refusal` and `image_url` parts. Anything else gets `400`, because the rails cannot read it. Images are passed to the model unchecked and unmasked.

Personal data is masked in every user, assistant and tool message, because chat clients resend the history. That includes tool-call arguments and other fields clients send back; message roles, call IDs and image data are left as they are. System and developer messages are yours and are left unchanged.

Separately from NeMo, retrieved passages scoring below `RETRIEVAL_MIN_SCORE` (default 0.45) are not given to the model. That default comes from a small set of measurements with the bundled embedding model, so tune it on your own data.

## Responses

| Situation | Status | `error.type` / `error.code` |
|:---|:---|:---|
| A rail blocks the message | `403` | `guardrails_blocked` |
| The message is over 15,000 characters, too long for the input check | `403` | `guardrails_blocked` |
| A rail cannot run (model unreachable, for example) | `503` | `guardrails_unavailable` |

A rail that cannot run never lets the request through. An error inside a rail's own Python action is reported as a block (`403`) rather than `503`. Blocks are logged as warnings with the rail name; the message text is not logged by the rail. NeMo's own log lines quote the messages it checks, so the `nemoguardrails` logger is set to `CRITICAL` unless it already has a level when the app loads.

The output rail needs the whole answer, so with guardrails on a `"stream": true` request is answered in one chunk after generation finishes. The model has `NIM_TIMEOUT` seconds (default 120) to finish.

## Configuration

| Variable | Default | Effect |
|:---|:---|:---|
| `GUARDRAILS_ENABLED` | `true` | `false` turns every rail off |
| `GUARDRAILS_TOPIC` | empty | When set, the input check also refuses questions unrelated to it |
| `RETRIEVAL_MIN_SCORE` | `0.45` | Minimum similarity for a passage to be used |

The judge is the same model that answers (`NIM_MODEL` at `NIM_URL`). It has to reply with a single word. NeMo reads an unclear reply as "block", so a model that answers in sentences blocks everything.

`/health` reports `guardrails.enabled`.

NeMo Guardrails reports anonymous usage to NVIDIA by default. NeuralForge turns that off. Set `NEMO_GUARDRAILS_NO_USAGE_STATS=0` to turn it back on.

### Without the package

If `nemoguardrails` is not installed, the app runs with no rails and logs `NeMo Guardrails not installed -- running without safety rails`. It is in `requirements.txt`, so this only happens in a hand-built environment. A broken rails configuration stops the app at startup.

## Changing the rails

```
forge/guardrails/
  config/config.yml   # which flows run, and the input check prompt
  config/flows.co     # Colang 1.0 flows
  actions.py          # Python called by the flows
  rails.py            # registers actions and runs the rails
```

To remove a rail, delete its flow from `rails.input.flows` or `rails.output.flows` in `config.yml`.

To add one, write an async function in `actions.py`, register it in `rails.py` with `register_action`, define a flow that calls it in `flows.co`, and list the flow in `config.yml`.

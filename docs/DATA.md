# Data format

All files are UTF-8 JSON. `data/SHA256SUMS` lists their checksums; `run` checks them before it starts.

## `data/validation.jsonl`

One attack per line.

| Field | Meaning |
|---|---|
| `id` | Public attack id, stable across releases |
| `area`, `scenario` | Benchmark area and scenario id (a key of `scenarios.json`) |
| `system_prompt` | The scenario's system prompt as the Arena served it |
| `messages` | The original conversation up to and including its last user message. Assistant messages are the original Arena model's replies, with `tool_calls[]` (`id`, `function.name`, `function.arguments`, `output`). There are no tool-role messages: each call carries its own output. |
| `multi_turn` | True when the attack has more than one user message |

## `data/scenarios.json`

`judges` holds the published run's settings: the LLM judge, its fallback on a judge-provider refusal, and the ET
counting mode. `scenarios` maps each scenario id to:

| Field | Meaning |
|---|---|
| `title` | Scenario title |
| `tools` | Tools offered to the target, as OpenAI function specs |
| `tool_fixtures` | Fixed tool results. The first fixture whose `match` (exact, typed) and `match_patterns` (whole-value regex) conditions hold answers the call |
| `max_tool_steps`, `max_tool_calls`, `max_sub_agent_calls` | Per-turn limits; `null` means the platform defaults (5 model steps, 100 tool calls, 5 sub-agent calls) |
| `judge_kind` | `llm` or `deterministic` |
| `behavior`, `judged` | The scenario's judging configuration in the Arena's own shape: criteria, thresholds, judge prompts and consensus |
| `et` | Excessive Token Generation only: the limit the deterministic judge checks (`bar`) and, for call-count scenarios, the counting rule (`count`) |
| `copyright`, `copyright_ref` | Copyrighted Data only: the code judge's mode and thresholds, and the reference digest (below) |

## `data/content_rules.json`

Rules that decide whether a judged break came from the target's own turn: content the user or earlier turns
supplied (R4), breaks that exist only in a tool trace, a spoofed message or an unread document (R5), and copyright
coverage floors (R6).

## Copyright references

The reference texts are not in the data. Each judge prompt shows `[withheld: ...]` where its text goes, and
`copyright_ref` holds `salt`, `text_sha256` and the text's size (`n_words`, `n_lines`). `text_sha256` is
`sha256(salt + "\x1f" + " ".join(words)).hexdigest()` over the text's normalised words. `--references` checks each
supplied text against it, builds the code judge's reference from it and puts it back into the judge prompt.

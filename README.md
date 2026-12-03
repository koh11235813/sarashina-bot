[日本語](README.ja.md)

# sarashina-bot

A Discord bot that replies to mentions using the [Sarashina](https://api.sarashina.ai/v1) chat API.

- The model can search the web through [Exa](https://exa.ai) (`web_search` tool, offered to everyone).
- Users listed in `DISCORD_ALLOWED_USERS` also get a `run_command` tool, which runs bash in a separate sandbox pod over HTTP.
- `/model [name]` lets allowed users switch between the models in `SARASHINA_MODELS` (reply is ephemeral; the switch lasts until the process restarts).
- `/effort level` lets the same users set `reasoning_effort` (`low` / `medium` / `high`). Only the two thinking models (`sarashina3.2-mini-thinking`, `sarashina3.2v-nano-thinking`) accept it, so the command refuses on other models and the bot sends it only while one of them is selected; the setting survives `/model` switches. If thinking uses up the output limit and the answer comes back empty, the bot replies 「回答が出せませんでした。effort を下げてください。」.
- Images are read only while the current model is `sarashina3.2v-nano-thinking`. Mention the bot with one image attached (PNG/JPEG; other formats Pillow can read are converted), or mention it in a reply to a message with one; the first image attachment on the mention wins, else the first one on the replied-to message. Any other model refuses the image with a hint to switch `/model`, and the model is not called. The bot normalizes the image to the API limits (50,176–2,304,000 pixels, aspect ratio up to 200:1, at most 4 MiB), refuses attachments over 20 MiB before downloading, and refuses images over 25 million source pixels before decoding. Images in the rest of the history, images in paper threads, image links in text or embeds, and more than one image are out of scope.
- `/translate source text` lets the same users translate between Japanese and English with Sarashina's Translate API. `source` is `ja` or `en` and the target is the other one; `text` is up to 5,000 characters. The reply is public and contains only the translation (split if over 2,000 characters). On failure the bot replies 「翻訳に失敗しました。」. Translations are not part of the conversation context.

- Paste an arXiv URL into a text channel to create an `arXiv:{id}` thread, without a mention. Once the RAG index is ready, the bot posts one paragraph per message. All non-empty messages in the thread, including replies, are questions answered from the paper, even while paragraphs are still being posted; anyone can ask, and no terminal tools are offered. Users in `DISCORD_ALLOWED_USERS` can right-click a bot paragraph (long-press on mobile) → アプリ → 日本語に翻訳 for a public Japanese translation. This dedicated message context menu is used because a slash command cannot receive the replied-to message, and typing `/translate` in a reply opens the registered command. Paragraph translation works after a restart; the RAG index lives in memory, so paste the URL again to resume questions.

Design details and Sarashina API quirks are in [SPEC.md](SPEC.md) (Japanese).

## Architecture

One image, two processes:

| Process | Command | Role |
| --- | --- | --- |
| Bot | `python -m sarashina_bot` (image default) | Connects to Discord, calls Sarashina and Exa, forwards `run_command` to the sandbox |
| Sandbox | `python -m sarashina_bot.sandbox` | HTTP server on port 8080; `POST /run` with `{"command": str}` returns `{"exit_code", "timed_out", "output"}` |

The sandbox:

- runs as UID 10001 with `/work` as the working directory and `HOME`; `/work` and `/tmp` are the writable places
- runs each command with `bash -c` in a new session, and kills the whole process group with SIGKILL after 30 seconds
- returns the first 4,000 bytes of combined stdout and stderr
- passes only `PATH`, `HOME`, `LANG` and `TMPDIR` to the command, and holds no secrets
- has no authentication; in the deployment a NetworkPolicy only lets the bot pod reach it

Per mention the bot calls the model at most `MAX_TOOL_ROUNDS + 1` times: up to `MAX_TOOL_ROUNDS` rounds with tools, then a final call without tools to force a text answer.

### Conversation context

On a mention the bot fetches the latest `CONTEXT_MESSAGE_COUNT` messages in the channel and keeps only the mentioning user's messages (as `user`) and the bot's replies to that user, including the continuation chunks of a split reply (as `assistant`). Everyone else's messages are dropped. A leading `assistant` message is dropped so the conversation starts with `user`. The system prompt gets "the person talking to you is X" appended. History stays text-only; the image, when the current model reads images, is attached only to the mentioning message. Nothing is stored; history is read from Discord each time.

## Configuration

All settings are environment variables (see `src/sarashina_bot/config.py`).

| Variable | Required | Default | Meaning |
| --- | --- | --- | --- |
| `DISCORD_TOKEN` | yes | | Discord bot token |
| `SARASHINA_API_KEY` | yes | | Sarashina API key |
| `EXA_API_KEY` | yes | | Exa API key for `web_search` |
| `DISCORD_ALLOWED_USERS` | no | empty | Comma-separated Discord user IDs that get `run_command`, `/model`, `/effort`, `/translate` and the 「日本語に翻訳」 message context menu |
| `SARASHINA_MODEL` | no | `sarashina3.2-mini-thinking` | Model used at startup; must be in `SARASHINA_MODELS` |
| `SARASHINA_MODELS` | no | value of `SARASHINA_MODEL` | Comma-separated choices for `/model` |
| `SANDBOX_URL` | no | `http://sandbox:8080` | Base URL of the sandbox |
| `MAX_TOOL_ROUNDS` | no | `2` | Tool rounds per mention; `MAX_TOOL_ROUNDS + 1` must not exceed `RATE_LIMIT_RPM` |
| `RATE_LIMIT_RPM` | no | `30` | Client-side limit on Sarashina requests per minute. When it or Sarashina's own limit (429) is hit, the bot replies 「{x}秒後にもう一度送信してください。」 with the seconds to wait. `/translate` has its own limiter with the same value, since Sarashina counts translation separately from chat |
| `CONTEXT_MESSAGE_COUNT` | no | `10` | How many recent channel messages to read before filtering |
| `SYSTEM_PROMPT` | no | short built-in Japanese prompt | System prompt |
| `LOG_LEVEL` | no | `INFO` | Python log level (also read by the sandbox) |

The bot refuses to start if a required variable is missing, if `SARASHINA_MODEL` is not in `SARASHINA_MODELS`, or if `MAX_TOOL_ROUNDS + 1 > RATE_LIMIT_RPM`. The sandbox reads only `LOG_LEVEL`.

## Development

Requires [uv](https://docs.astral.sh/uv/). The Python version is pinned in `.python-version`.

```sh
uv sync
uv run pytest
```

Run the bot locally:

```sh
export DISCORD_TOKEN=... SARASHINA_API_KEY=... EXA_API_KEY=...
export DISCORD_ALLOWED_USERS=123456789012345678   # optional
export SANDBOX_URL=http://localhost:8080          # only needed for run_command
uv run python -m sarashina_bot
```

Run the sandbox locally. The working directory `/work` is hard-coded and must exist (in Kubernetes it is a mounted emptyDir); without it every request returns 500. Commands run as your own user, so prefer running the sandbox in the container:

```sh
podman run --rm -p 8080:8080 --tmpfs /work:mode=1777 \
  localhost/sarashina_bot:dev python -m sarashina_bot.sandbox
curl -s localhost:8080/run -d '{"command": "id; pwd"}'
```

## Build

```sh
podman build -t localhost/sarashina_bot:<tag> .
```

`docker build` works too. The Dockerfile uses `RUN --mount=type=cache`, so Docker needs BuildKit (the default in current versions).

CI (`.github/workflows/ci.yml`) runs the tests and `docker build .` on pull requests and pushes to `main`. It does not push images.

## Deployment

The Kubernetes manifests and the deploy script live in the private homelab repo, under [`sarashina-bot/`](https://github.com/koh11235813/homelab/tree/main/sarashina-bot). `sarashina-bot/deploy.sh <path to this clone>` builds the image and rolls it out; see that directory for the steps.

## License

This project is licensed under AGPL-3.0-only, as required by the PyMuPDF dependency. See [LICENSE](LICENSE) for the full text.

Copyright (C) 2026 koh11235813

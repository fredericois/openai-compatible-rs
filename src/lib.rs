//! A blocking client for OpenAI-compatible model APIs.
//!
//! It (re-)detects the models a provider actually exposes by querying the
//! provider's `/models` endpoint, and streams chat completions — plain, or
//! tool-capable for an agentic loop. The OpenAI wire format is shared by
//! OpenAI itself and by many third-party providers, so the same calls work
//! for any OpenAI-compatible `base_url`.
//!
//! Everything here is *blocking* (`reqwest::blocking`), so callers must run
//! it off their main thread.

use serde::{Deserialize, Serialize};
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};

/// One entry of a `/models` response: the model's `id`, and — when the
/// provider reports it (vLLM and the like do; OpenAI's own API doesn't) —
/// its maximum sequence length in tokens.
#[derive(Debug, Deserialize)]
struct ModelEntry {
    id: String,
    #[serde(default)]
    max_model_len: Option<u64>,
}

/// The shape of an OpenAI-compatible `/models` response.
#[derive(Debug, Deserialize)]
struct ModelsResponse {
    data: Vec<ModelEntry>,
}

/// A model as detected from a provider's `/models` endpoint: its id plus,
/// when the provider reports one, its maximum sequence length in tokens
/// (the response's `max_model_len`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetectedModel {
    /// The model id sent to the provider's API.
    pub id: String,
    /// The model's max sequence length in tokens, when reported.
    pub max_model_len: Option<u64>,
}

/// Query `{base_url}/models` and return the models it advertises, each as a
/// [`DetectedModel`] (id plus `max_model_len` when the provider has one).
///
/// Sends `api_key` as a `Bearer` token when it's non-empty. Fails (with a
/// human-readable message) on a missing base URL, network errors, a non-2xx
/// response, or an unexpected body shape — callers treat a failure as
/// "detection unavailable" rather than fatal.
///
/// Blocking: run on a worker thread, never on the UI thread.
pub fn list_models(base_url: &str, api_key: &str) -> Result<Vec<DetectedModel>, String> {
    let base = base_url.trim();
    if base.is_empty() {
        return Err("provider has no base URL".to_string());
    }
    let url = format!("{}/models", base.trim_end_matches('/'));

    let mut request = reqwest::blocking::Client::new()
        .get(&url)
        .timeout(std::time::Duration::from_secs(10));
    if !api_key.trim().is_empty() {
        request = request.bearer_auth(api_key.trim());
    }

    let response = request.send().map_err(|e| format!("request failed: {e}"))?;
    let status = response.status();
    if !status.is_success() {
        return Err(format!("server replied with HTTP {status}"));
    }
    let body: ModelsResponse = response
        .json()
        .map_err(|e| format!("unrecognized response body: {e}"))?;
    Ok(body
        .data
        .into_iter()
        .map(|m| DetectedModel {
            id: m.id,
            max_model_len: m.max_model_len,
        })
        .collect())
}

/// The `text` field of an OpenAI-compatible `/audio/transcriptions` response.
///
/// Sends `wav` (a 16-bit PCM WAV encoding) as the `file` part of a
/// `multipart/form-data` body, along with the requested `model`, to
/// `{base_url}/audio/transcriptions`. The multipart body is built by hand so
/// no extra `multipart` dependency is pulled in.
///
/// Sends `api_key` as a `Bearer` token when non-empty. Fails (with a
/// human-readable message) on a missing base URL, a non-2xx response, or an
/// unexpected body shape. Blocking: run on a worker thread, never on the UI
/// thread.
pub fn transcribe(
    base_url: &str,
    api_key: &str,
    model: &str,
    wav: &[u8],
) -> Result<String, String> {
    let base = base_url.trim();
    if base.is_empty() {
        return Err("voice server has no base URL".to_string());
    }
    let url = format!("{}/audio/transcriptions", base.trim_end_matches('/'));

    let boundary = "----harnessguidictation";
    let body = build_transcription_multipart(boundary, model, wav);

    let mut request = reqwest::blocking::Client::new()
        .post(&url)
        .header(
            "Content-Type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(body)
        .timeout(std::time::Duration::from_secs(60));
    if !api_key.trim().is_empty() {
        request = request.bearer_auth(api_key.trim());
    }

    let response = request
        .send()
        .map_err(|e| format!("transcription request failed: {e}"))?;
    let status = response.status();
    if !status.is_success() {
        let text = response.text().unwrap_or_default();
        return Err(format!("transcription failed (HTTP {status}): {text}"));
    }

    #[derive(Debug, Deserialize)]
    struct TranscriptionResponse {
        #[serde(default)]
        text: String,
    }
    let parsed: TranscriptionResponse = response
        .json()
        .map_err(|e| format!("unrecognized transcription response: {e}"))?;
    Ok(parsed.text)
}

/// Builds the `multipart/form-data` body for a transcription request: a
/// `model` text field and the `file` part carrying the WAV bytes.
fn build_transcription_multipart(boundary: &str, model: &str, wav: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(wav.len() + 256);

    // `model` text field.
    out.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    out.extend_from_slice(b"Content-Disposition: form-data; name=\"model\"\r\n\r\n");
    out.extend_from_slice(model.as_bytes());
    out.extend_from_slice(b"\r\n");

    // `file` part (the WAV audio).
    out.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    out.extend_from_slice(
        b"Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n",
    );
    out.extend_from_slice(b"Content-Type: audio/wav\r\n\r\n");
    out.extend_from_slice(wav);
    out.extend_from_slice(b"\r\n");

    // Close the multipart body.
    out.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    out
}

// ---- Tool calling (the public surface) ----

/// One function a model may call: its name, a description of what it does
/// and when to use it, and the JSON schema of its parameters.
#[derive(Clone, Debug)]
pub struct FunctionSpec {
    /// The name the model calls the function by (callers match on it).
    pub name: String,
    /// When and how to use it, in the model's terms.
    pub description: String,
    /// The parameters as a JSON object schema (e.g.
    /// `{"type":"object","properties":{...},"required":[...]}`).
    pub parameters: serde_json::Value,
}

/// A tool offered to the model: a wrapper for a [`FunctionSpec`] (the
/// OpenAI-compatible format only has the `"function"` kind of tool).
#[derive(Clone, Debug)]
pub struct ToolSpec {
    pub function: FunctionSpec,
}

/// One tool call the model made in a reply: the call's `id` (correlating it
/// with the [`ToolMessage`] that feeds the result back), the called
/// function's name, and the raw JSON string of its arguments (parse it into
/// the function's parameters before running the function).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    /// The provider-assigned call id, echoed back on the result message.
    pub id: String,
    /// The called function's name.
    pub name: String,
    /// The call's arguments, as the JSON string the provider sent.
    pub arguments: String,
}

/// One message of a (tool-capable) chat completion request. `role` and
/// `content` cover the plain roles (`"system"`, `"user"`, `"assistant"`);
/// the optional fields cover tool calling: an `assistant` message carries
/// the calls it made, and a `"tool"` message (one per call, in the same
/// order) carries that call's `id` plus the result to feed back as
/// `content`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolMessage {
    /// `"system"`, `"user"`, `"assistant"`, or `"tool"`.
    pub role: String,
    /// The message's text (a `"tool"` message's is its result).
    pub content: String,
    /// The calls an `assistant` message made (`None` on every other
    /// message).
    pub tool_calls: Option<Vec<ToolCall>>,
    /// The call a `"tool"` message answers (`None` on every other message).
    pub tool_call_id: Option<String>,
}

/// One message of a `/chat/completions` request. Plain messages carry just
/// the `role` and `content`; tool-calling ones carry, in addition, the calls
/// an `assistant` message made, or — for a `"tool"` message — the id of the
/// call whose result its `content` is.
#[derive(Serialize)]
struct ChatMessage {
    role: String,
    content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<WireToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
}

/// The wire shape of a tool call (as an `assistant` message carries them).
#[derive(Serialize)]
struct WireToolCall {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: WireToolCallFunction,
}

#[derive(Serialize)]
struct WireToolCallFunction {
    name: String,
    /// The call's arguments, as a JSON string (the provider's format).
    arguments: String,
}

/// The wire shape of a tool offered in the request (`type` is fixed to
/// `"function"` — the only kind the format has).
#[derive(Serialize)]
struct WireTool {
    #[serde(rename = "type")]
    kind: &'static str,
    function: WireFunction,
}

#[derive(Serialize)]
struct WireFunction {
    name: String,
    description: String,
    parameters: serde_json::Value,
}

/// How a turn's reasoning is controlled on the wire:
///
/// * [`ReasoningControl::Effort`] — the OpenAI-style `reasoning_effort`
///   parameter, for providers that accept it.
/// * [`ReasoningControl::ChatTemplateKwargs`] — vLLM's
///   `chat_template_kwargs` passthrough, for servers whose request
///   validation rejects the effort value their chat template actually
///   honours (e.g. "off"): the top-level parameter never reaches the
///   template, the kwarg does.
/// * [`ReasoningControl::EffortAndKwargs`] — both shapes with the same
///   value: providers that honour the top-level parameter see it, and
///   template-driven servers (the LAN ones, whose template never receives
///   the top-level parameter) see the kwarg.
#[derive(Debug, PartialEq)]
pub enum ReasoningControl {
    Effort(String),
    ChatTemplateKwargs(serde_json::Value),
    EffortAndKwargs(String, serde_json::Value),
}

#[derive(Serialize)]
struct ChatCompletionRequest {
    model: String,
    messages: Vec<ChatMessage>,
    /// Whether the reply comes back as a stream of chunks.
    stream: bool,
    /// How much reasoning the model should spend before answering (a
    /// reasoning-models parameter). Omitted (`None`) to leave it to the
    /// provider's default, so non-reasoning models are never sent it.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<String>,
    /// Template passthrough (vLLM's `chat_template_kwargs`); omitted when
    /// unset so other providers never see it. Sent instead of
    /// `reasoning_effort` when [`ReasoningControl`] says so.
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<serde_json::Value>,
    /// The tools the model may call; `None` on a plain completion.
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<WireTool>>,
    /// Asks the server to report token usage in the stream's final chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<StreamOptions>,
}

/// The `stream_options` object: currently only whether to include token
/// usage in the final chunk.
#[derive(Serialize)]
struct StreamOptions {
    include_usage: bool,
}

/// Token usage as reported by the provider in a stream's final chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct Usage {
    /// Tokens in the prompt — i.e. the whole context sent with the request.
    #[serde(default)]
    pub prompt_tokens: usize,
    /// Tokens the model generated.
    #[serde(default)]
    pub completion_tokens: usize,
    /// The provider's own total, when it reports one (0 otherwise).
    #[serde(default)]
    pub total_tokens: usize,
}

/// The `delta` field of a streaming chunk: the piece of reply text it
/// carries. Every piece is optional and defaulted — most providers omit
/// whichever isn't present, and reasoning models (notably) null out `content`
/// while the model is still in its reasoning phase.
#[derive(Default, Deserialize)]
struct StreamDelta {
    #[serde(default)]
    content: Option<String>,
    /// The model's reasoning/thinking, streamed ahead of the answer. vLLM
    /// (and some others) name this field `reasoning`, but it was formerly
    /// `reasoning_content` — the alias reads either so a server on the old
    /// name doesn't silently drop the reasoning.
    #[serde(default, alias = "reasoning_content")]
    reasoning: Option<String>,
    /// The pieces of the tool calls the model is making, each keyed by its
    /// `index`: the first fragment of a call carries its `id` and the
    /// function's `name`, and the `arguments` (a JSON string) build up in
    /// subsequent fragments.
    #[serde(default)]
    tool_calls: Option<Vec<ToolCallFragment>>,
}

/// One element of a streaming `delta.tool_calls`: the next piece of the
/// call at `index`.
#[derive(Deserialize)]
struct ToolCallFragment {
    #[serde(default)]
    index: usize,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<ToolCallFunctionFragment>,
}

#[derive(Default, Deserialize)]
struct ToolCallFunctionFragment {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

#[derive(Deserialize)]
struct StreamChoice {
    #[serde(default)]
    delta: StreamDelta,
}

/// The JSON shape of one `data:` line of a streaming reply. The final chunk
/// of some streams has no choices at all, so it's defaulted; that final
/// chunk is also where the token `usage` rides when asked for.
#[derive(Deserialize)]
struct StreamChunk {
    #[serde(default)]
    choices: Vec<StreamChoice>,
    #[serde(default)]
    usage: Option<Usage>,
}

/// One piece of a streaming completion, reported over a channel as the reply
/// arrives: zero or more `Delta`s (in order), then exactly one terminal
/// event — `Done` or `Error`.
#[derive(Debug, PartialEq, Eq)]
pub enum StreamEvent {
    /// A piece of the model's reasoning/thinking, streamed before its answer
    /// (present only for reasoning models), in the order it arrived.
    Reasoning(String),
    /// A piece of the reply text, in the order it arrived.
    Delta(String),
    /// The model started a tool call: the called function's name, reported
    /// as soon as it is known (the call's arguments may still be streaming).
    ToolCallStarted(String),
    /// A piece of a tool call's JSON arguments as it streams in, keyed by
    /// the call's fragment index, in arrival order.
    ToolCallDelta { index: usize, arguments: String },
    /// The model's completed tool call (id, name, JSON arguments), reported
    /// once per call when the stream ends successfully, in call order.
    ToolCall(ToolCall),
    /// The reply finished successfully; no more events follow.
    Done,
    /// The stream failed (before or mid-reply); no more events follow.
    Error(String),
}

/// The state accumulated over one streaming reply: whether it produced
/// anything at all (text, reasoning, or tool calls), the reply's content so
/// far, and the in-flight tool calls, keyed by their stream `index`.
#[derive(Default)]
struct StreamState {
    sent: bool,
    content: String,
    calls: Vec<CallAccumulator>,
    /// The token usage from the stream's final chunk, when reported.
    usage: Option<Usage>,
}

impl StreamState {
    /// The turn's outcome once the stream has ended: the reply's content and
    /// the completed tool calls, in order (a call's `id` and `name` default
    /// to empty when a provider oddly never sent them).
    fn into_turn(self) -> (String, Vec<ToolCall>) {
        let calls = self
            .calls
            .into_iter()
            .map(|c| ToolCall {
                id: c.id.unwrap_or_default(),
                name: c.name.unwrap_or_default(),
                arguments: c.arguments,
            })
            .collect();
        (self.content, calls)
    }
}

/// One in-flight tool call: the pieces of it that have streamed so far.
#[derive(Default)]
struct CallAccumulator {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
}

/// Stream a chat completion from `{base_url}/chat/completions`, reporting
/// the reply to `on_event` as it arrives: `Reasoning` events (when the model
/// is a reasoning model) ahead of a `Delta` per piece of answer text, then a
/// final `Done` — or a single `Error` describing what went wrong.
///
/// `messages` are owned `(role, content)` pairs in order (e.g.
/// `("user", …)`, `("assistant", …)`), sent as-is so the model sees the full
/// history; owned (not borrowed) so the request is self-contained and safe
/// to run on a worker thread that outlives the UI.
///
/// Fails (as the terminal `Error`) on a missing base URL, an empty model, a
/// network error, a non-2xx response, a broken stream, or a reply without
/// any text. A non-2xx reply includes the server's body in the message when
/// it has one. Callers treat a failure as "unavailable" rather than fatal.
///
/// `on_event` runs on the worker thread, so it's the place to wake the UI
/// (e.g. request a repaint) — after forwarding the event, never before.
///
/// Blocking, and long-running (it reads the stream until it ends): run on a
/// worker thread, never on the UI thread.
pub fn chat_completion_stream(
    base_url: &str,
    api_key: &str,
    model: &str,
    messages: &[(String, String)],
    reasoning: Option<ReasoningControl>,
    on_event: impl Fn(StreamEvent) + Send + 'static,
) {
    let messages: Vec<ChatMessage> = messages
        .iter()
        .map(|(role, content)| ChatMessage {
            role: role.clone(),
            content: content.clone(),
            tool_calls: None,
            tool_call_id: None,
        })
        .collect();
    match stream_reply(
        base_url,
        api_key,
        model,
        messages,
        None,
        reasoning,
        &on_event,
        &AtomicBool::new(false),
    ) {
        Ok(_) => on_event(StreamEvent::Done),
        Err(err) => on_event(StreamEvent::Error(err)),
    }
}

/// Stream one turn of an agentic (tool-capable) completion from
/// `{base_url}/chat/completions`: like [`chat_completion_stream`], but with
/// `tools` offered to the model and messages that may carry the assistant's
/// earlier tool calls and the `"tool"` results for them ([`ToolMessage`]).
///
/// Events as the turn arrives: `Reasoning` and `Delta` pieces, a
/// `ToolCallStarted` when a call's name first appears, then — if the stream
/// ends successfully — a `ToolCall` per call (in order) and a final `Done`;
/// or a single `Error` describing what went wrong (same failure modes as
/// [`chat_completion_stream`], plus "empty reply" only when the turn
/// produced neither text nor tool calls).
///
/// Returns the turn's outcome on success: its reply text, the completed
/// tool calls (empty when the model answered without calling a tool — for
/// an agent loop, the turn to end on), and the token usage the provider
/// reported (when it reported any), or an error.
///
/// `on_event` runs on the worker thread, so it's the place to wake the UI
/// (e.g. request a repaint) — after forwarding the event, never before.
///
/// Blocking, and long-running (it reads the stream until it ends): run on
/// a worker thread, never on the UI thread.
// The argument list mirrors the fields of the wire request, so it stays flat
// rather than being shuffled through a struct.
#[allow(clippy::too_many_arguments)]
pub fn chat_completion_tools_turn(
    base_url: &str,
    api_key: &str,
    model: &str,
    messages: &[ToolMessage],
    tools: &[ToolSpec],
    reasoning: Option<ReasoningControl>,
    on_event: impl Fn(StreamEvent) + Send + 'static,
    cancel: &AtomicBool,
) -> Result<(String, Vec<ToolCall>, Option<Usage>), String> {
    let messages: Vec<ChatMessage> = messages
        .iter()
        .map(|m| ChatMessage {
            role: m.role.clone(),
            content: m.content.clone(),
            tool_calls: m.tool_calls.as_ref().map(|calls| {
                calls
                    .iter()
                    .map(|c| WireToolCall {
                        id: c.id.clone(),
                        kind: "function",
                        function: WireToolCallFunction {
                            name: c.name.clone(),
                            arguments: c.arguments.clone(),
                        },
                    })
                    .collect()
            }),
            tool_call_id: m.tool_call_id.clone(),
        })
        .collect();
    // `None` (rather than an empty list) on a turn with no tools, so the
    // field is omitted from the request entirely — some providers reject it
    // otherwise.
    let tools_wire = (!tools.is_empty()).then(|| {
        tools
            .iter()
            .map(|t| WireTool {
                kind: "function",
                function: WireFunction {
                    name: t.function.name.clone(),
                    description: t.function.description.clone(),
                    parameters: t.function.parameters.clone(),
                },
            })
            .collect()
    });

    match stream_reply(
        base_url,
        api_key,
        model,
        messages,
        tools_wire,
        reasoning,
        &on_event,
        cancel,
    ) {
        Err(err) => {
            // A user cancel is not a server error: skip the event so the UI
            // doesn't flash a failure toast for it.
            if !cancel.load(Ordering::Relaxed) {
                on_event(StreamEvent::Error(err.clone()));
            }
            Err(err)
        }
        Ok(state) => {
            let usage = state.usage;
            let (content, calls) = state.into_turn();
            for call in calls.iter().cloned() {
                on_event(StreamEvent::ToolCall(call));
            }
            on_event(StreamEvent::Done);
            Ok((content, calls, usage))
        }
    }
}

/// The work behind both completion functions: POST `{base}/chat/completions`
/// with `stream: true` and feed the reply's pieces to `on_event` as they
/// arrive. Sends no terminal event itself and only returns the accumulated
/// reply state — the caller decides what it means (a plain completion ends
/// with `Done`; a tool-capable one inspects the state's tool calls) and
/// sends `Done`/`Error`.
// Flat arguments, mirroring `chat_completion_tools_turn`.
#[allow(clippy::too_many_arguments)]
fn stream_reply(
    base_url: &str,
    api_key: &str,
    model: &str,
    messages: Vec<ChatMessage>,
    tools: Option<Vec<WireTool>>,
    reasoning: Option<ReasoningControl>,
    on_event: &impl Fn(StreamEvent),
    cancel: &AtomicBool,
) -> Result<StreamState, String> {
    let base = base_url.trim();
    if base.is_empty() {
        return Err("provider has no base URL".to_string());
    }
    if model.trim().is_empty() {
        return Err("no model selected".to_string());
    }
    let url = format!("{}/chat/completions", base.trim_end_matches('/'));

    let (reasoning_effort, chat_template_kwargs) = match reasoning {
        Some(ReasoningControl::Effort(e)) => (Some(e), None),
        Some(ReasoningControl::ChatTemplateKwargs(kw)) => (None, Some(kw)),
        Some(ReasoningControl::EffortAndKwargs(e, kw)) => (Some(e), Some(kw)),
        None => (None, None),
    };
    let body = ChatCompletionRequest {
        model: model.to_string(),
        messages,
        stream: true,
        reasoning_effort,
        chat_template_kwargs,
        tools,
        // Always ask for token usage in the final chunk; servers that don't
        // know the field simply never send it.
        stream_options: Some(StreamOptions { include_usage: true }),
    };

    // A connect timeout for the handshake, plus a 120s per-read timeout
    // (matching the old non-streaming call), which bounds how long the
    // stream may stall without a single new byte — an active stream, even
    // a long one, is unaffected.
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(120))
        .build()
        .map_err(|e| format!("request failed: {e}"))?;

    let mut request = client.post(&url).json(&body);
    if !api_key.trim().is_empty() {
        request = request.bearer_auth(api_key.trim());
    }

    let mut response = request.send().map_err(|e| format!("request failed: {e}"))?;
    let status = response.status();
    if !status.is_success() {
        let text = response.text().unwrap_or_default();
        return Err(if text.trim().is_empty() {
            format!("server replied with HTTP {status}")
        } else {
            format!("server replied with HTTP {status}: {}", text.trim())
        });
    }

    // The reply is a server-sent-events stream: a series of `data:` lines,
    // each a JSON chunk with a `delta` of reply text (or tool call
    // fragments), usually terminated by `data: [DONE]`. Bytes arrive in
    // arbitrary pieces (one socket read at a time), so complete lines are
    // split out of a buffer, keeping a trailing partial line for the next
    // read.
    let mut read_buf = [0u8; 4096];
    let mut buffer = Vec::new();
    let mut state = StreamState::default();
    'stream: loop {
        // A cancel stops reading promptly: an active stream returns from
        // each socket read quickly, so the check lands within a chunk.
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".to_string());
        }
        // `Response` itself is the reader: each call returns whatever has
        // arrived from the socket so far.
        match response.read(&mut read_buf) {
            Ok(0) => {
                // The connection closed: process whatever's left (the final
                // line may lack a trailing newline) and finish.
                let leftover: Vec<u8> = std::mem::take(&mut buffer);
                if !leftover.is_empty() {
                    stream_line(&leftover, on_event, &mut state);
                }
                break;
            }
            Ok(n) => buffer.extend_from_slice(&read_buf[..n]),
            Err(e) => return Err(format!("stream failed: {e}")),
        }
        while let Some(pos) = buffer.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = buffer.drain(..=pos).collect();
            if stream_line(&line, on_event, &mut state) {
                // `[DONE]`: stop reading; anything already buffered after
                // the marker is ignored.
                break 'stream;
            }
        }
    }
    if !state.sent {
        return Err(
            "model returned an empty reply (no text, reasoning, or tool calls)".to_string(),
        );
    }
    Ok(state)
}

/// Process one line of the SSE stream: forward the reply pieces it carries
/// to `on_event` and accumulate them into `state`. Returns the terminal
/// flag for the `data: [DONE]` marker. Comments, empty lines, and lines
/// that don't parse are ignored (some providers send keep-alives and other
/// event types alongside the data lines).
fn stream_line(line: &[u8], on_event: &impl Fn(StreamEvent), state: &mut StreamState) -> bool {
    let text = String::from_utf8_lossy(line);
    let data = text.trim().strip_prefix("data:").unwrap_or("").trim();
    if data.is_empty() {
        return false;
    }
    if data == "[DONE]" {
        return true;
    }
    let chunk: StreamChunk = match serde_json::from_str(data) {
        Ok(chunk) => chunk,
        Err(_) => return false,
    };
    // The usage chunk carries no choices; capture it whenever it appears.
    if let Some(usage) = chunk.usage {
        state.usage = Some(usage);
    }
    for choice in chunk.choices {
        // Reasoning (when the model has one) arrives before the answer, so it
        // is forwarded first; a single chunk can carry both a reasoning tail
        // and the start of the answer, and that order is preserved.
        if let Some(piece) = choice.delta.reasoning && !piece.is_empty() {
            on_event(StreamEvent::Reasoning(piece));
            state.sent = true;
        }
        if let Some(piece) = choice.delta.content && !piece.is_empty() {
            state.content.push_str(&piece);
            on_event(StreamEvent::Delta(piece));
            state.sent = true;
        }
        // Tool calls stream as fragments keyed by an `index`: the first
        // fragment of a call carries its `id` and the function's `name`
        // (that is when the caller learns *which* tool is being called),
        // and the `arguments` build up piece by piece in later fragments.
        if let Some(fragments) = choice.delta.tool_calls {
            for frag in fragments {
                if state.calls.len() <= frag.index {
                    state
                        .calls
                        .resize_with(frag.index + 1, CallAccumulator::default);
                }
                let call = &mut state.calls[frag.index];
                state.sent = true;
                if let Some(id) = frag.id {
                    call.id = Some(id);
                }
                if let Some(name) = frag.function.as_ref().and_then(|f| f.name.clone()) {
                    if call.name.is_none() {
                        on_event(StreamEvent::ToolCallStarted(name.clone()));
                    }
                    call.name = Some(name);
                }
                if let Some(piece) = frag.function.and_then(|f| f.arguments) {
                    if !piece.is_empty() {
                        on_event(StreamEvent::ToolCallDelta {
                            index: frag.index,
                            arguments: piece.clone(),
                        });
                    }
                    call.arguments.push_str(&piece);
                }
            }
        }
    }
    false
}

// ---- Embeddings ----

#[derive(Serialize)]
struct EmbeddingRequest {
    model: String,
    input: String,
}

#[derive(Deserialize)]
struct EmbeddingData {
    /// Position of this vector in the request's input list. Some providers
    /// omit it, so it's defaulted and used only to reorder a shuffled reply.
    #[serde(default)]
    index: usize,
    embedding: Vec<f64>,
}

/// The shape of an OpenAI-compatible `/embeddings` response: a `data` list,
/// one entry per input, each carrying the model's vector.
#[derive(Deserialize)]
struct EmbeddingsResponse {
    data: Vec<EmbeddingData>,
}

/// A batched `/embeddings` request: the `input` list carries one text per
/// desired vector. (The single-input `create_embedding` uses a scalar input;
/// the batched form is what ingestion uses.)
#[derive(Serialize)]
struct EmbeddingsBatchRequest {
    model: String,
    input: Vec<String>,
}

/// Compute an embedding vector for `input` from `{base_url}/embeddings` and
/// return it.
///
/// Sends `api_key` as a `Bearer` token when it's non-empty. Fails (with a
/// human-readable message) on a missing base URL, an empty model, a network
/// error, a non-2xx response, or a response without an embedding — callers
/// treat a failure as "unavailable" rather than fatal. A non-2xx reply
/// includes the server's body in the message when it has one.
///
/// Blocking: run on a worker thread, never on the UI thread.
pub fn create_embedding(
    base_url: &str,
    api_key: &str,
    model: &str,
    input: &str,
) -> Result<Vec<f64>, String> {
    let base = base_url.trim();
    if base.is_empty() {
        return Err("provider has no base URL".to_string());
    }
    if model.trim().is_empty() {
        return Err("no model selected".to_string());
    }
    let url = format!("{}/embeddings", base.trim_end_matches('/'));

    let body = EmbeddingRequest {
        model: model.to_string(),
        input: input.to_string(),
    };

    let client = reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(120))
        .build()
        .map_err(|e| format!("request failed: {e}"))?;

    let mut request = client.post(&url).json(&body);
    if !api_key.trim().is_empty() {
        request = request.bearer_auth(api_key.trim());
    }

    let response = request.send().map_err(|e| format!("request failed: {e}"))?;
    let status = response.status();
    if !status.is_success() {
        let text = response.text().unwrap_or_default();
        return Err(if text.trim().is_empty() {
            format!("server replied with HTTP {status}")
        } else {
            format!("server replied with HTTP {status}: {}", text.trim())
        });
    }
    let body: EmbeddingsResponse = response
        .json()
        .map_err(|e| format!("unrecognized response body: {e}"))?;
    let embedding = body
        .data
        .into_iter()
        .next()
        .ok_or_else(|| "server returned no embedding".to_string())?
        .embedding;
    Ok(embedding)
}

/// Compute embedding vectors for a batch of texts from `{base_url}/embeddings`,
/// returning one vector per input, in the input's order.
///
/// Like `create_embedding`, but sends the texts as a single `input` array so
/// many chunks can be embedded in one round trip (used when ingesting files).
/// A non-2xx reply includes the server's body in the message when it has one.
/// Callers treat a failure as "unavailable" rather than fatal.
///
/// Blocking: run on a worker thread, never on the UI thread.
pub fn create_embeddings(
    base_url: &str,
    api_key: &str,
    model: &str,
    inputs: &[&str],
) -> Result<Vec<Vec<f64>>, String> {
    let base = base_url.trim();
    if base.is_empty() {
        return Err("provider has no base URL".to_string());
    }
    if model.trim().is_empty() {
        return Err("no model selected".to_string());
    }
    let url = format!("{}/embeddings", base.trim_end_matches('/'));

    let body = EmbeddingsBatchRequest {
        model: model.to_string(),
        input: inputs.iter().map(|s| s.to_string()).collect(),
    };

    let client = reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(120))
        .build()
        .map_err(|e| format!("request failed: {e}"))?;

    let mut request = client.post(&url).json(&body);
    if !api_key.trim().is_empty() {
        request = request.bearer_auth(api_key.trim());
    }

    let response = request.send().map_err(|e| format!("request failed: {e}"))?;
    let status = response.status();
    if !status.is_success() {
        let text = response.text().unwrap_or_default();
        return Err(if text.trim().is_empty() {
            format!("server replied with HTTP {status}")
        } else {
            format!("server replied with HTTP {status}: {}", text.trim())
        });
    }
    let body: EmbeddingsResponse = response
        .json()
        .map_err(|e| format!("unrecognized response body: {e}"))?;
    // Reorder by the reply's `index` (default 0) so the output lines up with
    // the input even if the server shuffled the entries, then map to vectors.
    let mut data = body.data;
    data.sort_by_key(|d| d.index);
    let mut out = Vec::with_capacity(data.len());
    for d in data {
        if d.embedding.is_empty() {
            return Err("server returned an empty embedding".to_string());
        }
        out.push(d.embedding);
    }
    Ok(out)
}

// ---- Cohere-compatible embeddings (vLLM `/v2/embed`) ----

/// One `/v2/embed` request: a list of text inputs, plus an optional prompt
/// prefix (`input_type`, e.g. `"query"` / `"document"`). Only the default
/// `float` embedding type is requested, so the reply's `embeddings.float`
/// key carries one vector per input.
#[derive(Serialize)]
struct CohereEmbedRequest<'a> {
    model: &'a str,
    texts: &'a [&'a str],
    #[serde(skip_serializing_if = "Option::is_none")]
    input_type: Option<&'a str>,
}

/// The `embeddings` object of a `/v2/embed` response, keyed by embedding
/// type. Only the default `float` list (one vector per input) is read.
#[derive(Deserialize)]
struct CohereEmbeddings {
    #[serde(default)]
    float: Option<Vec<Vec<f64>>>,
}

#[derive(Deserialize)]
struct CohereEmbedResponse {
    embeddings: CohereEmbeddings,
}

/// The vLLM Cohere endpoint lives at `{root}/v2/embed`, one level *above*
/// this crate's `/v1`-rooted `base_url` convention: strip a trailing `/v1`
/// to recover the server root, then append `/v2/embed`. (If the base has no
/// `/v1` suffix it is used as the root as-is.)
fn v2_embed_url(base: &str) -> String {
    let root = base.trim_end_matches('/');
    let root = root.strip_suffix("/v1").unwrap_or(root);
    format!("{}/v2/embed", root.trim_end_matches('/'))
}

/// Compute embedding vectors for `texts` from the vLLM/Cohere
/// `{root}/v2/embed` endpoint, returning one vector per input.
///
/// `input_type` (e.g. `"query"` or `"document"`) optionally selects a model
/// prompt prefix, when the model defines one. Sends `api_key` as a `Bearer`
/// token when it's non-empty. Fails (with a human-readable message) on a
/// missing base URL, an empty model, a network error, a non-2xx response,
/// or a body without a `float` key; a non-2xx reply includes the server's
/// body in the message when it has one. Callers treat a failure as
/// "unavailable" rather than fatal.
///
/// Blocking: run on a worker thread, never on the UI thread.
pub fn cohere_embed(
    base_url: &str,
    api_key: &str,
    model: &str,
    texts: &[&str],
    input_type: Option<&str>,
) -> Result<Vec<Vec<f64>>, String> {
    let base = base_url.trim();
    if base.is_empty() {
        return Err("provider has no base URL".to_string());
    }
    if model.trim().is_empty() {
        return Err("no model selected".to_string());
    }

    let body = CohereEmbedRequest {
        model,
        texts,
        input_type,
    };

    let client = reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(120))
        .build()
        .map_err(|e| format!("request failed: {e}"))?;

    let mut request = client.post(v2_embed_url(base)).json(&body);
    if !api_key.trim().is_empty() {
        request = request.bearer_auth(api_key.trim());
    }

    let response = request.send().map_err(|e| format!("request failed: {e}"))?;
    let status = response.status();
    let text = response.text().unwrap_or_default();
    if !status.is_success() {
        return Err(if text.trim().is_empty() {
            format!("server replied with HTTP {status}")
        } else {
            format!("server replied with HTTP {status}: {}", text.trim())
        });
    }
    parse_cohere_embed(&text)
}

/// Parse a `/v2/embed` response body into one embedding vector per input,
/// read from the default `float` key.
fn parse_cohere_embed(body: &str) -> Result<Vec<Vec<f64>>, String> {
    let response: CohereEmbedResponse =
        serde_json::from_str(body).map_err(|e| format!("unrecognized response body: {e}"))?;
    response
        .embeddings
        .float
        .ok_or_else(|| "server returned no float embeddings".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run one line through `stream_line` with a throwaway channel; returns
    /// the terminal flag, the events forwarded, and the accumulated state.
    fn call(line: &[u8]) -> (bool, Vec<StreamEvent>, StreamState) {
        let (tx, rx) = std::sync::mpsc::channel();
        let mut state = StreamState::default();
        let terminated = stream_line(
            line,
            &|event| {
                let _ = tx.send(event);
            },
            &mut state,
        );
        // `try_iter` (not `iter`): the sender is still alive, so a blocking
        // iterator would wait for a next message that never comes.
        (terminated, rx.try_iter().collect(), state)
    }

    #[test]
    fn usage_chunk_is_captured() {
        // The final usage chunk has no choices; it must still land in the
        // state without forwarding any event.
        let line = br#"data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}}"#;
        let (terminated, events, state) = call(line);
        assert!(!terminated);
        assert!(events.is_empty());
        assert_eq!(
            state.usage.map(|u| u.total_tokens),
            Some(120),
            "usage chunk was not captured"
        );
    }

    #[test]
    fn reasoning_params_are_sent_only_when_set() {
        // Non-reasoning models must never be sent either parameter: unset
        // values are omitted entirely (serde skip), set ones serialize
        // verbatim — and the two shapes are never sent together.
        let base = || ChatCompletionRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: true,
            reasoning_effort: None,
            chat_template_kwargs: None,
            tools: None,
            stream_options: None,
        };
        let body = serde_json::to_value(base()).unwrap();
        assert!(body.get("reasoning_effort").is_none());
        assert!(body.get("chat_template_kwargs").is_none());
        let mut with = base();
        with.reasoning_effort = Some("low".to_string());
        let body = serde_json::to_value(with).unwrap();
        assert_eq!(body["reasoning_effort"], serde_json::json!("low"));
        let mut kwargs = base();
        kwargs.chat_template_kwargs =
            Some(serde_json::json!({ "reasoning_effort": "off" }));
        let body = serde_json::to_value(kwargs).unwrap();
        assert_eq!(
            body["chat_template_kwargs"]["reasoning_effort"],
            serde_json::json!("off")
        );
        assert!(body.get("reasoning_effort").is_none());
        // Both shapes at once (the LAN servers' levels): the top-level
        // parameter and the template kwarg carry the same value.
        let mut both = base();
        both.reasoning_effort = Some("low".to_string());
        both.chat_template_kwargs =
            Some(serde_json::json!({ "reasoning_effort": "low" }));
        let body = serde_json::to_value(both).unwrap();
        assert_eq!(body["reasoning_effort"], serde_json::json!("low"));
        assert_eq!(
            body["chat_template_kwargs"]["reasoning_effort"],
            serde_json::json!("low")
        );
    }

    #[test]
    fn delta_piece_is_forwarded() {
        let (terminated, events, state) =
            call(br#"data: {"choices":[{"delta":{"content":"Hel"}}]}"#);
        assert!(!terminated);
        assert_eq!(events, vec![StreamEvent::Delta("Hel".to_string())]);
        assert!(state.sent);
        assert_eq!(state.content, "Hel");
    }

    #[test]
    fn reasoning_piece_is_forwarded() {
        // Reasoning models stream a `reasoning` delta ahead of the answer.
        let (terminated, events, state) =
            call(br#"data: {"choices":[{"delta":{"reasoning":"Let me"}}]}"#);
        assert!(!terminated);
        assert_eq!(events, vec![StreamEvent::Reasoning("Let me".to_string())]);
        assert!(state.sent);
        assert!(state.content.is_empty());
    }

    #[test]
    fn reasoning_content_alias_is_read() {
        // Older vLLM named the field `reasoning_content`; the alias accepts it.
        let (terminated, events, _) =
            call(br#"data: {"choices":[{"delta":{"reasoning_content":"hmm"}}]}"#);
        assert!(!terminated);
        assert_eq!(events, vec![StreamEvent::Reasoning("hmm".to_string())]);
    }

    #[test]
    fn reasoning_then_content_in_one_chunk_keeps_order() {
        // A chunk can carry both a reasoning tail and the start of the
        // answer; the reasoning is reported first.
        let (terminated, events, _) =
            call(br#"data: {"choices":[{"delta":{"reasoning":" 2","content":"So 9.11"}}]}"#);
        assert!(!terminated);
        assert_eq!(
            events,
            vec![
                StreamEvent::Reasoning(" 2".to_string()),
                StreamEvent::Delta("So 9.11".to_string()),
            ]
        );
    }

    #[test]
    fn done_marker_terminates() {
        // With or without the space after the colon, newline or not.
        for line in [b"data: [DONE]", b"data:[DONE]\n"] {
            let (terminated, events, _) = call(line);
            assert!(terminated, "{line:?}");
            assert!(events.is_empty(), "{line:?}");
        }
    }

    #[test]
    fn non_data_and_unparseable_lines_are_ignored() {
        // Comment / keep-alive lines, other SSE event types, blank lines,
        // and garbage that doesn't parse as a chunk.
        for line in [
            b": keepalive\n" as &[u8],
            b"event: message\n",
            b"\n",
            b"not json at all\n",
        ] {
            let (terminated, events, state) = call(line);
            assert!(!terminated && events.is_empty() && !state.sent, "{line:?}");
        }
    }

    #[test]
    fn chunks_without_text_forward_nothing() {
        // The final chunk of some streams has no choices, and reasoning
        // chunks may carry no text at all.
        for line in [
            br#"data: {"choices":[]}"# as &[u8],
            br#"data: {"choices":[{"delta":{}}]}"#,
            br#"data: {"choices":[{"delta":{"content":""}}]}"#,
        ] {
            let (terminated, events, state) = call(line);
            assert!(!terminated && events.is_empty() && !state.sent, "{line:?}");
        }
    }

    #[test]
    fn crlf_line_endings_work() {
        // A raw string literal doesn't interpret `\r\n` escapes, so the
        // CRLF is appended as real bytes after the JSON body.
        let line: Vec<u8> = [
            br#"data: {"choices":[{"delta":{"content":"x"}}]}"# as &[u8],
            b"\r\n" as &[u8],
        ]
        .concat();
        let (terminated, events, _) = call(&line);
        assert!(!terminated);
        assert_eq!(events, vec![StreamEvent::Delta("x".to_string())]);
    }

    #[test]
    fn tool_call_first_fragment_reports_its_name() {
        // The first fragment of a call carries its `id` and the function's
        // `name`: that is when a caller learns which tool is being called.
        let (terminated, events, state) = call(
            br#"data: {"choices":[{"delta":{"content":null,"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"search_knowledge","arguments":"{\"query\":"}}]}}]}"#,
        );
        assert!(!terminated);
        assert_eq!(
            events,
            vec![
                StreamEvent::ToolCallStarted("search_knowledge".to_string()),
                StreamEvent::ToolCallDelta {
                    index: 0,
                    arguments: "{\"query\":".to_string(),
                },
            ]
        );
        assert!(state.sent); // a tool-call-only turn is not an empty reply
        assert_eq!(state.calls.len(), 1);
        assert_eq!(state.calls[0].id.as_deref(), Some("call_1"));
        assert_eq!(state.calls[0].name.as_deref(), Some("search_knowledge"));
        assert_eq!(state.calls[0].arguments, "{\"query\":");
    }

    #[test]
    fn tool_call_arguments_accumulate_across_chunks() {
        let (tx, rx) = std::sync::mpsc::channel();
        let mut state = StreamState::default();
        let mut feed = |line: &[u8]| {
            stream_line(
                line,
                &|event| {
                    let _ = tx.send(event);
                },
                &mut state,
            );
        };
        feed(br#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"search_knowledge","arguments":"{\"que"}}]}}]}"#);
        feed(br#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ry\":\"rust\"}"}}]}}]}"#);
        drop(tx);
        let events: Vec<StreamEvent> = rx.iter().collect();
        assert_eq!(
            events,
            vec![
                StreamEvent::ToolCallStarted("search_knowledge".to_string()),
                StreamEvent::ToolCallDelta {
                    index: 0,
                    arguments: "{\"que".to_string(),
                },
                StreamEvent::ToolCallDelta {
                    index: 0,
                    arguments: "ry\":\"rust\"}".to_string(),
                },
            ]
        );
        let (content, calls) = state.into_turn();
        assert!(content.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].name, "search_knowledge");
        assert_eq!(calls[0].arguments, "{\"query\":\"rust\"}");
    }

    #[test]
    fn content_and_tool_call_in_one_chunk_keep_order() {
        // A chunk can carry both the start of the answer and a tool call;
        // the text is reported first.
        let (terminated, events, _) = call(
            br#"data: {"choices":[{"delta":{"content":"Let me check.","tool_calls":[{"index":0,"id":"call_2","function":{"name":"current_datetime","arguments":"{}"}}]}}]}"#,
        );
        assert!(!terminated);
        assert_eq!(
            events,
            vec![
                StreamEvent::Delta("Let me check.".to_string()),
                StreamEvent::ToolCallStarted("current_datetime".to_string()),
                StreamEvent::ToolCallDelta {
                    index: 0,
                    arguments: "{}".to_string(),
                },
            ]
        );
    }

    #[test]
    fn two_tool_calls_keep_their_order() {
        // A model may call several tools in one turn, keyed by `index`.
        let (terminated, events, state) = call(
            br#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"first","arguments":""}},{"index":1,"id":"b","function":{"name":"second","arguments":"x"}}]}}]}"#,
        );
        assert!(!terminated);
        assert_eq!(
            events,
            vec![
                StreamEvent::ToolCallStarted("first".to_string()),
                StreamEvent::ToolCallStarted("second".to_string()),
                StreamEvent::ToolCallDelta {
                    index: 1,
                    arguments: "x".to_string(),
                },
            ]
        );
        let (_, calls) = state.into_turn();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "a");
        assert_eq!(calls[0].name, "first");
        assert_eq!(calls[1].id, "b");
        assert_eq!(calls[1].name, "second");
        assert_eq!(calls[1].arguments, "x");
    }

    #[test]
    fn cohere_float_embeddings_are_parsed() {
        // One vector per input, read from the default `float` key; other
        // keys (`id`, `texts`, `meta`) are ignored.
        let body = r#"{
            "id": "embd-1",
            "embeddings": {"float": [[0.1, -0.2], [0.3, 0.4]]},
            "texts": ["a", "b"],
            "meta": {"api_version": {"version": "2"}}
        }"#;
        let embeds = parse_cohere_embed(body).unwrap();
        assert_eq!(embeds, vec![vec![0.1, -0.2], vec![0.3, 0.4]]);
    }

    #[test]
    fn cohere_missing_float_key_fails() {
        // A body with no `float` key (e.g. another embedding type only)
        // is reported rather than silently returning nothing.
        let body = r#"{"id": "embd-1", "embeddings": {"binary": [1, 2]}}"#;
        assert!(parse_cohere_embed(body).is_err());
    }

    #[test]
    fn v2_url_is_derived_from_the_v1_root() {
        // The `/v1` suffix is stripped to reach the server root, then
        // `/v2/embed` is appended; a bare root is used as-is.
        assert_eq!(
            v2_embed_url("http://localhost:8000/v1"),
            "http://localhost:8000/v2/embed"
        );
        assert_eq!(
            v2_embed_url("http://localhost:8000/v1/"),
            "http://localhost:8000/v2/embed"
        );
        assert_eq!(
            v2_embed_url("http://localhost:8000"),
            "http://localhost:8000/v2/embed"
        );
    }

    #[test]
    fn transcription_multipart_body_is_well_formed() {
        let body =
            build_transcription_multipart("BOUNDARY", "whisper-1", &[0xAB, 0xCD, 0x12, 0x34]);
        let text = String::from_utf8_lossy(&body);
        // Open and close delimiters.
        assert!(
            text.starts_with("--BOUNDARY\r\n"),
            "starts with a delimiter"
        );
        assert!(
            text.ends_with("--BOUNDARY--\r\n"),
            "ends with the closing delimiter"
        );
        // The model text field.
        assert!(text.contains("Content-Disposition: form-data; name=\"model\""));
        assert!(
            text.contains("\r\n\r\nwhisper-1\r\n"),
            "model value sits between blank line and next part"
        );
        // The file part: disposition with filename, the audio content type,
        // and the raw WAV bytes embedded verbatim.
        assert!(
            text.contains("Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"")
        );
        assert!(text.contains("Content-Type: audio/wav"));
        assert!(
            body.windows(4).any(|w| w == [0xAB, 0xCD, 0x12, 0x34]),
            "the WAV bytes are present verbatim in the body"
        );
    }

    #[test]
    fn transcribe_round_trips_against_a_mock_server() {
        use std::io::Write;
        use std::sync::{Arc, Mutex};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let captured2 = captured.clone();

        let server = std::thread::spawn(move || {
            let (mut stream, _) = match listener.accept() {
                Ok((s, _)) => (s, ()),
                Err(_) => return,
            };
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(250)));
            let mut got = Vec::new();
            let mut buf = [0u8; 8192];
            loop {
                match stream.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => got.extend_from_slice(&buf[..n]),
                    Err(_) => break, // read timeout or EOF
                }
            }
            *captured2.lock().unwrap() = got;
            let body = r#"{"text":"hello world"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
        });
        // Give the server thread a moment to reach `accept`.
        std::thread::sleep(std::time::Duration::from_millis(80));

        let wav = [0u8; 8];
        let result = transcribe(&format!("http://{addr}/v1"), "key", "whisper-1", &wav);
        assert_eq!(result.unwrap(), "hello world");

        let request = captured.lock().unwrap();
        let req_text = String::from_utf8_lossy(&request);
        assert!(
            req_text.starts_with("POST /v1/audio/transcriptions HTTP/1.1"),
            "request line: {req_text}"
        );
        assert!(
            req_text.contains("authorization: Bearer key")
                || req_text.contains("Authorization: Bearer key"),
            "request: {req_text}"
        );
        assert!(
            req_text
                .to_lowercase()
                .contains("content-type: multipart/form-data; boundary=----harnessguidictation"),
            "request: {req_text}"
        );
        assert!(
            req_text.contains("name=\"file\"; filename=\"audio.wav\""),
            "request: {req_text}"
        );

        let _ = server.join();
    }

    #[test]
    fn transcribe_rejects_an_empty_base_url() {
        assert!(transcribe("", "key", "whisper-1", &[0u8]).is_err());
    }
}

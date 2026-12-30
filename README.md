# openai-compatible-rs

A blocking Rust client for OpenAI-compatible model APIs. It streams chat
completions with tool calling, lists the models a provider exposes, and
reports token usage. It also covers audio transcription and embeddings.

The OpenAI wire format is shared by OpenAI and many third-party providers,
so the same calls work for any OpenAI-compatible `base_url`.

Everything is blocking (`reqwest::blocking`), so run it off your main thread.

## Usage

```rust
use openai_compatible_rs::list_models;

fn main() -> Result<(), String> {
    for model in list_models("http://localhost:8000/v1", "")? {
        println!("{} (context: {:?})", model.id, model.max_model_len);
    }
    Ok(())
}
```

## What you get

- `list_models`: the models a provider advertises at `{base_url}/models`.
- `chat_completion_stream`: stream a plain chat reply as `StreamEvent`s.
- `chat_completion_tools_turn`: stream a reply while accumulating its tool
  calls, and return the provider's token `Usage` when it reports one. This
  is the one an agent loop wants.
- `transcribe`: send WAV audio to `{base_url}/audio/transcriptions`.
- `create_embedding`, `create_embeddings`, `cohere_embed`: embedding endpoints.

## License

0BSD. See [LICENSE](LICENSE).
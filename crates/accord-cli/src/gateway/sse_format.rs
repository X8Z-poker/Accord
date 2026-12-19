//! Zero-DOM borrowed SSE chunk formatters for OpenAI Chat Completions and Responses APIs.
//!
//! - **Inputs**: Incremental [`OutputEvent`] deltas, turn metadata (`id`, `created`, `model`),
//!   and a caller-reused byte buffer.
//! - **Outputs**: Spec-compliant `data: {...}\n\n` frames serialized directly via borrowed
//!   `#[derive(Serialize)]` structs without constructing per-token `serde_json::Value` DOM trees.
//! - **Invariants**: `finish_reason` is strictly omitted on all pre-finalization delta chunks;
//!   terminal chunks and `[DONE]` are emitted only by `done_frames` after `FinalizeTurn`.

use super::output_parser::OutputEvent;
use super::responses::ResponsesSseEmitter;
use serde::Serialize;

#[derive(Serialize)]
struct SseChatChunk<'a, D: Serialize> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [SseChatChoice<D>; 1],
}

#[derive(Serialize)]
struct SseChatChoice<D: Serialize> {
    index: usize,
    delta: D,
}

#[derive(Serialize)]
struct SseRoleDelta {
    role: &'static str,
    content: &'static str,
}

#[derive(Serialize)]
struct SseContentDelta<'a> {
    content: &'a str,
}

#[derive(Serialize)]
struct SseReasoningDelta<'a> {
    reasoning_content: &'a str,
}

#[derive(Serialize)]
struct SseToolCallDelta<'a> {
    tool_calls: [SseToolCallItem<'a>; 1],
}

#[derive(Serialize)]
struct SseToolCallItem<'a> {
    index: usize,
    id: &'a str,
    #[serde(rename = "type")]
    call_type: &'static str,
    function: SseToolCallFn<'a>,
}

#[derive(Serialize)]
struct SseToolCallFn<'a> {
    name: &'a str,
    arguments: &'a str,
}

pub(super) trait SseFormat {
    fn init_frames(&mut self) -> Vec<String>;
    fn write_event_bytes(&mut self, ev: &OutputEvent, buf: &mut Vec<u8>) -> bool;
    fn error_frame(&mut self, code: &str, msg: &str) -> String;
    fn done_frames(
        &mut self,
        finish_reason: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
    ) -> Vec<String>;
}

pub(super) struct ChatSseFormat<'a> {
    pub(super) id: &'a str,
    pub(super) created: u64,
    pub(super) model: &'a str,
    pub(super) include_usage: bool,
}

impl ChatSseFormat<'_> {
    fn serialize_chunk<D: Serialize>(&self, delta: D, buf: &mut Vec<u8>) -> bool {
        buf.clear();
        buf.extend_from_slice(b"data: ");
        // Omit `finish_reason` completely on pre-finalization deltas!
        let chunk = SseChatChunk {
            id: self.id,
            object: "chat.completion.chunk",
            created: self.created,
            model: self.model,
            choices: [SseChatChoice { index: 0, delta }],
        };
        if serde_json::to_writer(&mut *buf, &chunk).is_err() {
            buf.clear();
            return false;
        }
        buf.extend_from_slice(b"\n\n");
        true
    }
}

impl SseFormat for ChatSseFormat<'_> {
    fn init_frames(&mut self) -> Vec<String> {
        let mut buf = Vec::with_capacity(256);
        if self.serialize_chunk(
            SseRoleDelta {
                role: "assistant",
                content: "",
            },
            &mut buf,
        ) && let Ok(frame) = String::from_utf8(buf)
        {
            vec![frame]
        } else {
            Vec::new()
        }
    }

    fn write_event_bytes(&mut self, ev: &OutputEvent, buf: &mut Vec<u8>) -> bool {
        match ev {
            OutputEvent::Reasoning(t) if !t.is_empty() => {
                self.serialize_chunk(SseReasoningDelta { reasoning_content: t }, buf)
            }
            OutputEvent::Content(t) if !t.is_empty() => {
                self.serialize_chunk(SseContentDelta { content: t }, buf)
            }
            OutputEvent::ToolCall(tc) => self.serialize_chunk(
                SseToolCallDelta {
                    tool_calls: [SseToolCallItem {
                        index: tc.index,
                        id: &tc.id,
                        call_type: "function",
                        function: SseToolCallFn {
                            name: &tc.name,
                            arguments: &tc.arguments,
                        },
                    }],
                },
                buf,
            ),
            _ => false,
        }
    }

    fn error_frame(&mut self, code: &str, msg: &str) -> String {
        let payload = serde_json::json!({
            "error": { "message": msg, "type": "server_error", "code": code }
        });
        format!("event: error\ndata: {payload}\n\n")
    }

    fn done_frames(
        &mut self,
        finish_reason: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
    ) -> Vec<String> {
        let finish_chunk = serde_json::json!({
            "id": self.id, "object": "chat.completion.chunk", "created": self.created,
            "model": self.model,
            "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }]
        });
        if self.include_usage {
            let usage = serde_json::json!({
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens.saturating_add(completion_tokens)
            });
            let usage_chunk = serde_json::json!({
                "id": self.id, "object": "chat.completion.chunk", "created": self.created,
                "model": self.model, "choices": [], "usage": usage
            });
            vec![format!("data: {finish_chunk}\n\ndata: {usage_chunk}\n\ndata: [DONE]\n\n")]
        } else {
            vec![format!("data: {finish_chunk}\n\ndata: [DONE]\n\n")]
        }
    }
}

pub(super) struct ResponsesSseFormat(pub(super) ResponsesSseEmitter);

impl SseFormat for ResponsesSseFormat {
    fn init_frames(&mut self) -> Vec<String> {
        self.0.emit_start()
    }

    fn write_event_bytes(&mut self, ev: &OutputEvent, buf: &mut Vec<u8>) -> bool {
        buf.clear();
        for frame in self.0.emit_event(ev) {
            buf.extend_from_slice(frame.as_bytes());
        }
        !buf.is_empty()
    }

    fn error_frame(&mut self, code: &str, msg: &str) -> String {
        self.0.emit_error(code, msg)
    }

    fn done_frames(&mut self, fin: &str, pt: usize, ct: usize) -> Vec<String> {
        self.0.emit_done(fin, pt, ct)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gateway::output_parser::ParsedToolCall;

    #[test]
    fn chat_sse_borrowed_serializer_reuses_buffer_and_matches_schema() {
        let mut fmt = ChatSseFormat {
            id: "chatcmpl-1",
            created: 1700000000,
            model: "demo-model",
            include_usage: false,
        };
        let mut buf = Vec::with_capacity(512);
        let init_cap = buf.capacity();

        let init = fmt.init_frames();
        assert_eq!(init.len(), 1);
        assert!(init[0].starts_with("data: ") && init[0].ends_with("\n\n"));
        let v0: serde_json::Value =
            serde_json::from_str(&init[0][6..init[0].len() - 2]).unwrap();
        assert_eq!(v0["id"], "chatcmpl-1");
        assert_eq!(v0["object"], "chat.completion.chunk");
        assert_eq!(v0["created"], 1700000000);
        assert_eq!(v0["model"], "demo-model");
        assert_eq!(v0["choices"][0]["index"], 0);
        assert_eq!(v0["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(v0["choices"][0]["delta"]["content"], "");
        assert!(v0["choices"][0].get("finish_reason").is_none());

        assert!(fmt.write_event_bytes(&OutputEvent::Content("hello \"world\"\n".into()), &mut buf));
        let s1 = std::str::from_utf8(&buf).unwrap();
        assert!(s1.starts_with("data: ") && s1.ends_with("\n\n"));
        let v1: serde_json::Value = serde_json::from_str(&s1[6..s1.len() - 2]).unwrap();
        assert_eq!(v1["id"], "chatcmpl-1");
        assert_eq!(v1["object"], "chat.completion.chunk");
        assert_eq!(v1["created"], 1700000000);
        assert_eq!(v1["model"], "demo-model");
        assert_eq!(v1["choices"][0]["index"], 0);
        assert_eq!(v1["choices"][0]["delta"]["content"], "hello \"world\"\n");
        assert!(v1["choices"][0].get("finish_reason").is_none());

        assert!(fmt.write_event_bytes(&OutputEvent::Reasoning("step 1".into()), &mut buf));
        let s2 = std::str::from_utf8(&buf).unwrap();
        let v2: serde_json::Value = serde_json::from_str(&s2[6..s2.len() - 2]).unwrap();
        assert_eq!(v2["choices"][0]["delta"]["reasoning_content"], "step 1");
        assert_eq!(buf.capacity(), init_cap, "reusable SSE buffer must not reallocate");

        assert!(fmt.write_event_bytes(
            &OutputEvent::ToolCall(ParsedToolCall {
                id: "call_1".into(),
                index: 0,
                name: "search".into(),
                arguments: r#"{"q":"rust"}"#.into(),
            }),
            &mut buf
        ));
        let s3 = std::str::from_utf8(&buf).unwrap();
        let v3: serde_json::Value = serde_json::from_str(&s3[6..s3.len() - 2]).unwrap();
        assert_eq!(v3["choices"][0]["delta"]["tool_calls"][0]["type"], "function");
        assert_eq!(v3["choices"][0]["delta"]["tool_calls"][0]["function"]["name"], "search");

        assert!(!fmt.write_event_bytes(&OutputEvent::Content(String::new()), &mut buf));

        // When include_usage == false, finish_chunk must NOT include `usage`.
        let done_no_usage = fmt.done_frames("stop", 10, 5).concat();
        assert!(!done_no_usage.contains("\"usage\""), "unexpected usage when include_usage=false: {done_no_usage}");

        // When include_usage == true, a separate empty-choices usage chunk is emitted.
        fmt.include_usage = true;
        let done_with_usage = fmt.done_frames("stop", 10, 5).concat();
        assert!(done_with_usage.contains("\"usage\""), "missing usage when include_usage=true: {done_with_usage}");
        assert!(done_with_usage.contains("\"choices\":[]"), "missing empty choices chunk: {done_with_usage}");
    }
}

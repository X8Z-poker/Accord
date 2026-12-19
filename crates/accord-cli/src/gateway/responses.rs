//! Stateless OpenAI `/v1/responses` request translation, buffered JSON builder,
//! and Responses API SSE event emitter.
//!
//! Input: `/v1/responses` JSON payload and `StreamOutputParser` `OutputEvent`s.
//! Output: normalized `ChatCompletionRequest`, buffered Responses JSON, and SSE frames.
//! Invariants: non-empty `previous_response_id` is rejected with an actionable error;
//! unknown fields (`store`, `metadata`, etc.) are ignored; `finish_reason == "length"`
//! maps to `status: "incomplete"` with `incomplete_details: {"reason": "max_output_tokens"}`.

use super::openai_types::{
    ChatCompletionRequest, ChatMessage, IncomingToolCall, IncomingToolCallFn, StopSpec, ToolDef,
    extract_content_value,
};
use super::output_parser::{OutputEvent, ParsedToolCall};
use anyhow::{Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Clone, Debug, Default, Deserialize)]
pub(crate) struct ResponsesReasoningConfig {
    #[serde(default)]
    pub(crate) effort: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct ResponsesRequest {
    pub(crate) model: Option<String>,
    pub(crate) instructions: Option<String>,
    pub(crate) input: Option<Value>,
    pub(crate) previous_response_id: Option<String>,
    pub(crate) max_output_tokens: Option<usize>,
    pub(crate) stream: Option<bool>,
    pub(crate) tools: Option<Vec<ToolDef>>,
    pub(crate) tool_choice: Option<Value>,
    pub(crate) reasoning: Option<ResponsesReasoningConfig>,
    pub(crate) stop: Option<StopSpec>,
    pub(crate) temperature: Option<f32>,
    pub(crate) top_p: Option<f32>,
    pub(crate) seed: Option<u64>,
    pub(crate) min_p: Option<f32>,
    pub(crate) top_k: Option<u32>,
    pub(crate) repeat_penalty: Option<f32>,
    pub(crate) repetition_penalty: Option<f32>,
    pub(crate) enable_thinking: Option<bool>,
    pub(crate) chat_template_kwargs: Option<Value>,
}

impl ResponsesRequest {
    pub(crate) fn is_streaming(&self) -> bool {
        self.stream.unwrap_or(false)
    }

    pub(crate) fn into_chat_request(&self) -> Result<ChatCompletionRequest> {
        if self.previous_response_id.as_deref().is_some_and(|p| !p.trim().is_empty()) {
            bail!(
                "previous_response_id is not supported by Accord's stateless /v1/responses \
                 endpoint; pass the full conversation history in 'input' instead"
            );
        }
        let mut messages = Vec::new();
        if let Some(ref inst) = self.instructions
            && !inst.is_empty()
        {
            messages.push(ChatMessage { role: "system".into(), content: inst.clone(), ..Default::default() });
        }
        match &self.input {
            None | Some(Value::Null) => {}
            Some(Value::String(s)) => {
                messages.push(ChatMessage { role: "user".into(), content: s.clone(), ..Default::default() });
            }
            Some(Value::Array(items)) => {
                for item in items {
                    push_response_input_item(item, &mut messages)?;
                }
            }
            Some(_) => bail!("'input' must be a string or an array of input items"),
        }
        ensure!(!messages.is_empty(), "input must contain at least one message");

        Ok(ChatCompletionRequest {
            model: self.model.clone(),
            messages,
            max_completion_tokens: self.max_output_tokens,
            stream: self.stream,
            temperature: self.temperature,
            top_p: self.top_p,
            seed: self.seed,
            stop: self.stop.clone(),
            min_p: self.min_p,
            top_k: self.top_k,
            repeat_penalty: self.repeat_penalty,
            repetition_penalty: self.repetition_penalty,
            tools: self.tools.clone(),
            tool_choice: self.tool_choice.clone(),
            enable_thinking: self.enable_thinking,
            chat_template_kwargs: self.chat_template_kwargs.clone(),
            reasoning_effort: self.reasoning.as_ref().and_then(|r| r.effort.clone()),
            ..Default::default()
        })
    }
}

fn push_response_input_item(item: &Value, messages: &mut Vec<ChatMessage>) -> Result<()> {
    if let Some(s) = item.as_str() {
        messages.push(ChatMessage { role: "user".into(), content: s.into(), ..Default::default() });
        return Ok(());
    }
    let Some(obj) = item.as_object() else {
        bail!("each entry in 'input' must be a string or an object");
    };
    match obj.get("type").and_then(Value::as_str) {
        None | Some("message") => {
            let role = obj.get("role").and_then(Value::as_str).unwrap_or("user").into();
            let content = extract_content_value(obj.get("content"))
                .map_err(|e| anyhow::anyhow!("invalid message item content: {e}"))?;
            messages.push(ChatMessage { role, content, ..Default::default() });
        }
        Some("function_call") => {
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("function_call item requires non-empty 'name'"))?
                .to_string();
            let call_id = obj
                .get("call_id")
                .or_else(|| obj.get("id"))
                .and_then(Value::as_str)
                .map(ToString::to_string);
            let arguments = match obj.get("arguments") {
                None | Some(Value::Null) => "{}".to_string(),
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
            };
            let tc = IncomingToolCall {
                id: call_id,
                call_type: Some("function".into()),
                function: IncomingToolCallFn { name, arguments },
            };
            if let Some(last) = messages.last_mut()
                && last.role == "assistant"
                && let Some(ref mut calls) = last.tool_calls
            {
                calls.push(tc);
            } else {
                messages.push(ChatMessage { role: "assistant".into(), tool_calls: Some(vec![tc]), ..Default::default() });
            }
        }
        Some("function_call_output") => {
            let call_id = obj.get("call_id").and_then(Value::as_str).map(ToString::to_string);
            let output = match obj.get("output") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(_)) => extract_content_value(obj.get("output"))
                    .unwrap_or_else(|_| obj.get("output").map_or_else(String::new, Value::to_string)),
                Some(other) => other.to_string(),
            };
            messages.push(ChatMessage { role: "tool".into(), content: output, tool_call_id: call_id, ..Default::default() });
        }
        Some("reasoning") => {}
        Some(other) => bail!("unsupported input item type '{other}'"),
    }
    Ok(())
}

fn reasoning_item(id: &str, status: &str, text: &str) -> Value {
    json!({
        "id": id, "type": "reasoning", "status": status,
        "summary": [{ "type": "summary_text", "text": text }],
        "content": [{ "type": "reasoning_text", "text": text }]
    })
}

fn output_text_part(text: &str) -> Value {
    json!({ "type": "output_text", "text": text, "annotations": [] })
}

fn message_item(id: &str, status: &str, text: &str) -> Value {
    json!({ "id": id, "type": "message", "status": status, "role": "assistant", "content": [output_text_part(text)] })
}

fn function_call_item(id: &str, status: &str, tc: &ParsedToolCall, args: &str) -> Value {
    json!({ "id": id, "type": "function_call", "status": status, "call_id": tc.id, "name": tc.name, "arguments": args })
}

#[allow(clippy::too_many_arguments)]
fn response_envelope(
    resp_id: &str,
    created_at: u64,
    model: &str,
    status: &str,
    incomplete_details: Value,
    output: &[Value],
    output_text: &str,
    usage: Option<Value>,
) -> Value {
    let mut obj = json!({
        "id": resp_id, "object": "response", "created_at": created_at, "status": status,
        "error": Value::Null, "incomplete_details": incomplete_details, "model": model,
        "output": output, "output_text": output_text
    });
    if let Some(u) = usage
        && let Some(map) = obj.as_object_mut()
    {
        map.insert("usage".into(), u);
    }
    obj
}

fn usage_json(input_tokens: usize, output_tokens: usize) -> Value {
    json!({
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens.saturating_add(output_tokens)
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_responses_buffered_json(
    resp_id: &str,
    created_at: u64,
    model: &str,
    finish_reason: &str,
    reasoning: &str,
    content: &str,
    tool_calls: &[ParsedToolCall],
    input_tokens: usize,
    output_tokens: usize,
) -> Value {
    let is_incomplete = finish_reason == "length";
    let status = if is_incomplete { "incomplete" } else { "completed" };
    let incomplete_details = if is_incomplete { json!({ "reason": "max_output_tokens" }) } else { Value::Null };

    let mut output = Vec::new();
    if !reasoning.is_empty() {
        output.push(reasoning_item(&format!("rs_{resp_id}"), status, reasoning));
    }
    if !content.is_empty() || tool_calls.is_empty() {
        output.push(message_item(&format!("msg_{resp_id}"), status, content));
    }
    for tc in tool_calls {
        output.push(function_call_item(&format!("fc_{}_{}", resp_id, tc.index), "completed", tc, &tc.arguments));
    }

    response_envelope(
        resp_id, created_at, model, status, incomplete_details, &output, content,
        Some(usage_json(input_tokens, output_tokens)),
    )
}

struct OpenTextItem {
    output_index: usize,
    item_id: String,
    text: String,
}

pub(crate) struct ResponsesSseEmitter {
    resp_id: String,
    created_at: u64,
    model: String,
    seq: u64,
    next_output_index: usize,
    active_reasoning: Option<OpenTextItem>,
    active_message: Option<OpenTextItem>,
    completed_items: Vec<Value>,
    total_content: String,
}

impl ResponsesSseEmitter {
    pub(crate) fn new(resp_id: &str, created_at: u64, model: &str) -> Self {
        Self {
            resp_id: resp_id.to_string(),
            created_at,
            model: model.to_string(),
            seq: 0,
            next_output_index: 0,
            active_reasoning: None,
            active_message: None,
            completed_items: Vec::new(),
            total_content: String::new(),
        }
    }

    fn frame(&mut self, event_name: &str, mut payload: Value) -> String {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("type".into(), Value::String(event_name.into()));
            obj.insert("sequence_number".into(), Value::from(self.seq));
        }
        self.seq += 1;
        format!("event: {event_name}\ndata: {payload}\n\n")
    }

    pub(crate) fn emit_start(&mut self) -> Vec<String> {
        let resp = response_envelope(
            &self.resp_id, self.created_at, &self.model, "in_progress",
            Value::Null, &self.completed_items, &self.total_content, None,
        );
        vec![
            self.frame("response.created", json!({ "response": resp })),
            self.frame("response.in_progress", json!({ "response": resp })),
        ]
    }

    pub(crate) fn emit_event(&mut self, ev: &OutputEvent) -> Vec<String> {
        let mut frames = Vec::new();
        match ev {
            OutputEvent::Reasoning(delta) if !delta.is_empty() => {
                self.close_message(&mut frames, "completed");
                if self.active_reasoning.is_none() {
                    let output_index = self.next_output_index;
                    self.next_output_index += 1;
                    let item_id = format!("rs_{}_{}", self.resp_id, output_index);
                    let item = json!({ "id": item_id, "type": "reasoning", "status": "in_progress", "summary": [], "content": [] });
                    frames.push(self.frame("response.output_item.added", json!({ "output_index": output_index, "item": item })));
                    self.active_reasoning = Some(OpenTextItem { output_index, item_id, text: String::new() });
                }
                let st = self.active_reasoning.as_mut().unwrap();
                st.text.push_str(delta);
                let (item_id, output_index) = (st.item_id.clone(), st.output_index);
                frames.push(self.frame(
                    "response.reasoning_text.delta",
                    json!({ "item_id": item_id, "output_index": output_index, "content_index": 0, "delta": delta }),
                ));
            }
            OutputEvent::Content(delta) if !delta.is_empty() => {
                self.close_reasoning(&mut frames, "completed");
                if self.active_message.is_none() {
                    let output_index = self.next_output_index;
                    self.next_output_index += 1;
                    let item_id = format!("msg_{}_{}", self.resp_id, output_index);
                    let item = json!({ "id": item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": [] });
                    frames.push(self.frame("response.output_item.added", json!({ "output_index": output_index, "item": item })));
                    frames.push(self.frame(
                        "response.content_part.added",
                        json!({ "item_id": item_id, "output_index": output_index, "content_index": 0, "part": output_text_part("") }),
                    ));
                    self.active_message = Some(OpenTextItem { output_index, item_id, text: String::new() });
                }
                self.total_content.push_str(delta);
                let st = self.active_message.as_mut().unwrap();
                st.text.push_str(delta);
                let (item_id, output_index) = (st.item_id.clone(), st.output_index);
                frames.push(self.frame(
                    "response.output_text.delta",
                    json!({ "item_id": item_id, "output_index": output_index, "content_index": 0, "delta": delta }),
                ));
            }
            OutputEvent::ToolCall(tc) => {
                self.close_reasoning(&mut frames, "completed");
                self.close_message(&mut frames, "completed");
                let output_index = self.next_output_index;
                self.next_output_index += 1;
                let item_id = format!("fc_{}_{}", self.resp_id, tc.index);
                frames.push(self.frame("response.output_item.added", json!({ "output_index": output_index, "item": function_call_item(&item_id, "in_progress", tc, "") })));
                if !tc.arguments.is_empty() {
                    frames.push(self.frame("response.function_call_arguments.delta", json!({ "item_id": item_id, "output_index": output_index, "delta": tc.arguments })));
                }
                frames.push(self.frame("response.function_call_arguments.done", json!({ "item_id": item_id, "output_index": output_index, "name": tc.name, "arguments": tc.arguments })));
                let done_item = function_call_item(&item_id, "completed", tc, &tc.arguments);
                self.completed_items.push(done_item.clone());
                frames.push(self.frame("response.output_item.done", json!({ "output_index": output_index, "item": done_item })));
            }
            OutputEvent::Reasoning(_) | OutputEvent::Content(_) | OutputEvent::StopMatched => {}
        }
        frames
    }

    pub(crate) fn emit_done(&mut self, finish_reason: &str, input_tokens: usize, output_tokens: usize) -> Vec<String> {
        let mut frames = Vec::new();
        let is_incomplete = finish_reason == "length";
        let status = if is_incomplete { "incomplete" } else { "completed" };
        self.close_reasoning(&mut frames, status);
        self.close_message(&mut frames, status);
        let incomplete_details = if is_incomplete { json!({ "reason": "max_output_tokens" }) } else { Value::Null };
        let final_resp = response_envelope(
            &self.resp_id, self.created_at, &self.model, status, incomplete_details,
            &self.completed_items, &self.total_content, Some(usage_json(input_tokens, output_tokens)),
        );
        let ev = if is_incomplete { "response.incomplete" } else { "response.completed" };
        frames.push(self.frame(ev, json!({ "response": final_resp })));
        frames
    }

    pub(crate) fn emit_error(&mut self, code: &str, msg: &str) -> String {
        self.frame("error", json!({ "code": code, "message": msg, "param": Value::Null }))
    }

    fn close_reasoning(&mut self, frames: &mut Vec<String>, status: &str) {
        let Some(st) = self.active_reasoning.take() else { return };
        frames.push(self.frame("response.reasoning_text.done", json!({ "item_id": st.item_id, "output_index": st.output_index, "content_index": 0, "text": st.text })));
        let done_item = reasoning_item(&st.item_id, status, &st.text);
        self.completed_items.push(done_item.clone());
        frames.push(self.frame("response.output_item.done", json!({ "output_index": st.output_index, "item": done_item })));
    }

    fn close_message(&mut self, frames: &mut Vec<String>, status: &str) {
        let Some(st) = self.active_message.take() else { return };
        let part = output_text_part(&st.text);
        frames.push(self.frame("response.output_text.done", json!({ "item_id": st.item_id, "output_index": st.output_index, "content_index": 0, "text": st.text })));
        frames.push(self.frame("response.content_part.done", json!({ "item_id": st.item_id, "output_index": st.output_index, "content_index": 0, "part": part })));
        let done_item = message_item(&st.item_id, status, &st.text);
        self.completed_items.push(done_item.clone());
        frames.push(self.frame("response.output_item.done", json!({ "output_index": st.output_index, "item": done_item })));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_empty_previous_response_id() {
        let req: ResponsesRequest = serde_json::from_str(
            r#"{"model": "qwen", "previous_response_id": "resp_123", "input": "hello"}"#,
        )
        .unwrap();
        let err = req.into_chat_request().unwrap_err().to_string();
        assert!(err.contains("previous_response_id"), "err={err}");
    }

    #[test]
    fn translates_items_tools_and_reasoning_effort() {
        let req: ResponsesRequest = serde_json::from_str(
            r#"{
                "model": "qwen",
                "instructions": "Be concise.",
                "store": false,
                "metadata": {"k": "v"},
                "max_output_tokens": 128,
                "stream": true,
                "reasoning": {"effort": "low"},
                "tools": [
                    {"type": "function", "name": "lookup", "description": "Find", "parameters": {"type": "object"}},
                    {"type": "function", "function": {"name": "calc"}}
                ],
                "input": [
                    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "find x"}]},
                    {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{\"q\":\"x\"}"},
                    {"type": "function_call_output", "call_id": "call_1", "output": "42"}
                ]
            }"#,
        )
        .unwrap();
        assert!(req.is_streaming());
        let chat = req.into_chat_request().unwrap();
        assert_eq!(chat.effective_max_tokens(), Some(128));
        assert_eq!(chat.effective_enable_thinking(), Some(true));
        assert!(chat.has_active_tools());
        assert_eq!(chat.messages.len(), 4);
        assert_eq!(chat.messages[0].role, "system");
        assert_eq!(chat.messages[1].content, "find x");
        assert_eq!(chat.messages[2].role, "assistant");
        assert_eq!(chat.messages[2].tool_calls.as_ref().unwrap()[0].function.name, "lookup");
        assert_eq!(chat.messages[3].role, "tool");
        assert_eq!(chat.messages[3].content, "42");
    }

    #[test]
    fn buffered_json_marks_incomplete_on_length_and_emits_tool_calls() {
        let incomplete = build_responses_buffered_json(
            "resp_1", 1700000000, "accord", "length", "thinking", "partial", &[], 10, 20,
        );
        assert_eq!(incomplete["status"], "incomplete");
        assert_eq!(incomplete["incomplete_details"]["reason"], "max_output_tokens");
        assert_eq!(incomplete["output"][0]["type"], "reasoning");
        assert_eq!(incomplete["output"][0]["status"], "incomplete");
        assert_eq!(incomplete["output"][1]["type"], "message");
        assert_eq!(incomplete["output"][1]["status"], "incomplete");
        assert_eq!(incomplete["usage"]["total_tokens"], 30);

        let with_tool = build_responses_buffered_json(
            "resp_2",
            1700000000,
            "accord",
            "tool_calls",
            "",
            "",
            &[ParsedToolCall {
                id: "call_accord_2_0".into(),
                index: 0,
                name: "get_time".into(),
                arguments: "{}".into(),
            }],
            5,
            8,
        );
        assert_eq!(with_tool["status"], "completed");
        assert!(with_tool["incomplete_details"].is_null());
        assert_eq!(with_tool["output"].as_array().unwrap().len(), 1);
        assert_eq!(with_tool["output"][0]["type"], "function_call");
        assert_eq!(with_tool["output"][0]["call_id"], "call_accord_2_0");
    }

    #[test]
    fn sse_emitter_produces_valid_event_sequence_for_reasoning_text_and_tools() {
        let mut em = ResponsesSseEmitter::new("resp_9", 1700000000, "accord");
        let mut frames = em.emit_start();
        frames.extend(em.emit_event(&OutputEvent::Reasoning("hmm".into())));
        frames.extend(em.emit_event(&OutputEvent::Content("hi".into())));
        frames.extend(em.emit_event(&OutputEvent::ToolCall(ParsedToolCall {
            id: "call_accord_9_0".into(),
            index: 0,
            name: "ping".into(),
            arguments: r#"{"ok":true}"#.into(),
        })));
        frames.extend(em.emit_done("length", 3, 7));

        let joined = frames.concat();
        assert!(joined.contains("event: response.created\n"));
        assert!(joined.contains("event: response.in_progress\n"));
        assert!(joined.contains("event: response.reasoning_text.delta\n"));
        assert!(joined.contains("event: response.output_text.delta\n"));
        assert!(joined.contains("event: response.function_call_arguments.done\n"));
        assert!(joined.contains("event: response.incomplete\n"));
        assert!(joined.contains("\"max_output_tokens\""));

        let err_frame = em.emit_error("stream_error", "boom");
        assert!(err_frame.starts_with("event: error\ndata: "));
        assert!(err_frame.contains("\"boom\""));
        assert!(err_frame.contains("\"sequence_number\":"), "err_frame={err_frame}");

        // Reasoning cut off by `length` must carry `status: "incomplete"`.
        let mut em_inc = ResponsesSseEmitter::new("resp_10", 1700000000, "accord");
        let _ = em_inc.emit_start();
        let _ = em_inc.emit_event(&OutputEvent::Reasoning("truncated thought".into()));
        let done_inc = em_inc.emit_done("length", 3, 4).concat();
        assert!(done_inc.contains("\"type\":\"reasoning\""), "done_inc={done_inc}");
        assert!(done_inc.contains("\"status\":\"incomplete\""), "done_inc={done_inc}");
        assert!(!done_inc.contains("\"status\":\"completed\""), "done_inc={done_inc}");
    }
}

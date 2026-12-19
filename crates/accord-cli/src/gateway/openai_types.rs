//! OpenAI-compatible Chat Completions request schema, sampling validation,
//! and model-agnostic `LeaderChatMessage` rendering for Accord Gateway.
//!
//! Input: JSON payloads targeting `/v1/chat/completions` (or translated from `/v1/responses`).
//! Output: typed `ChatCompletionRequest` with tolerant deserialization and rendered
//! `Vec<accord_wire::LeaderChatMessage>` ready for `LeaderChatPrepare`.
//! Invariants: unknown client fields are ignored; `developer` normalizes to `system`;
//! empty stop sequences are dropped; sampling parameters are validated before admission.

use accord_wire::LeaderChatMessage;
use anyhow::{Result, ensure};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

/// Deserialize OpenAI `message.content` accepting `null`, omitted, a plain `String`,
/// or an array of content parts (`{"type":"text"|"input_text"|"output_text","text":"..."}`).
pub(crate) fn deserialize_message_content<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = Option::<Value>::deserialize(deserializer)?;
    extract_content_value(raw.as_ref()).map_err(serde::de::Error::custom)
}

pub(crate) fn extract_content_value(raw: Option<&Value>) -> std::result::Result<String, &'static str> {
    match raw {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    Value::String(s) => out.push_str(s),
                    Value::Object(map) => {
                        let kind = map.get("type").and_then(Value::as_str);
                        let is_text = matches!(
                            kind,
                            None | Some("text") | Some("input_text") | Some("output_text")
                        );
                        if is_text && let Some(text) = map.get("text").and_then(Value::as_str) {
                            out.push_str(text);
                        }
                    }
                    _ => {}
                }
            }
            Ok(out)
        }
        _ => Err("message content must be a string, array of content parts, or null"),
    }
}

fn deserialize_arguments_string<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(match Option::<Value>::deserialize(deserializer)? {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s,
        Some(other) => other.to_string(),
    })
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct IncomingToolCallFn {
    pub name: String,
    #[serde(default, deserialize_with = "deserialize_arguments_string")]
    pub arguments: String,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct IncomingToolCall {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(rename = "type", default)]
    pub call_type: Option<String>,
    pub function: IncomingToolCallFn,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, deserialize_with = "deserialize_message_content")]
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<IncomingToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

fn deserialize_null_default_bool<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<bool>::deserialize(deserializer)?.unwrap_or(false))
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct StreamOptions {
    #[serde(default, deserialize_with = "deserialize_null_default_bool")]
    pub include_usage: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum StopSpec {
    Single(String),
    Multiple(Vec<String>),
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ToolFunctionDef {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ToolDef {
    #[serde(rename = "type", default)]
    pub tool_type: Option<String>,
    #[serde(default)]
    pub function: Option<ToolFunctionDef>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
}

impl ToolDef {
    /// Normalize Chat Completions nested (`function: {name, ...}`) and Responses API
    /// flat (`type: "function", name, ...`) tool definitions into a `ToolFunctionDef`.
    pub(crate) fn resolved_function(&self) -> Option<ToolFunctionDef> {
        if let Some(ref kind) = self.tool_type
            && !kind.eq_ignore_ascii_case("function")
        {
            return None;
        }
        if let Some(ref f) = self.function {
            return (!f.name.is_empty()).then(|| f.clone());
        }
        let name = self.name.as_ref().filter(|n| !n.is_empty())?;
        Some(ToolFunctionDef {
            name: name.clone(),
            description: self.description.clone(),
            parameters: self.parameters.clone(),
        })
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub stop: Option<StopSpec>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub tools: Option<Vec<ToolDef>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

impl ChatCompletionRequest {
    pub fn effective_max_tokens(&self) -> Option<usize> {
        self.max_completion_tokens.or(self.max_tokens)
    }

    pub fn effective_repeat_penalty(&self) -> Option<f32> {
        self.repeat_penalty.or(self.repetition_penalty)
    }

    pub fn effective_enable_thinking(&self) -> Option<bool> {
        if let Some(v) = self.enable_thinking {
            return Some(v);
        }
        if let Some(v) = self
            .chat_template_kwargs
            .as_ref()
            .and_then(|kw| kw.get("enable_thinking"))
            .and_then(Value::as_bool)
        {
            return Some(v);
        }
        let effort = self.reasoning_effort.as_deref()?.trim();
        if effort.is_empty() {
            return None;
        }
        let disabled = effort.eq_ignore_ascii_case("none")
            || effort.eq_ignore_ascii_case("off")
            || effort.eq_ignore_ascii_case("disabled");
        Some(!disabled)
    }

    pub fn include_usage(&self) -> bool {
        self.stream_options.as_ref().is_some_and(|o| o.include_usage)
    }

    pub fn stop_sequences(&self) -> Vec<String> {
        match &self.stop {
            None => Vec::new(),
            Some(StopSpec::Single(s)) if !s.is_empty() => vec![s.clone()],
            Some(StopSpec::Single(_)) => Vec::new(),
            Some(StopSpec::Multiple(list)) => {
                list.iter().filter(|s| !s.is_empty()).cloned().collect()
            }
        }
    }

    pub fn has_active_tools(&self) -> bool {
        if let Some(Value::String(choice)) = &self.tool_choice
            && choice.eq_ignore_ascii_case("none")
        {
            return false;
        }
        self.tools
            .as_ref()
            .is_some_and(|tools| tools.iter().any(|t| t.resolved_function().is_some()))
    }

    pub fn validate_sampling(&self) -> Result<()> {
        if let Some(t) = self.temperature {
            ensure!(t.is_finite() && t >= 0.0, "temperature must be finite and >= 0.0");
        }
        if let Some(tp) = self.top_p {
            ensure!(
                tp.is_finite() && tp > 0.0 && tp <= 1.0,
                "top_p must be finite and within (0.0, 1.0]"
            );
        }
        if let Some(mp) = self.min_p {
            ensure!(
                mp.is_finite() && (0.0..=1.0).contains(&mp),
                "min_p must be finite and within [0.0, 1.0]"
            );
        }
        if let Some(rp) = self.repeat_penalty {
            ensure!(rp.is_finite() && rp > 0.0, "repeat_penalty must be finite and > 0.0");
        }
        if let Some(rp) = self.repetition_penalty {
            ensure!(
                rp.is_finite() && rp > 0.0,
                "repetition_penalty must be finite and > 0.0"
            );
        }
        Ok(())
    }
}

fn format_tool_instructions(req: &ChatCompletionRequest) -> Option<String> {
    if !req.has_active_tools() {
        return None;
    }
    let lines: Vec<String> = req
        .tools
        .as_ref()?
        .iter()
        .filter_map(ToolDef::resolved_function)
        .map(|func| {
            let mut f = serde_json::Map::new();
            f.insert("name".into(), Value::String(func.name));
            if let Some(desc) = func.description {
                f.insert("description".into(), Value::String(desc));
            }
            if let Some(params) = func.parameters {
                f.insert("parameters".into(), params);
            }
            serde_json::json!({ "type": "function", "function": Value::Object(f) }).to_string()
        })
        .collect();
    if lines.is_empty() {
        return None;
    }

    let mut block = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for line in &lines {
        block.push_str(line);
        block.push('\n');
    }
    block.push_str(
        "</tools>\n\nFor each function call, return a json object with function name and \
         arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n\
         {\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
    );

    if let Some(choice) = &req.tool_choice {
        if let Some(s) = choice.as_str() {
            if s.eq_ignore_ascii_case("required") {
                block.push_str("\nYou MUST call at least one tool in your response.");
            }
        } else if let Some(forced) = choice
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .or_else(|| choice.get("name").and_then(Value::as_str))
            && !forced.is_empty()
        {
            block.push_str(&format!(
                "\nYou MUST call the function `{forced}` in your response."
            ));
        }
    }
    Some(block)
}

fn format_assistant_tool_calls(content: &str, calls: &[IncomingToolCall]) -> String {
    let mut out = content.to_string();
    for call in calls {
        let trimmed = call.function.arguments.trim();
        let args_val = if trimmed.is_empty() {
            serde_json::json!({})
        } else {
            serde_json::from_str::<Value>(trimmed)
                .unwrap_or_else(|_| Value::String(call.function.arguments.clone()))
        };
        let payload = serde_json::json!({ "name": call.function.name, "arguments": args_val });
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str("<tool_call>\n");
        out.push_str(&payload.to_string());
        out.push_str("\n</tool_call>");
    }
    out
}

/// Normalize OpenAI messages into `LeaderChatMessage` entries (`developer` -> `system`,
/// `<tools>` system injection, historical `<tool_call>` blocks, `<tool_response>` user blocks).
pub(crate) fn render_leader_messages(req: &ChatCompletionRequest) -> Vec<LeaderChatMessage> {
    let mut out: Vec<LeaderChatMessage> = Vec::with_capacity(req.messages.len() + 1);
    let mut idx = 0usize;
    while idx < req.messages.len() {
        let msg = &req.messages[idx];
        if msg.role.eq_ignore_ascii_case("tool") {
            let mut combined = String::new();
            while idx < req.messages.len() && req.messages[idx].role.eq_ignore_ascii_case("tool") {
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str("<tool_response>\n");
                combined.push_str(&req.messages[idx].content);
                combined.push_str("\n</tool_response>");
                idx += 1;
            }
            out.push(LeaderChatMessage { role: "user".to_string(), content: combined });
            continue;
        }
        let role = if msg.role.eq_ignore_ascii_case("developer") {
            "system".to_string()
        } else {
            msg.role.clone()
        };
        let content = if role == "assistant"
            && let Some(ref calls) = msg.tool_calls
            && !calls.is_empty()
        {
            format_assistant_tool_calls(&msg.content, calls)
        } else {
            msg.content.clone()
        };
        out.push(LeaderChatMessage { role, content });
        idx += 1;
    }

    if let Some(tool_block) = format_tool_instructions(req) {
        if let Some(first) = out.first_mut()
            && first.role == "system"
        {
            if !first.content.is_empty() {
                first.content.push_str("\n\n");
            }
            first.content.push_str(&tool_block);
        } else {
            out.insert(0, LeaderChatMessage { role: "system".to_string(), content: tool_block });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserialize_content_accepts_string_null_omitted_and_part_arrays() {
        let body = r#"{
            "model": "qwen",
            "store": true,
            "metadata": {"source": "sdk"},
            "parallel_tool_calls": true,
            "messages": [
                {"role": "developer", "content": "Be brief."},
                {"role": "user", "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "input_text", "text": " world"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                    {"type": "output_text", "text": "!"}
                ]},
                {"role": "assistant", "content": null, "reasoning_content": "thought", "reasoning": "alt"},
                {"role": "assistant"}
            ]
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert_eq!(req.messages.len(), 4);
        assert_eq!(req.messages[0].content, "Be brief.");
        assert_eq!(req.messages[1].content, "hello world!");
        assert_eq!(req.messages[2].content, "");
        assert_eq!(req.messages[2].reasoning_content.as_deref(), Some("thought"));
        assert_eq!(req.messages[2].reasoning.as_deref(), Some("alt"));
        assert_eq!(req.messages[3].content, "");
    }

    #[test]
    fn sampling_validation_and_effective_helpers() {
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 100,
                "max_completion_tokens": 50,
                "min_p": 0.05,
                "top_k": 40,
                "repetition_penalty": 1.1,
                "stop": ["END", "", "STOP"],
                "stream_options": {"include_usage": true},
                "chat_template_kwargs": {"enable_thinking": false}
            }"#,
        )
        .unwrap();
        req.validate_sampling().unwrap();
        assert_eq!(req.effective_max_tokens(), Some(50));
        assert_eq!(req.effective_repeat_penalty(), Some(1.1));
        assert_eq!(req.effective_enable_thinking(), Some(false));
        assert!(req.include_usage());
        assert_eq!(req.stop_sequences(), vec!["END", "STOP"]);

        assert!(ChatCompletionRequest { min_p: Some(1.5), ..Default::default() }.validate_sampling().is_err());
        assert!(ChatCompletionRequest { repetition_penalty: Some(0.0), ..Default::default() }.validate_sampling().is_err());
        assert_eq!(
            ChatCompletionRequest { reasoning_effort: Some("none".into()), ..Default::default() }
                .effective_enable_thinking(),
            Some(false)
        );
        assert_eq!(
            ChatCompletionRequest { reasoning_effort: Some("high".into()), ..Default::default() }
                .effective_enable_thinking(),
            Some(true)
        );
    }

    #[test]
    fn render_leader_messages_normalizes_developer_tools_and_tool_roundtrip() {
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "messages": [
                    {"role": "developer", "content": "You are helpful."},
                    {"role": "user", "content": "Weather in Tokyo?"},
                    {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}
                        }]
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": 21}"},
                    {"role": "tool", "tool_call_id": "call_2", "content": "{\"humidity\": 50}"}
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Fetch weather",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
                    }
                }]
            }"#,
        )
        .unwrap();

        assert!(req.has_active_tools());
        let rendered = render_leader_messages(&req);
        assert_eq!(rendered.len(), 4);
        assert_eq!(rendered[0].role, "system");
        assert!(rendered[0].content.starts_with("You are helpful.\n\n# Tools"));
        assert!(rendered[0].content.contains("<tools>"));
        assert!(rendered[0].content.contains("get_weather"));
        assert_eq!(rendered[1].role, "user");
        assert_eq!(rendered[2].role, "assistant");
        assert!(rendered[2].content.contains("<tool_call>"));
        assert!(rendered[2].content.contains("\"city\":\"Tokyo\""));
        assert_eq!(rendered[3].role, "user");
        assert!(rendered[3].content.contains("<tool_response>\n{\"temp_c\": 21}\n</tool_response>"));
        assert!(rendered[3].content.contains("<tool_response>\n{\"humidity\": 50}\n</tool_response>"));
    }

    #[test]
    fn tool_choice_none_disables_active_tools() {
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "name": "ping"}],
                "tool_choice": "none"
            }"#,
        )
        .unwrap();
        assert!(!req.has_active_tools());
        let rendered = render_leader_messages(&req);
        assert_eq!(rendered.len(), 1);
        assert_eq!(rendered[0].role, "user");
    }

    #[test]
    fn stream_options_accepts_null_and_omitted_include_usage_as_false() {
        let req_null: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "messages": [{"role": "user", "content": "hi"}],
                "stream_options": {"include_usage": null}
            }"#,
        )
        .unwrap();
        assert!(!req_null.include_usage());

        let req_empty: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "messages": [{"role": "user", "content": "hi"}],
                "stream_options": {}
            }"#,
        )
        .unwrap();
        assert!(!req_empty.include_usage());

        let req_outer_null: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "messages": [{"role": "user", "content": "hi"}],
                "stream_options": null
            }"#,
        )
        .unwrap();
        assert!(!req_outer_null.include_usage());
    }
}

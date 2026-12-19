//! Tool-call payload parser for OpenAI-compatible JSON and Qwen XML blocks.
//!
//! Input: request sequence number, tool index, and raw `<tool_call>...</tool_call>` inner body.
//! Output: `Some(ParsedToolCall)` with normalized JSON-string `arguments`, or `None` on invalid input.
//! Invariants: tries standard JSON object format first, then falls back to Qwen3.5/3.6/3.8/4 XML
//! `<function=NAME>` with `<parameter=KEY>VALUE</parameter>` blocks (with or without `</function>`).
//! Malformed payloads always return `None` so callers degrade cleanly to plain `OutputEvent::Content`.

use serde_json::{Map, Value};

use super::output_parser::ParsedToolCall;

const XML_FN_OPEN: &str = "<function=";
const XML_FN_CLOSE: &str = "</function>";
const XML_PARAM_OPEN: &str = "<parameter=";
const XML_PARAM_CLOSE: &str = "</parameter>";

/// Parse the inner body of a `<tool_call>...</tool_call>` block into a `ParsedToolCall`.
pub(crate) fn parse_tool_call_body(
    req_num: u64,
    index: usize,
    raw_body: &str,
) -> Option<ParsedToolCall> {
    if let Some(parsed) = parse_json_tool_call(req_num, index, raw_body) {
        return Some(parsed);
    }
    parse_xml_tool_call(req_num, index, raw_body)
}

fn make_parsed_tool_call(
    req_num: u64,
    index: usize,
    name: &str,
    arguments: String,
) -> ParsedToolCall {
    ParsedToolCall {
        id: format!("call_accord_{req_num}_{index}"),
        index,
        name: name.to_string(),
        arguments,
    }
}

fn parse_json_tool_call(req_num: u64, index: usize, raw_body: &str) -> Option<ParsedToolCall> {
    let val: Value = serde_json::from_str(raw_body.trim()).ok()?;
    let obj = val.as_object()?;
    let name = obj.get("name")?.as_str()?.trim();
    if name.is_empty() {
        return None;
    }
    let arguments = match obj.get("arguments") {
        None | Some(Value::Null) => "{}".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    };
    Some(make_parsed_tool_call(req_num, index, name, arguments))
}

fn parse_xml_tool_call(req_num: u64, index: usize, raw_body: &str) -> Option<ParsedToolCall> {
    let rest = raw_body.trim_start().strip_prefix(XML_FN_OPEN)?;
    let gt_pos = rest.find('>')?;
    let name = rest[..gt_pos].trim();
    if name.is_empty() || name.contains('<') || name.contains('\n') || name.contains('\r') {
        return None;
    }

    let after_name = &rest[gt_pos + 1..];
    let body = match after_name.find(XML_FN_CLOSE) {
        Some(end) => {
            if !after_name[end + XML_FN_CLOSE.len()..].trim().is_empty() {
                return None;
            }
            &after_name[..end]
        }
        None => after_name,
    };

    let mut params = Map::new();
    let mut cursor = body;
    while let Some(open_rel) = cursor.find(XML_PARAM_OPEN) {
        if !cursor[..open_rel].trim().is_empty() {
            return None;
        }
        let after_open = &cursor[open_rel + XML_PARAM_OPEN.len()..];
        let key_end = after_open.find('>')?;
        let key = after_open[..key_end].trim();
        if key.is_empty() || key.contains('<') || key.contains('\n') || key.contains('\r') {
            return None;
        }
        let after_key = &after_open[key_end + 1..];
        let close_rel = after_key.find(XML_PARAM_CLOSE)?;
        let raw_val = &after_key[..close_rel];
        params.insert(key.to_string(), parse_xml_param_value(raw_val));
        cursor = &after_key[close_rel + XML_PARAM_CLOSE.len()..];
    }

    if !cursor.trim().is_empty() {
        return None;
    }

    let arguments = Value::Object(params).to_string();
    Some(make_parsed_tool_call(req_num, index, name, arguments))
}

fn strip_single_edge_newlines(s: &str) -> &str {
    let s = s.strip_prefix("\r\n").or_else(|| s.strip_prefix('\n')).unwrap_or(s);
    s.strip_suffix("\r\n").or_else(|| s.strip_suffix('\n')).unwrap_or(s)
}

fn parse_xml_param_value(raw_val: &str) -> Value {
    let val_str = strip_single_edge_newlines(raw_val);
    let trimmed = val_str.trim();
    if !trimmed.is_empty()
        && !trimmed.starts_with('"')
        && let Ok(parsed) = serde_json::from_str::<Value>(trimmed)
        && !parsed.is_string()
    {
        return parsed;
    }
    Value::String(val_str.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_payload_remains_primary_format() {
        let tc = parse_tool_call_body(
            3,
            0,
            r#"{"name":"search","arguments":{"q":"rust","limit":5}}"#,
        )
        .unwrap();
        assert_eq!(tc.id, "call_accord_3_0");
        assert_eq!(tc.index, 0);
        assert_eq!(tc.name, "search");
        let v: Value = serde_json::from_str(&tc.arguments).unwrap();
        assert_eq!(v, json!({"q": "rust", "limit": 5}));

        let empty_args = parse_tool_call_body(3, 1, r#"{"name":"ping"}"#).unwrap();
        assert_eq!(empty_args.arguments, "{}");
        assert!(parse_tool_call_body(3, 2, r#"{"name":"  "}"#).is_none());
    }

    #[test]
    fn xml_payload_parses_with_and_without_closing_function_tag() {
        let with_close = concat!(
            "\n<function=get_weather>\n",
            "<parameter=location>\nTokyo\n</parameter>\n",
            "</function>\n",
        );
        let tc = parse_tool_call_body(10, 0, with_close).unwrap();
        assert_eq!(tc.id, "call_accord_10_0");
        assert_eq!(tc.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(&tc.arguments).unwrap(),
            json!({"location": "Tokyo"})
        );

        let without_close = "\n<function=get_weather>\n<parameter=location>\nTokyo\n</parameter>\n";
        let tc2 = parse_tool_call_body(10, 1, without_close).unwrap();
        assert_eq!(tc2.id, "call_accord_10_1");
        assert_eq!(tc2.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(&tc2.arguments).unwrap(),
            json!({"location": "Tokyo"})
        );
    }

    #[test]
    fn xml_payload_handles_zero_parameters_and_typed_values() {
        let zero = parse_tool_call_body(11, 0, "<function=get_time></function>").unwrap();
        assert_eq!(zero.name, "get_time");
        assert_eq!(zero.arguments, "{}");

        let zero_omitted = parse_tool_call_body(11, 1, "<function=get_time>\n").unwrap();
        assert_eq!(zero_omitted.name, "get_time");
        assert_eq!(zero_omitted.arguments, "{}");

        let multi = concat!(
            "<function=run_query>\n",
            "<parameter=flag>\ntrue\n</parameter>\n",
            "<parameter=disabled>\nfalse\n</parameter>\n",
            "<parameter=optional>\nnull\n</parameter>\n",
            "<parameter=count>\n42\n</parameter>\n",
            "<parameter=ratio>\n3.5\n</parameter>\n",
            "<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n",
            "<parameter=meta>\n{\"env\":\"prod\"}\n</parameter>\n",
            "<parameter=quoted>\n\"literal\"\n</parameter>\n",
            "<parameter=padded_quoted>\n  \"kept\"  \n</parameter>\n",
            "<parameter=zip>\n007\n</parameter>\n",
            "</function>",
        );
        let tc = parse_tool_call_body(11, 2, multi).unwrap();
        let v: Value = serde_json::from_str(&tc.arguments).unwrap();
        assert_eq!(v["flag"], json!(true));
        assert_eq!(v["disabled"], json!(false));
        assert_eq!(v["optional"], Value::Null);
        assert_eq!(v["count"], json!(42));
        assert_eq!(v["ratio"], json!(3.5));
        assert_eq!(v["tags"], json!(["a", "b"]));
        assert_eq!(v["meta"], json!({"env": "prod"}));
        assert_eq!(v["quoted"], json!("\"literal\""));
        assert_eq!(v["padded_quoted"], json!("  \"kept\"  "));
        assert_eq!(v["zip"], json!("007"));
    }

    #[test]
    fn xml_payload_preserves_multiline_code_indentation_and_crlf() {
        let raw = concat!(
            "<function=write_py>\r\n",
            "<parameter=code>\r\n",
            "    def add(a, b):\r\n",
            "        return a + b\r\n",
            "</parameter>\r\n",
            "</function>",
        );
        let tc = parse_tool_call_body(12, 0, raw).unwrap();
        let v: Value = serde_json::from_str(&tc.arguments).unwrap();
        assert_eq!(
            v["code"],
            json!("    def add(a, b):\r\n        return a + b")
        );
    }

    #[test]
    fn malformed_xml_payloads_return_none() {
        let cases = [
            "",
            "<function=  ></function>",
            "<function=unclosed",
            "<function=bad\n<parameter=a>1</parameter>",
            "<function=ok><parameter=missing_end>1",
            "<function=ok><parameter=missing_gt</parameter>",
            "<function=ok><parameter=>empty_key</parameter>",
            "<function=ok><unknown>x</unknown></function>",
            "<function=ok><parameter=a>1</parameter>stray</function>",
            "<function=ok></function>trailing",
            "prefix <function=ok></function>",
        ];
        for raw in cases {
            assert!(
                parse_tool_call_body(13, 0, raw).is_none(),
                "expected None for malformed input: {raw:?}"
            );
        }
    }
}

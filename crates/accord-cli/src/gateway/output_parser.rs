//! Incremental streaming parser separating reasoning blocks, tool calls, and stop sequences.
//!
//! Input: UTF-8 token pieces from `CompletionSession` plus request ID, stop list, and tool flag.
//! Output: ordered `OutputEvent` slices (`Reasoning`, `Content`, `ToolCall`, `StopMatched`).
//! Invariants: partial tag and stop-sequence prefixes buffer across arbitrary UTF-8 splits
//! without splitting multi-byte codepoints; stop strings are never emitted; malformed tool payloads
//! degrade cleanly to `OutputEvent::Content`.

const OPEN_THINK: &str = "<think>";
const CLOSE_THINK: &str = "</think>";
const OPEN_CHANNEL_LF: &str = "<|channel>thought\n";
const OPEN_CHANNEL_CRLF: &str = "<|channel>thought\r\n";
const CLOSE_CHANNEL: &str = "<channel|>";
const OPEN_TOOL_CALL: &str = "<tool_call>";
const CLOSE_TOOL_CALL: &str = "</tool_call>";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParsedToolCall {
    pub(crate) id: String,
    pub(crate) index: usize,
    pub(crate) name: String,
    pub(crate) arguments: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum OutputEvent {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
    StopMatched,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParserMode {
    Normal,
    InReasoning { close_tag: &'static str },
    InToolCall,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpenTagKind {
    Reasoning(&'static str),
    ToolCall,
}

pub(crate) struct StreamOutputParser {
    req_num: u64,
    stop_sequences: Vec<String>,
    parse_tools: bool,
    stop_buf: String,
    tag_buf: String,
    tool_buf: String,
    mode: ParserMode,
    strip_leading_open_tags: &'static [&'static str],
    next_tool_index: usize,
    had_tool_calls: bool,
    stop_matched: bool,
    finished: bool,
}

impl StreamOutputParser {
    pub(crate) fn new(req_num: u64, stop_sequences: Vec<String>, parse_tools: bool) -> Self {
        Self::new_with_initial_reasoning(req_num, stop_sequences, parse_tools, None)
    }

    pub(crate) fn new_with_initial_reasoning(
        req_num: u64,
        stop_sequences: Vec<String>,
        parse_tools: bool,
        initial_close_tag: Option<&str>,
    ) -> Self {
        let stop_sequences = stop_sequences
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        let (mode, strip_leading_open_tags): (ParserMode, &'static [&'static str]) =
            match initial_close_tag {
                Some(CLOSE_THINK) => (
                    ParserMode::InReasoning { close_tag: CLOSE_THINK },
                    &[OPEN_THINK],
                ),
                Some(CLOSE_CHANNEL) => (
                    ParserMode::InReasoning { close_tag: CLOSE_CHANNEL },
                    &[OPEN_CHANNEL_CRLF, OPEN_CHANNEL_LF],
                ),
                _ => (ParserMode::Normal, &[]),
            };
        Self {
            req_num,
            stop_sequences,
            parse_tools,
            stop_buf: String::new(),
            tag_buf: String::new(),
            tool_buf: String::new(),
            mode,
            strip_leading_open_tags,
            next_tool_index: 0,
            had_tool_calls: false,
            stop_matched: false,
            finished: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn push(&mut self, piece: &str) -> Vec<OutputEvent> {
        let mut out = Vec::new();
        self.push_into(piece, &mut out);
        out
    }

    /// Push a UTF-8 token piece into a caller-reused event buffer.
    ///
    /// Fast path: every reasoning/tool tag begins with `'<'`, so when `stop_sequences` is empty,
    /// `tag_buf` is empty, and `piece` contains no `'<'`, dispatch directly without scanning or
    /// buffering into `tag_buf`.
    pub(crate) fn push_into(&mut self, piece: &str, out: &mut Vec<OutputEvent>) {
        if self.stop_matched || self.finished || piece.is_empty() {
            return;
        }
        if self.stop_sequences.is_empty() {
            self.feed_tag_text(piece, out);
            return;
        }

        self.stop_buf.push_str(piece);
        if let Some(pos) = find_earliest_stop(&self.stop_buf, &self.stop_sequences) {
            let before = self.stop_buf[..pos].to_string();
            self.stop_buf.clear();
            if !before.is_empty() {
                self.feed_tag_text(&before, out);
            }
            self.flush_tag_state(out);
            self.stop_matched = true;
            self.finished = true;
            out.push(OutputEvent::StopMatched);
            return;
        }

        let hold = longest_prefix_suffix_strings(&self.stop_buf, &self.stop_sequences);
        let safe_len = self.stop_buf.len().saturating_sub(hold);
        if safe_len > 0 {
            let safe = self.stop_buf[..safe_len].to_string();
            self.stop_buf.drain(..safe_len);
            self.feed_tag_text(&safe, out);
        }
    }

    pub(crate) fn finish(&mut self) -> Vec<OutputEvent> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;
        let mut out = Vec::new();
        if !self.stop_buf.is_empty() {
            let rem = std::mem::take(&mut self.stop_buf);
            self.feed_tag_text(&rem, &mut out);
        }
        self.flush_tag_state(&mut out);
        out
    }

    pub(crate) fn had_tool_calls(&self) -> bool {
        self.had_tool_calls
    }

    pub(crate) fn matched_stop(&self) -> bool {
        self.stop_matched
    }

    fn feed_tag_text(&mut self, text: &str, out: &mut Vec<OutputEvent>) {
        if text.is_empty() {
            return;
        }
        if self.tag_buf.is_empty()
            && self.strip_leading_open_tags.is_empty()
            && !text.as_bytes().contains(&b'<')
        {
            match self.mode {
                ParserMode::Normal => push_content(out, text),
                ParserMode::InReasoning { .. } => push_reasoning(out, text),
                ParserMode::InToolCall => self.tool_buf.push_str(text),
            }
            return;
        }
        self.tag_buf.push_str(text);
        loop {
            match self.mode {
                ParserMode::Normal => {
                    if !self.step_normal(out) {
                        break;
                    }
                }
                ParserMode::InReasoning { close_tag } => {
                    if let Some(cont) = self.try_strip_leading_open_tag() {
                        if cont {
                            continue;
                        }
                        break;
                    }
                    if !self.step_reasoning(close_tag, out) {
                        break;
                    }
                }
                ParserMode::InToolCall => {
                    if !self.step_tool_call(out) {
                        break;
                    }
                }
            }
        }
    }

    fn try_strip_leading_open_tag(&mut self) -> Option<bool> {
        if self.strip_leading_open_tags.is_empty() {
            return None;
        }
        let ws_len = self.tag_buf.len() - self.tag_buf.trim_start().len();
        if ws_len == self.tag_buf.len() {
            return Some(false);
        }
        let rest = &self.tag_buf[ws_len..];
        for &open_tag in self.strip_leading_open_tags {
            if rest.starts_with(open_tag) {
                self.tag_buf.drain(..ws_len + open_tag.len());
                self.strip_leading_open_tags = &[];
                return Some(true);
            }
        }
        if self
            .strip_leading_open_tags
            .iter()
            .any(|open_tag| open_tag.starts_with(rest))
        {
            return Some(false);
        }
        self.strip_leading_open_tags = &[];
        None
    }

    fn step_normal(&mut self, out: &mut Vec<OutputEvent>) -> bool {
        let mut earliest: Option<(usize, usize, OpenTagKind)> = None;
        let candidates: &[(&str, OpenTagKind)] = if self.parse_tools {
            &[
                (OPEN_THINK, OpenTagKind::Reasoning(CLOSE_THINK)),
                (OPEN_CHANNEL_LF, OpenTagKind::Reasoning(CLOSE_CHANNEL)),
                (OPEN_CHANNEL_CRLF, OpenTagKind::Reasoning(CLOSE_CHANNEL)),
                (OPEN_TOOL_CALL, OpenTagKind::ToolCall),
            ]
        } else {
            &[
                (OPEN_THINK, OpenTagKind::Reasoning(CLOSE_THINK)),
                (OPEN_CHANNEL_LF, OpenTagKind::Reasoning(CLOSE_CHANNEL)),
                (OPEN_CHANNEL_CRLF, OpenTagKind::Reasoning(CLOSE_CHANNEL)),
            ]
        };

        for &(tag, kind) in candidates {
            if let Some(pos) = self.tag_buf.find(tag) {
                let replace = match earliest {
                    None => true,
                    Some((best_pos, _, _)) => pos < best_pos,
                };
                if replace {
                    earliest = Some((pos, tag.len(), kind));
                }
            }
        }

        if let Some((pos, tag_len, kind)) = earliest {
            if pos > 0 {
                push_content(out, &self.tag_buf[..pos]);
            }
            self.tag_buf.drain(..pos + tag_len);
            match kind {
                OpenTagKind::Reasoning(close_tag) => {
                    self.mode = ParserMode::InReasoning { close_tag };
                }
                OpenTagKind::ToolCall => {
                    self.tool_buf.clear();
                    self.mode = ParserMode::InToolCall;
                }
            }
            return true;
        }

        let needles: &[&str] = if self.parse_tools {
            &[
                OPEN_THINK,
                OPEN_CHANNEL_LF,
                OPEN_CHANNEL_CRLF,
                OPEN_TOOL_CALL,
            ]
        } else {
            &[OPEN_THINK, OPEN_CHANNEL_LF, OPEN_CHANNEL_CRLF]
        };
        let hold = longest_prefix_suffix(&self.tag_buf, needles);
        let safe_len = self.tag_buf.len().saturating_sub(hold);
        if safe_len > 0 {
            push_content(out, &self.tag_buf[..safe_len]);
            self.tag_buf.drain(..safe_len);
        }
        false
    }

    fn step_reasoning(&mut self, close_tag: &'static str, out: &mut Vec<OutputEvent>) -> bool {
        if let Some(pos) = self.tag_buf.find(close_tag) {
            if pos > 0 {
                push_reasoning(out, &self.tag_buf[..pos]);
            }
            self.tag_buf.drain(..pos + close_tag.len());
            self.mode = ParserMode::Normal;
            return true;
        }
        let hold = longest_prefix_suffix(&self.tag_buf, &[close_tag]);
        let safe_len = self.tag_buf.len().saturating_sub(hold);
        if safe_len > 0 {
            push_reasoning(out, &self.tag_buf[..safe_len]);
            self.tag_buf.drain(..safe_len);
        }
        false
    }

    fn step_tool_call(&mut self, out: &mut Vec<OutputEvent>) -> bool {
        if let Some(pos) = self.tag_buf.find(CLOSE_TOOL_CALL) {
            self.tool_buf.push_str(&self.tag_buf[..pos]);
            self.tag_buf.drain(..pos + CLOSE_TOOL_CALL.len());
            let raw = std::mem::take(&mut self.tool_buf);
            if let Some(parsed) = super::tool_call_parse::parse_tool_call_body(
                self.req_num,
                self.next_tool_index,
                &raw,
            ) {
                self.next_tool_index += 1;
                self.had_tool_calls = true;
                out.push(OutputEvent::ToolCall(parsed));
            } else {
                let fallback = format!("{OPEN_TOOL_CALL}{raw}{CLOSE_TOOL_CALL}");
                push_content(out, &fallback);
            }
            self.mode = ParserMode::Normal;
            return true;
        }
        let hold = longest_prefix_suffix(&self.tag_buf, &[CLOSE_TOOL_CALL]);
        let safe_len = self.tag_buf.len().saturating_sub(hold);
        if safe_len > 0 {
            self.tool_buf.push_str(&self.tag_buf[..safe_len]);
            self.tag_buf.drain(..safe_len);
        }
        false
    }

    fn flush_tag_state(&mut self, out: &mut Vec<OutputEvent>) {
        match self.mode {
            ParserMode::Normal => {
                if !self.tag_buf.is_empty() {
                    let rem = std::mem::take(&mut self.tag_buf);
                    push_content(out, &rem);
                }
            }
            ParserMode::InReasoning { .. } => {
                if !self.tag_buf.is_empty() {
                    let rem = std::mem::take(&mut self.tag_buf);
                    push_reasoning(out, &rem);
                }
            }
            ParserMode::InToolCall => {
                let mut rem = String::from(OPEN_TOOL_CALL);
                rem.push_str(&std::mem::take(&mut self.tool_buf));
                rem.push_str(&std::mem::take(&mut self.tag_buf));
                push_content(out, &rem);
            }
        }
        self.mode = ParserMode::Normal;
    }
}

fn push_content(out: &mut Vec<OutputEvent>, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(OutputEvent::Content(prev)) = out.last_mut() {
        prev.push_str(text);
    } else {
        out.push(OutputEvent::Content(text.to_string()));
    }
}

fn push_reasoning(out: &mut Vec<OutputEvent>, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(OutputEvent::Reasoning(prev)) = out.last_mut() {
        prev.push_str(text);
    } else {
        out.push(OutputEvent::Reasoning(text.to_string()));
    }
}

fn find_earliest_stop(buf: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for s in stops {
        if let Some(pos) = buf.find(s.as_str()) {
            best = Some(best.map_or(pos, |cur| cur.min(pos)));
        }
    }
    best
}

fn longest_prefix_suffix(buf: &str, needles: &[&str]) -> usize {
    let mut best = 0usize;
    for &needle in needles {
        best = best.max(longest_single_prefix_suffix(buf, needle));
    }
    best
}

fn longest_prefix_suffix_strings(buf: &str, needles: &[String]) -> usize {
    let mut best = 0usize;
    for needle in needles {
        best = best.max(longest_single_prefix_suffix(buf, needle.as_str()));
    }
    best
}

fn longest_single_prefix_suffix(buf: &str, needle: &str) -> usize {
    let max_len = needle.len().saturating_sub(1);
    if max_len == 0 || buf.is_empty() {
        return 0;
    }
    let mut start = buf.len().saturating_sub(max_len);
    while start < buf.len() && !buf.is_char_boundary(start) {
        start += 1;
    }
    while start < buf.len() {
        let suffix = &buf[start..];
        if needle.starts_with(suffix) {
            return suffix.len();
        }
        start += buf[start..].chars().next().map_or(1, char::len_utf8);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn collect_all(mut parser: StreamOutputParser, chunks: &[&str]) -> (Vec<OutputEvent>, bool, bool) {
        let mut all = Vec::new();
        for ch in chunks {
            for ev in parser.push(ch) {
                match (all.last_mut(), ev) {
                    (Some(OutputEvent::Content(prev)), OutputEvent::Content(s)) => prev.push_str(&s),
                    (Some(OutputEvent::Reasoning(prev)), OutputEvent::Reasoning(s)) => prev.push_str(&s),
                    (_, ev) => all.push(ev),
                }
            }
        }
        for ev in parser.finish() {
            match (all.last_mut(), ev) {
                (Some(OutputEvent::Content(prev)), OutputEvent::Content(s)) => prev.push_str(&s),
                (Some(OutputEvent::Reasoning(prev)), OutputEvent::Reasoning(s)) => prev.push_str(&s),
                (_, ev) => all.push(ev),
            }
        }
        (all, parser.had_tool_calls(), parser.matched_stop())
    }

    #[test]
    fn splits_think_and_channel_thought_across_arbitrary_token_boundaries() {
        let (evs, had_tools, stopped) = collect_all(
            StreamOutputParser::new(1, vec![], false),
            &["<th", "ink>step ", "1</th", "ink>Hello ", "world!"],
        );
        assert!(!had_tools);
        assert!(!stopped);
        let reasoning: String = evs
            .iter()
            .filter_map(|e| match e {
                OutputEvent::Reasoning(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let content: String = evs
            .iter()
            .filter_map(|e| match e {
                OutputEvent::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "step 1");
        assert_eq!(content, "Hello world!");

        let (ch_evs, _, _) = collect_all(
            StreamOutputParser::new(2, vec![], false),
            &["<|chan", "nel>thought\n日本語", "の思考<chan", "nel|>回答です"],
        );
        let ch_r: String = ch_evs
            .iter()
            .filter_map(|e| match e {
                OutputEvent::Reasoning(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let ch_c: String = ch_evs
            .iter()
            .filter_map(|e| match e {
                OutputEvent::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(ch_r, "日本語の思考");
        assert_eq!(ch_c, "回答です");
    }

    #[test]
    fn parses_multiple_tool_calls_with_nested_json_and_string_args() {
        let input = concat!(
            "<think>plan</think>",
            "<tool_call>\n{\"name\":\"search\",\"arguments\":{\"q\":\"rust\",\"opts\":{\"limit\":3,\"tags\":[\"a\",\"b\"]}}}\n</tool_call>",
            "<tool_call>{\"name\":\"ping\",\"arguments\":\"{\\\"host\\\":\\\"127.0.0.1\\\"}\"}</tool_call>"
        );
        let chunks: Vec<&str> = input.as_bytes().chunks(5).map(|b| std::str::from_utf8(b).unwrap()).collect();
        let (evs, had_tools, stopped) =
            collect_all(StreamOutputParser::new(42, vec![], true), &chunks);
        assert!(had_tools);
        assert!(!stopped);
        let calls: Vec<&ParsedToolCall> = evs
            .iter()
            .filter_map(|e| match e {
                OutputEvent::ToolCall(tc) => Some(tc),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "call_accord_42_0");
        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[0].name, "search");
        let parsed_args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(parsed_args["opts"]["limit"], 3);
        assert_eq!(calls[1].id, "call_accord_42_1");
        assert_eq!(calls[1].index, 1);
        assert_eq!(calls[1].name, "ping");
        assert_eq!(calls[1].arguments, r#"{"host":"127.0.0.1"}"#);
    }

    #[test]
    fn invalid_tool_call_json_and_unclosed_tag_fallback_to_content() {
        let (evs, had_tools, _) = collect_all(
            StreamOutputParser::new(7, vec![], true),
            &["before <tool_call>{bad json</tool_call> after"],
        );
        assert!(!had_tools);
        let content: String = evs
            .iter()
            .filter_map(|e| match e {
                OutputEvent::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(content, "before <tool_call>{bad json</tool_call> after");

        let (unclosed, had_tools2, _) = collect_all(
            StreamOutputParser::new(8, vec![], true),
            &["<tool_call>{\"name\":\"cut"],
        );
        assert!(!had_tools2);
        assert_eq!(
            unclosed,
            vec![OutputEvent::Content("<tool_call>{\"name\":\"cut".into())]
        );
    }

    #[test]
    fn stop_sequence_truncates_across_chunks_including_utf8() {
        let (evs, _, stopped) = collect_all(
            StreamOutputParser::new(9, vec!["STOP_HERE".into(), "終わり".into()], false),
            &["こんにちは", "世界終", "わりです", "ignored"],
        );
        assert!(stopped);
        let content: String = evs
            .iter()
            .filter_map(|e| match e {
                OutputEvent::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(content, "こんにちは世界");
        assert_eq!(evs.last(), Some(&OutputEvent::StopMatched));

        // Partial stop prefix at EOF must still flush cleanly on finish().
        let (no_stop, _, stopped2) = collect_all(
            StreamOutputParser::new(10, vec!["END".into()], false),
            &["hello EN"],
        );
        assert!(!stopped2);
        let text: String = no_stop
            .iter()
            .filter_map(|e| match e {
                OutputEvent::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "hello EN");
    }

    #[test]
    fn tool_call_tags_ignored_when_parse_tools_is_false() {
        let (evs, had_tools, _) = collect_all(
            StreamOutputParser::new(11, vec![], false),
            &["<tool_call>{\"name\":\"x\",\"arguments\":{}}</tool_call>"],
        );
        assert!(!had_tools);
        assert_eq!(
            evs,
            vec![OutputEvent::Content(
                "<tool_call>{\"name\":\"x\",\"arguments\":{}}</tool_call>".into()
            )]
        );
    }

    #[test]
    fn zero_scan_fast_path_reuses_event_buf_and_preserves_state_transitions() {
        let mut parser = StreamOutputParser::new(99, vec![], true);
        let mut buf = Vec::with_capacity(8);

        // Plain tokens without '<' hit fast path in Normal, InReasoning, and InToolCall modes.
        parser.push_into("Hello ", &mut buf);
        parser.push_into("world!", &mut buf);
        assert_eq!(buf, vec![OutputEvent::Content("Hello world!".into())]);
        assert!(parser.tag_buf.is_empty());

        buf.clear();
        parser.push_into("<think>", &mut buf);
        parser.push_into("fast ", &mut buf);
        parser.push_into("thought", &mut buf);
        assert_eq!(buf, vec![OutputEvent::Reasoning("fast thought".into())]);
        assert!(parser.tag_buf.is_empty());

        buf.clear();
        parser.push_into("</think><tool_call>", &mut buf);
        parser.push_into(r#"{"name":"ping","arguments":{}}"#, &mut buf);
        assert!(buf.is_empty());
        parser.push_into("</tool_call>done", &mut buf);
        assert_eq!(buf.len(), 2);
        assert!(matches!(&buf[0], OutputEvent::ToolCall(tc) if tc.name == "ping"));
        assert_eq!(buf[1], OutputEvent::Content("done".into()));
        assert!(parser.had_tool_calls());
    }

    #[test]
    fn initial_reasoning_close_tag_splits_reasoning_and_blocks_tool_calls_inside_reasoning() {
        // 1. Starts in reasoning mode directly without an opening `<think>`, skips tool calls inside
        //    reasoning, and switches to Content after `</think>`.
        let (evs, had_tools, stopped) = collect_all(
            StreamOutputParser::new_with_initial_reasoning(101, vec![], true, Some("</think>")),
            &[
                "analyze ",
                "<tool_call>{\"name\":\"ignored\",\"arguments\":{}}</tool_call>",
                " still thinking</th",
                "ink>Final answer",
            ],
        );
        assert!(!had_tools, "tool_call inside open reasoning must not fire");
        assert!(!stopped);
        assert_eq!(
            evs,
            vec![
                OutputEvent::Reasoning(
                    "analyze <tool_call>{\"name\":\"ignored\",\"arguments\":{}}</tool_call> still thinking".into()
                ),
                OutputEvent::Content("Final answer".into()),
            ]
        );

        // 2. Duplicate leading `<think>` (even after whitespace and split across chunks) is skipped once.
        let (dup_evs, _, _) = collect_all(
            StreamOutputParser::new_with_initial_reasoning(102, vec![], true, Some("</think>")),
            &["  \n<th", "ink>thought one</think>ok"],
        );
        assert_eq!(
            dup_evs,
            vec![
                OutputEvent::Reasoning("thought one".into()),
                OutputEvent::Content("ok".into()),
            ]
        );

        // 3. `None` initial_close_tag preserves default Normal-mode parsing.
        let (norm_evs, norm_tools, _) = collect_all(
            StreamOutputParser::new_with_initial_reasoning(103, vec![], true, None),
            &["plain <tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>"],
        );
        assert!(norm_tools);
        assert!(matches!(norm_evs.first(), Some(OutputEvent::Content(c)) if c == "plain "));
    }

    #[test]
    fn parses_qwen_xml_tool_calls_after_think_with_omitted_close_and_multiline_args() {
        let input = concat!(
            "<think>checking weather and code</think>",
            "<tool_call>\n",
            "<function=get_weather>\n",
            "<parameter=location>\nTokyo\n</parameter>\n",
            "<parameter=days>\n3\n</parameter>\n",
            "</tool_call>",
            "<tool_call>\n",
            "<function=apply_patch>\n",
            "<parameter=path>\nsrc/main.py\n</parameter>\n",
            "<parameter=code>\n    def greet():\n        return \"hi\"\n</parameter>\n",
            "</function>\n",
            "</tool_call>",
        );
        let chunks: Vec<&str> = input
            .as_bytes()
            .chunks(7)
            .map(|b| std::str::from_utf8(b).unwrap())
            .collect();
        let (evs, had_tools, stopped) =
            collect_all(StreamOutputParser::new(77, vec![], true), &chunks);
        assert!(had_tools);
        assert!(!stopped);
        assert_eq!(
            evs.first(),
            Some(&OutputEvent::Reasoning("checking weather and code".into()))
        );
        let calls: Vec<&ParsedToolCall> = evs
            .iter()
            .filter_map(|e| match e {
                OutputEvent::ToolCall(tc) => Some(tc),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "call_accord_77_0");
        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[0].name, "get_weather");
        let args0: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args0["location"], "Tokyo");
        assert_eq!(args0["days"], 3);

        assert_eq!(calls[1].id, "call_accord_77_1");
        assert_eq!(calls[1].index, 1);
        assert_eq!(calls[1].name, "apply_patch");
        let args1: Value = serde_json::from_str(&calls[1].arguments).unwrap();
        assert_eq!(args1["path"], "src/main.py");
        assert_eq!(args1["code"], "    def greet():\n        return \"hi\"");
    }

    #[test]
    fn malformed_xml_tool_call_degrades_to_plain_content() {
        let input = "before <tool_call>\n<function=broken><parameter=x>1\n</tool_call> after";
        let (evs, had_tools, _) =
            collect_all(StreamOutputParser::new(78, vec![], true), &[input]);
        assert!(!had_tools);
        let content: String = evs
            .iter()
            .filter_map(|e| match e {
                OutputEvent::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(content, input);
    }
}

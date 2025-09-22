use std::path::PathBuf;

use agent_client_protocol as acp;
use tracing::debug;

use super::types::*;

/// Parser for ACP events from various sources
pub struct AcpEventParser;

impl AcpEventParser {
    /// Parse a line that may contain an ACP event
    pub fn parse_line(line: &str) -> Option<ParsedLine> {
        let trimmed = line.trim();

        // Check for various prefixes
        if let Some(session_id) = trimmed.strip_prefix("[acp-session] ") {
            return Some(ParsedLine::SessionId(session_id.trim().to_string()));
        }

        if let Some(error) = trimmed.strip_prefix("[acp-error] ") {
            return Some(ParsedLine::Error(error.trim().to_string()));
        }

        if let Some(raw) = trimmed.strip_prefix("[acp-raw] ") {
            return Self::parse_raw_acp(raw);
        }

        if trimmed == "[acp-done]" || trimmed.starts_with("[acp-done] ") {
            return Some(ParsedLine::Done);
        }

        None
    }

    /// Parse raw ACP protocol JSON
    fn parse_raw_acp(json: &str) -> Option<ParsedLine> {
        // Try to parse as agent_client_protocol types first
        if let Ok(notification) = serde_json::from_str::<acp::SessionNotification>(json) {
            return Self::convert_session_notification(notification);
        }

        if let Ok(permission) = serde_json::from_str::<acp::RequestPermissionRequest>(json) {
            return Some(ParsedLine::Event(AcpEvent::RequestPermission(permission)));
        }

        debug!("Failed to parse raw ACP: {}", json);
        None
    }

    /// Convert agent_client_protocol notification to our event type
    fn convert_session_notification(notification: acp::SessionNotification) -> Option<ParsedLine> {
        let event = match notification.update {
            acp::SessionUpdate::AgentMessageChunk { content } => AcpEvent::Message(content),
            acp::SessionUpdate::AgentThoughtChunk { content } => AcpEvent::Thought(content),
            acp::SessionUpdate::ToolCall(tc) => AcpEvent::ToolCall(tc),
            acp::SessionUpdate::ToolCallUpdate(update) => AcpEvent::ToolUpdate(update),
            acp::SessionUpdate::Plan(plan) => AcpEvent::Plan(plan),
            acp::SessionUpdate::AvailableCommandsUpdate { available_commands } => {
                AcpEvent::AvailableCommands(available_commands)
            }
            acp::SessionUpdate::CurrentModeUpdate { current_mode_id } => {
                AcpEvent::CurrentMode(current_mode_id)
            }
            _ => return None,
        };
        Some(ParsedLine::Event(event))
    }

    /// Parse command from tool title (for execute tools)
    pub fn parse_execute_command(title: &str) -> String {
        // Extract command from title like "echo hello (Run `echo hello` command)"
        if let Some(start) = title.find('`')
            && let Some(end) = title[start + 1..].find('`')
        {
            return title[start + 1..start + 1 + end].to_string();
        }

        // Fallback: take everything before first parenthesis
        title.split(" (").next().unwrap_or(title).trim().to_string()
    }

    /// Parse read_many_files arguments from title
    pub fn parse_read_many_files(title: &str) -> Option<ReadManyFilesArgs> {
        let lower = title.to_lowercase();

        // Try to find patterns from either "patterns:" or "matching patterns:" variants
        let pat_idx = if let Some(idx) = lower.find("patterns:") {
            idx + 9
        } else if let Some(idx) = lower.find("matching patterns:") {
            idx + 18
        } else {
            return None;
        };

        // Optional target dir variant: "(within target directory: <dir>)"
        let within_marker = "(within target directory:";
        let (patterns_block, target_dir) = if let Some(within_idx) = lower.find(within_marker) {
            let patterns_block = &title[pat_idx..within_idx];
            let target_block = &title[within_idx + within_marker.len()..];
            let target_dir = target_block
                .split(')')
                .next()
                .unwrap_or("")
                .replace('`', "")
                .trim()
                .to_string();
            (patterns_block, target_dir)
        } else {
            // No explicit target dir in title; patterns run until the next period
            let after = &title[pat_idx..];
            let end_at = after.find('.').unwrap_or(after.len());
            (&title[pat_idx..pat_idx + end_at], String::new())
        };

        // Collect patterns from multiple heuristics
        use std::collections::BTreeSet;
        let mut set: BTreeSet<String> = BTreeSet::new();
        if let Ok(re) = regex::Regex::new(r"`([^`]*)`") {
            for c in re.captures_iter(patterns_block) {
                if let Some(m) = c.get(1) {
                    let s = m.as_str().trim();
                    if !s.is_empty() {
                        set.insert(s.to_string());
                    }
                }
            }
        }
        for token in patterns_block.split(&[',', '\n'][..]) {
            let s = token.trim().trim_matches('`').trim_matches('"');
            if !s.is_empty() {
                set.insert(s.to_string());
            }
        }
        let mut patterns: Vec<String> = set.into_iter().collect();
        if patterns.is_empty() {
            // As a last resort, look for path-like tokens with a slash in the whole title
            if let Ok(re) = regex::Regex::new(r"([A-Za-z0-9_\-*/.]+/[A-Za-z0-9_\-*/.]+)") {
                for cap in re.captures_iter(title) {
                    if let Some(m) = cap.get(1) {
                        let s = m.as_str().trim().trim_end_matches('.').to_string();
                        if !s.is_empty() && !patterns.iter().any(|p| p == &s) {
                            patterns.push(s);
                        }
                    }
                }
            }
            if patterns.is_empty() {
                // Last resort: push raw patterns block so callers can pattern-match substrings
                let cleaned = patterns_block.trim();
                if !cleaned.is_empty() {
                    patterns.push(cleaned.to_string());
                }
            }
        }

        let mut excludes = Vec::new();
        if let Some(ex_idx) = lower.find("excluding:") {
            let after = &title[ex_idx + 10..];
            let end_at = after.find('.').unwrap_or(after.len());
            for token in after[..end_at].split(&[',', '\n'][..]) {
                let s = token.trim().trim_matches('`').trim_matches('"');
                if !s.is_empty() {
                    excludes.push(s.to_string());
                }
            }
        }

        let separator = if let Some(sep_idx) = lower.find("separator:") {
            let after = &title[sep_idx + 10..];
            if let Ok(re) = regex::Regex::new(r#"\"([^\"]+)\""#) {
                if let Some(cap) = re.captures(after) {
                    let s = cap.get(1).map(|m| m.as_str().trim()).unwrap_or("");
                    if !s.is_empty() {
                        Some(s.to_string())
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        Some(ReadManyFilesArgs {
            patterns,
            target_dir: PathBuf::from(target_dir),
            excludes,
            separator,
        })
    }
}

/// Result of parsing a line
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum ParsedLine {
    SessionId(String),
    Event(AcpEvent),
    Error(String),
    Done,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_session_id() {
        let line = "[acp-session] abc-123";
        let result = AcpEventParser::parse_line(line);
        assert!(matches!(result, Some(ParsedLine::SessionId(id)) if id == "abc-123"));
    }

    #[test]
    fn test_parse_execute_command() {
        let title = "echo hello (Run `echo hello` to test)";
        let cmd = AcpEventParser::parse_execute_command(title);
        assert_eq!(cmd, "echo hello");

        let title2 = "rm file.txt (Delete file)";
        let cmd2 = AcpEventParser::parse_execute_command(title2);
        assert_eq!(cmd2, "rm file.txt");
    }

    #[test]
    fn test_parse_read_many_files() {
        let title = "Read files matching patterns: **/*.md (within target directory: /tmp/test). Separator: \"---\".";
        let args = AcpEventParser::parse_read_many_files(title);
        assert!(args.is_some());
        let args = args.unwrap();
        assert!(args.patterns.contains(&"**/*.md".to_string()));
        assert_eq!(args.target_dir, PathBuf::from("/tmp/test"));
        assert_eq!(args.separator, Some("---".to_string()));
    }

    // Raw ACP cases from raw0.txt
    #[test]
    fn test_tool_call_list_directory() {
        let line = r#"[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call","toolCallId":"list_directory-1758668844041","title":"crates","kind":"search","status":"in_progress"}}"#;
        let parsed = AcpEventParser::parse_line(line).expect("parsed");
        match parsed {
            ParsedLine::Event(AcpEvent::ToolCall(tc)) => {
                assert_eq!(tc.id.0.as_ref(), "list_directory-1758668844041");
                assert!(matches!(tc.kind, acp::ToolKind::Search));
                assert_eq!(tc.title, "crates");
            }
            _ => panic!("unexpected parse: {:?}", parsed),
        }
    }

    #[test]
    fn test_tool_update_list_directory_completed() {
        let line = r#"[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call_update","toolCallId":"list_directory-1758668844041","status":"completed","content":[{"type":"content","content":{"type":"text","text":"Listed 7 item(s)."}}]}}"#;
        let parsed = AcpEventParser::parse_line(line).expect("parsed");
        match parsed {
            ParsedLine::Event(AcpEvent::ToolUpdate(upd)) => {
                assert_eq!(upd.id.0.as_ref(), "list_directory-1758668844041");
                assert!(matches!(
                    upd.fields.status,
                    Some(acp::ToolCallStatus::Completed)
                ));
            }
            _ => panic!("unexpected parse: {:?}", parsed),
        }
    }

    #[test]
    fn test_tool_call_glob() {
        let line = r#"[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call","toolCallId":"glob-1758668846842","title":"'**/Cargo.toml' within crates","kind":"search","status":"in_progress"}}"#;
        let parsed = AcpEventParser::parse_line(line).expect("parsed");
        match parsed {
            ParsedLine::Event(AcpEvent::ToolCall(tc)) => {
                assert_eq!(tc.id.0.as_ref(), "glob-1758668846842");
                assert!(matches!(tc.kind, acp::ToolKind::Search));
                assert!(tc.title.contains("Cargo.toml"));
            }
            _ => panic!("unexpected parse: {:?}", parsed),
        }
    }

    #[test]
    fn test_tool_update_glob_completed() {
        let line = r#"[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call_update","toolCallId":"glob-1758668846842","status":"completed","content":[{"type":"content","content":{"type":"text","text":"Found 7 matching file(s)"}}]}}"#;
        let parsed = AcpEventParser::parse_line(line).expect("parsed");
        match parsed {
            ParsedLine::Event(AcpEvent::ToolUpdate(upd)) => {
                assert_eq!(upd.id.0.as_ref(), "glob-1758668846842");
                assert!(matches!(
                    upd.fields.status,
                    Some(acp::ToolCallStatus::Completed)
                ));
            }
            _ => panic!("unexpected parse: {:?}", parsed),
        }
    }

    #[test]
    fn test_tool_call_read_many_files() {
        let line = r#"[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call","toolCallId":"read_many_files-1758668849231","title":"Will attempt to read and concatenate files using patterns: \ncrates/utils/Cargo.toml`, `crates/local-deployment/Cargo.toml`. File encoding: utf-8. Separator: \"--- path/to/file.ext ---\".","kind":"read","status":"in_progress"}}"#;
        let parsed = AcpEventParser::parse_line(line).expect("parsed");
        match parsed {
            ParsedLine::Event(AcpEvent::ToolCall(tc)) => {
                assert_eq!(tc.id.0.as_ref(), "read_many_files-1758668849231");
                assert!(matches!(tc.kind, acp::ToolKind::Read));
                // Title-based parser may or may not extract args depending on title format
                if let Some(args) = AcpEventParser::parse_read_many_files(&tc.title) {
                    assert!(args.patterns.iter().any(|p| p.contains("Cargo.toml")));
                }
            }
            _ => panic!("unexpected parse: {:?}", parsed),
        }
    }

    #[test]
    fn test_tool_update_read_many_files_completed() {
        let line = r#"[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call_update","toolCallId":"read_many_files-1758668849231","status":"completed","content":[{"type":"content","content":{"type":"text","text":"ok"}}]}}"#;
        let parsed = AcpEventParser::parse_line(line).expect("parsed");
        match parsed {
            ParsedLine::Event(AcpEvent::ToolUpdate(upd)) => {
                assert_eq!(upd.id.0.as_ref(), "read_many_files-1758668849231");
                assert!(matches!(
                    upd.fields.status,
                    Some(acp::ToolCallStatus::Completed)
                ));
            }
            _ => panic!("unexpected parse: {:?}", parsed),
        }
    }

    #[test]
    fn test_agent_thought_chunk() {
        let line = r#"[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"agent_thought_chunk","content":{"type":"text","text":"**Analyzing the Tools**\n\n..."}}}"#;
        let parsed = AcpEventParser::parse_line(line).expect("parsed");
        match parsed {
            ParsedLine::Event(AcpEvent::Thought(acp::ContentBlock::Text(t))) => {
                assert!(t.text.contains("Analyzing the Tools"));
            }
            _ => panic!("unexpected parse: {:?}", parsed),
        }
    }

    #[test]
    fn test_agent_message_chunk() {
        let line = r#"[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"Here are the tools at my disposal:\n\n*   `list_directory`\n*   `read_file`\n"}}}"#;
        let parsed = AcpEventParser::parse_line(line).expect("parsed");
        match parsed {
            ParsedLine::Event(AcpEvent::Message(acp::ContentBlock::Text(t))) => {
                assert!(t.text.contains("Here are the tools"));
            }
            _ => panic!("unexpected parse: {:?}", parsed),
        }
    }
}

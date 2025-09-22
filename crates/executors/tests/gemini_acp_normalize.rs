use std::{path::PathBuf, sync::Arc, time::Duration};

use executors::{
    executors::{
        StandardCodingAgentExecutor,
        gemini::{Gemini, GeminiModel},
    },
    logs::{
        ActionType, CommandExitStatus, NormalizedEntryType, ToolStatus,
        utils::patch::extract_normalized_entry_from_patch,
    },
};
use workspace_utils::msg_store::MsgStore;

fn make_gemini() -> Gemini {
    Gemini {
        append_prompt: Default::default(),
        model: GeminiModel::Default,
        yolo: Some(false),
        cmd: Default::default(),
    }
}

async fn drain() {
    tokio::time::sleep(Duration::from_millis(200)).await;
}

fn patches(msgs: &[workspace_utils::log_msg::LogMsg]) -> Vec<json_patch::Patch> {
    msgs.iter()
        .filter_map(|m| {
            if let workspace_utils::log_msg::LogMsg::JsonPatch(p) = m {
                Some(p.clone())
            } else {
                None
            }
        })
        .collect()
}

fn last_tooluse_entry(
    msgs: &[workspace_utils::log_msg::LogMsg],
) -> executors::logs::NormalizedEntry {
    let mut last: Option<executors::logs::NormalizedEntry> = None;
    for p in patches(msgs) {
        if let Some((_i, e)) = extract_normalized_entry_from_patch(&p) {
            if matches!(e.entry_type, NormalizedEntryType::ToolUse { .. }) {
                last = Some(e);
            }
        }
    }
    last.expect("tool entry present")
}

fn find_tool_entry<'a>(
    msgs: &'a [workspace_utils::log_msg::LogMsg],
    name: &str,
) -> executors::logs::NormalizedEntry {
    let mut last: Option<executors::logs::NormalizedEntry> = None;
    for p in patches(msgs) {
        if let Some((_i, e)) = extract_normalized_entry_from_patch(&p) {
            if let NormalizedEntryType::ToolUse { tool_name, .. } = &e.entry_type {
                if tool_name == name {
                    last = Some(e);
                }
            }
        }
    }
    last.unwrap_or_else(|| panic!("tool entry {name} not found"))
}

#[tokio::test]
async fn normalize_list_directory_search_success() {
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &PathBuf::from("/tmp"));

    msg_store.push_stdout("[acp-session] sess-1\n");
    msg_store.push_stdout("[acp-raw] {\"sessionId\":\"sess-1\",\"update\":{\"sessionUpdate\":\"tool_call\",\"toolCallId\":\"list_directory-1\",\"title\":\"crates\",\"kind\":\"search\",\"status\":\"in_progress\"}}\n");
    msg_store.push_stdout("[acp-raw] {\"sessionId\":\"sess-1\",\"update\":{\"sessionUpdate\":\"tool_call_update\",\"toolCallId\":\"list_directory-1\",\"status\":\"completed\"}}\n");

    drain().await;
    let hist = msg_store.get_history();
    let entry = find_tool_entry(&hist, "crates");
    match entry.entry_type {
        NormalizedEntryType::ToolUse {
            tool_name,
            action_type,
            status,
        } => {
            assert_eq!(tool_name, "crates");
            assert!(matches!(status, ToolStatus::Success));
            match action_type {
                ActionType::Search { query } => assert_eq!(query, "crates"),
                _ => panic!("expected search action"),
            }
        }
        _ => panic!("expected ToolUse"),
    }
}

// From raw0.txt: lines 6-12: agent message chunks split across lines
#[tokio::test]
async fn normalize_agent_message_aggregation() {
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &PathBuf::from("/tmp"));

    msg_store.push_stdout("[acp-session] 5f4486ec-c51c-4c21-bf77-8569b238abd8\n");
    msg_store.push_stdout("[acp-raw] {\"sessionId\":\"5f4486ec-c51c-4c21-bf77-8569b238abd8\",\"update\":{\"sessionUpdate\":\"agent_message_chunk\",\"content\":{\"type\":\"text\",\"text\":\"Here are the tools at my disposal:\\\n\\\\n*   `list_directory`\\\\n*   `read_file`\\n\"}}}\n");
    msg_store.push_stdout("[acp-raw] {\"sessionId\":\"5f4486ec-c51c-4c21-bf77-8569b238abd8\",\"update\":{\"sessionUpdate\":\"agent_message_chunk\",\"content\":{\"type\":\"text\",\"text\":\"*   `search_file_content`\\\\n*   `glob`\\\\n*   `replace`\\\\n*   \"}}}\n");
    msg_store.push_stdout("[acp-raw] {\"sessionId\":\"5f4486ec-c51c-4c21-bf77-8569b238abd8\",\"update\":{\"sessionUpdate\":\"agent_message_chunk\",\"content\":{\"type\":\"text\",\"text\":\"`write_file`\\\\n*   `web_fetch`\\\\n*   `read_many_files`\\n\"}}}\n");
    msg_store.push_stdout("[acp-raw] {\"sessionId\":\"5f4486ec-c51c-4c21-bf77-8569b238abd8\",\"update\":{\"sessionUpdate\":\"agent_message_chunk\",\"content\":{\"type\":\"text\",\"text\":\"*   `run_shell_command`\\\\n*   `save_memory`\\\\n*   `google_web\"}}}\n");
    msg_store.push_stdout("[acp-raw] {\"sessionId\":\"5f4486ec-c51c-4c21-bf77-8569b238abd8\",\"update\":{\"sessionUpdate\":\"agent_message_chunk\",\"content\":{\"type\":\"text\",\"text\":\"_search`\\\\n*   `resolve-library-id`\\\\n*   `get-library-docs`\\\\n\\n\"}}}\n");
    drain().await;

    let hist = msg_store.get_history();
    // Find last AssistantMessage content
    let mut last_msg: Option<executors::logs::NormalizedEntry> = None;
    for p in patches(&hist) {
        if let Some((_i, e)) = extract_normalized_entry_from_patch(&p) {
            if matches!(e.entry_type, NormalizedEntryType::AssistantMessage) {
                last_msg = Some(e);
            }
        }
    }
    let entry = last_msg.expect("assistant message present");
    // Aggregated content should include tool listings
    assert!(!entry.content.is_empty());
}

#[tokio::test]
async fn test_thinking() {
    let sample = r#"
    [acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"agent_thought_chunk","content":{"type":"text","text":"**Analyzing the Tools**\n\n..."}}}
    [acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"agent_thought_chunk","content":{"type":"text","text":"**Devising a Strategy**\n\nI've sketched out a detailed plan..."}}}
    [acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"agent_thought_chunk","content":{"type":"text","text":"**Implementing the Drill**\n\n..."}}}
    "#;
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &PathBuf::from("/tmp"));

    for line in sample.trim().lines() {
        msg_store.push_stdout(format!("{}\n", line.trim_end_matches('\n')));
    }

    drain().await;

    // Expect a single aggregated Thinking entry containing all chunks in order
    let hist = msg_store.get_history();
    let mut last_thinking: Option<executors::logs::NormalizedEntry> = None;
    for p in patches(&hist) {
        if let Some((_i, e)) = extract_normalized_entry_from_patch(&p) {
            if matches!(e.entry_type, NormalizedEntryType::Thinking) {
                last_thinking = Some(e);
            }
        }
    }
    let entry = last_thinking.expect("thinking entry present");
    assert!(matches!(entry.entry_type, NormalizedEntryType::Thinking));
    assert!(entry.content.contains("**Analyzing the Tools**"));
    assert!(entry.content.contains("**Devising a Strategy**"));
    assert!(entry.content.contains("**Implementing the Drill**"));
}

#[tokio::test]
async fn test_tool_list_directory() {
    let sample = r#"
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call","toolCallId":"list_directory-1758668844041","title":"crates","kind":"search","status":"in_progress"}}
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call_update","toolCallId":"list_directory-1758668844041","status":"completed","content":[{"type":"content","content":{"type":"text","text":"Listed 7 item(s)."}}]}}
"#;
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &PathBuf::from("/tmp"));

    for line in sample.trim().lines() {
        msg_store.push_stdout(format!("{}\n", line.trim_end_matches('\n')));
    }
    drain().await;

    let hist = msg_store.get_history();
    let entry = last_tooluse_entry(&hist);
    match entry.entry_type {
        NormalizedEntryType::ToolUse {
            tool_name,
            action_type,
            status,
        } => {
            assert_eq!(tool_name, "crates");
            assert!(matches!(status, ToolStatus::Success));
            match action_type {
                ActionType::Search { query } => assert_eq!(query, "crates"),
                _ => panic!("expected search action"),
            }
            assert_eq!(entry.content, "crates");
        }
        _ => panic!("expected ToolUse"),
    }
}

#[tokio::test]
async fn test_message() {
    let sample = r#"
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"Next, I'll find all `Cargo.toml` files within the `crates` directory."}}}
"#;
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &PathBuf::from("/tmp"));

    for line in sample.trim().lines() {
        msg_store.push_stdout(format!("{}\n", line.trim_end_matches('\n')));
    }
    drain().await;

    let hist = msg_store.get_history();
    let mut last_msg: Option<executors::logs::NormalizedEntry> = None;
    for p in patches(&hist) {
        if let Some((_i, e)) = extract_normalized_entry_from_patch(&p) {
            if matches!(e.entry_type, NormalizedEntryType::AssistantMessage) {
                last_msg = Some(e);
            }
        }
    }
    let entry = last_msg.expect("assistant message present");
    assert_eq!(
        entry.content,
        "Next, I'll find all `Cargo.toml` files within the `crates` directory."
    );
    assert!(matches!(
        entry.entry_type,
        NormalizedEntryType::AssistantMessage
    ));
}

#[tokio::test]
async fn test_tool_glob() {
    let sample = r#"
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call","toolCallId":"glob-1758668846842","title":"'**/Cargo.toml' within crates","kind":"search","status":"in_progress"}}
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call_update","toolCallId":"glob-1758668846842","status":"completed","content":[{"type":"content","content":{"type":"text","text":"Found 7 matching file(s)"}}]}}
"#;
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &PathBuf::from("/tmp"));

    for line in sample.trim().lines() {
        msg_store.push_stdout(format!("{}\n", line.trim_end_matches('\n')));
    }
    drain().await;

    let hist = msg_store.get_history();
    let entry = last_tooluse_entry(&hist);
    match entry.entry_type {
        NormalizedEntryType::ToolUse {
            tool_name,
            action_type,
            status,
        } => {
            assert_eq!(tool_name, "'**/Cargo.toml' within crates");
            assert!(matches!(status, ToolStatus::Success));
            match action_type {
                ActionType::Search { query } => assert_eq!(query, "'**/Cargo.toml' within crates"),
                _ => panic!("expected search action"),
            }
            assert_eq!(entry.content, "'**/Cargo.toml' within crates");
        }
        _ => panic!("expected ToolUse"),
    }
}

#[tokio::test]
async fn test_tool_read_many_files() {
    let sample = r####"
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call","toolCallId":"read_many_files-1758668849231","title":"Will attempt to read and concatenate files using patterns: \ncrates/utils/Cargo.toml`, `crates/local-deployment/Cargo.toml`. File encoding: utf-8. Separator: \"--- path/to/file.ext ---\".","kind":"read","status":"in_progress"}}
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call_update","toolCallId":"read_many_files-1758668849231","status":"completed","content":[{"type":"content","content":{"type":"text","text":"### ReadManyFiles Result (Target Dir: `/var/tmp/vibe-kanban-dev/worktrees/01be-this-is-a-tool-u`)\n\nSuccessfully read and concatenated content from **7 file(s)**.\n\n**Processed Files:**\n- `crates/db/Cargo.toml`"}}]}}
"####;
    // Use a realistic worktree so future relative-path normalization matches expectations
    let worktree = PathBuf::from("/var/tmp/vibe-kanban-dev/worktrees/01be-this-is-a-tool-u");
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &worktree);

    for line in sample.trim().lines() {
        msg_store.push_stdout(format!("{}\n", line.trim_end_matches('\n')));
    }
    drain().await;

    let hist = msg_store.get_history();
    let entry = last_tooluse_entry(&hist);
    // Expected: a "read_many_files" logical tool with typed arguments
    match entry.entry_type {
        NormalizedEntryType::ToolUse {
            tool_name: _display,
            action_type,
            status,
        } => {
            assert!(matches!(status, ToolStatus::Success));
            match action_type {
                ActionType::Tool {
                    tool_name,
                    arguments,
                    result,
                } => {
                    assert_eq!(tool_name, "read_many_files");
                    let args = arguments.expect("arguments present");
                    // Expect separator and target_dir parsed; patterns may vary by formatting
                    #[derive(serde::Deserialize)]
                    struct Args {
                        patterns: Vec<String>,
                        target_dir: std::path::PathBuf,
                        #[allow(dead_code)]
                        excludes: Option<Vec<String>>,
                        separator: Option<String>,
                    }
                    let parsed: Args = serde_json::from_value(args).expect("args parse");
                    assert_eq!(
                        parsed.separator,
                        Some("--- path/to/file.ext ---".to_string())
                    );
                    assert_eq!(parsed.target_dir, worktree);

                    // Content should be concise and not include the verbose patterns line
                    assert!(!entry.content.to_lowercase().contains("patterns:"));
                    assert!(entry.content.starts_with("Read files"));
                    assert!(entry.content.contains(&*worktree.to_string_lossy()));

                    // Result extracted as Markdown from tool content
                    let res = result.expect("result present");
                    match res.r#type {
                        executors::logs::ToolResultValueType::Markdown => {}
                        _ => panic!("expected markdown result"),
                    }
                    let res_text = res.value.as_str().unwrap_or_default();
                    assert!(res_text.contains("ReadManyFiles Result"));
                    assert!(res_text.contains("Successfully read and concatenated"));
                }
                other => panic!("expected Tool(read_many_files), got {:?}", other),
            }
        }
        _ => panic!("expected ToolUse"),
    }
}

#[tokio::test]
async fn test_tool_search_file_content() {
    let sample = r#"
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call","toolCallId":"search_file_content-1758668851993","title":"'vibe-kanban' within ./","kind":"search","status":"in_progress"}}
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call_update","toolCallId":"search_file_content-1758668851993","status":"completed","content":[{"type":"content","content":{"type":"text","text":"Found 123 matches"}}]}}
"#;
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &PathBuf::from("/tmp"));
    for line in sample.trim().lines() {
        msg_store.push_stdout(format!("{}\n", line.trim_end_matches('\n')));
    }
    drain().await;
    let hist = msg_store.get_history();
    let entry = last_tooluse_entry(&hist);
    match entry.entry_type {
        NormalizedEntryType::ToolUse {
            tool_name,
            action_type,
            status,
        } => {
            assert_eq!(tool_name, "'vibe-kanban' within ./");
            assert!(matches!(status, ToolStatus::Success));
            match action_type {
                ActionType::Search { query } => assert_eq!(query, "'vibe-kanban' within ./"),
                _ => panic!("expected search action"),
            }
            assert_eq!(entry.content, "'vibe-kanban' within ./");
        }
        _ => panic!("expected ToolUse"),
    }
}

#[tokio::test]
async fn test_tool_google_web_search() {
    let sample = r#"
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call","toolCallId":"google_web_search-1758668855034","title":"Searching the web for: \"vibe-kanban\"","kind":"search","status":"in_progress"}}
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call_update","toolCallId":"google_web_search-1758668855034","status":"completed","content":[{"type":"content","content":{"type":"text","text":"Search results for \"vibe-kanban\" returned."}}]}}
"#;
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &PathBuf::from("/tmp"));
    for line in sample.trim().lines() {
        msg_store.push_stdout(format!("{}\n", line.trim_end_matches('\n')));
    }
    drain().await;
    let hist = msg_store.get_history();
    let entry = last_tooluse_entry(&hist);
    match entry.entry_type {
        NormalizedEntryType::ToolUse {
            tool_name,
            action_type,
            status,
        } => {
            assert_eq!(tool_name, "Searching the web for: \"vibe-kanban\"");
            assert!(matches!(status, ToolStatus::Success));
            match action_type {
                ActionType::Search { query } => {
                    assert_eq!(query, "Searching the web for: \"vibe-kanban\"")
                }
                _ => panic!("expected search action"),
            }
            assert_eq!(entry.content, "Searching the web for: \"vibe-kanban\"");
        }
        _ => panic!("expected ToolUse"),
    }
}

#[tokio::test]
async fn test_tool_web_fetch() {
    let sample = r#"
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","toolCall":{"toolCallId":"web_fetch-1758668865271","kind":"fetch","status":"pending","title":"Processing URLs and instructions from prompt: \"Summarize the content of https://vibekanban.com\"","content":[],"locations":[]},"options":[{"optionId":"proceed_always","name":"Always Allow","kind":"allow_always"},{"optionId":"proceed_once","name":"Allow","kind":"allow_once"},{"optionId":"cancel","name":"Reject","kind":"reject_once"}]}
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call_update","toolCallId":"web_fetch-1758668865271","status":"completed","content":[{"type":"content","content":{"type":"text","text":"Content processed from prompt."}}]}}
"#;
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &PathBuf::from("/tmp"));
    for line in sample.trim().lines() {
        msg_store.push_stdout(format!("{}\n", line.trim_end_matches('\n')));
    }
    drain().await;
    let hist = msg_store.get_history();
    let entry = last_tooluse_entry(&hist);
    match entry.entry_type {
        NormalizedEntryType::ToolUse {
            tool_name: _name,
            action_type,
            status,
        } => {
            assert!(matches!(status, ToolStatus::Success));
            match action_type {
                ActionType::WebFetch { url } => {
                    // Expect the URL to be extracted from the title when raw_input is missing
                    assert_eq!(url, "https://vibekanban.com");
                }
                other => panic!("expected web_fetch action, got {:?}", other),
            }
        }
        _ => panic!("expected ToolUse"),
    }
}

#[tokio::test]
async fn test_tool_read_file() {
    let sample = r#"
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call","toolCallId":"read_file-1758668873731","title":"frontend/package.json","kind":"read","status":"in_progress","locations":[{"type":"ToolCallLocation","path":"/var/tmp/vibe-kanban-dev/worktrees/01be-this-is-a-tool-u/frontend/package.json"}]}}
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call_update","toolCallId":"read_file-1758668873731","status":"completed","content":[]}}
"#;
    let worktree = PathBuf::from("/var/tmp/vibe-kanban-dev/worktrees/01be-this-is-a-tool-u");
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &worktree);
    for line in sample.trim().lines() {
        msg_store.push_stdout(format!("{}\n", line.trim_end_matches('\n')));
    }
    drain().await;
    let hist = msg_store.get_history();
    let entry = last_tooluse_entry(&hist);
    match entry.entry_type {
        NormalizedEntryType::ToolUse {
            tool_name,
            action_type,
            status,
        } => {
            assert_eq!(tool_name, "frontend/package.json");
            assert!(matches!(status, ToolStatus::Success));
            match action_type {
                ActionType::FileRead { path } => {
                    // Expect relative path under the worktree
                    assert_eq!(path, "frontend/package.json");
                }
                _ => panic!("expected file read action"),
            }
            assert_eq!(entry.content, "frontend/package.json");
        }
        _ => panic!("expected ToolUse"),
    }
}

#[tokio::test]
async fn test_tool_resolve_library_id() {
    let sample = r#"
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","toolCall":{"toolCallId":"resolve-library-id-1758668876873","kind":"other","status":"pending","title":"{\"libraryName\":\"react\"}","content":[],"locations":[]},"options":[{"optionId":"proceed_always_server","name":"Always Allow context7","kind":"allow_always"},{"optionId":"proceed_always_tool","name":"Always Allow resolve-library-id","kind":"allow_always"},{"optionId":"proceed_once","name":"Allow","kind":"allow_once"},{"optionId":"cancel","name":"Reject","kind":"reject_once"}]}
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call_update","toolCallId":"resolve-library-id-1758668876873","status":"completed","content":[{"type":"content","content":{"type":"text","text":"Available Libraries (top matches):\n\nEach result includes:\n- Library ID: Context7-compatible identifier (format: /org/project)\n- Name: Library or package name\n- Description: Short summary..."}}]}}
"#;
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &PathBuf::from("/tmp"));
    for line in sample.trim().lines() {
        msg_store.push_stdout(format!("{}\n", line.trim_end_matches('\n')));
    }
    drain().await;
    let hist = msg_store.get_history();
    let entry = last_tooluse_entry(&hist);
    // Expected: tool name derived from id, with typed JSON arguments parsed from title
    match entry.entry_type {
        NormalizedEntryType::ToolUse {
            tool_name: _display,
            action_type,
            status,
        } => {
            assert!(matches!(status, ToolStatus::Success));
            // Content should be prefixed with tool name for generic MCP tools
            assert!(entry.content.starts_with("resolve-library-id:"));
            assert!(entry.content.contains("react"));
            match action_type {
                ActionType::Tool {
                    tool_name,
                    arguments,
                    result,
                } => {
                    assert_eq!(tool_name, "resolve-library-id");
                    let args = arguments.expect("arguments present");
                    #[derive(serde::Deserialize)]
                    struct Args {
                        libraryName: String,
                    }
                    let parsed: Args = serde_json::from_value(args).expect("args parse");
                    assert_eq!(parsed.libraryName, "react");
                    // Also expect a Markdown result extracted from content
                    let result = result.expect("result present");
                    match result.r#type {
                        executors::logs::ToolResultValueType::Markdown => {}
                        _ => panic!("expected markdown result"),
                    }
                    assert!(
                        result
                            .value
                            .as_str()
                            .unwrap_or_default()
                            .contains("Available Libraries (top matches):")
                    );
                }
                other => panic!("expected Tool(resolve-library-id), got {:?}", other),
            }
        }
        _ => panic!("expected ToolUse"),
    }
}

#[tokio::test]
async fn test_tool_get_library_docs() {
    let sample = r#"
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call","toolCallId":"get-library-docs-1758668880609","title":"{\"context7CompatibleLibraryID\":\"/websites/react_dev\"}","status":"in_progress"}}
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call_update","toolCallId":"get-library-docs-1758668880609","status":"completed","content":[{"type":"content","content":{"type":"text","text":"================\nCODE SNIPPETS\n================\nTITLE: Basic React Component Example\nDESCRIPTION: This examp..."}}]}}
"#;
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &PathBuf::from("/tmp"));
    for line in sample.trim().lines() {
        msg_store.push_stdout(format!("{}\n", line.trim_end_matches('\n')));
    }
    drain().await;
    let hist = msg_store.get_history();
    let entry = last_tooluse_entry(&hist);
    match entry.entry_type {
        NormalizedEntryType::ToolUse {
            action_type,
            status,
            ..
        } => {
            assert!(matches!(status, ToolStatus::Success));
            // Content should be prefixed with tool name for generic MCP tools
            assert!(entry.content.starts_with("get-library-docs:"));
            assert!(entry.content.contains("/websites/react_dev"));
            match action_type {
                ActionType::Tool {
                    tool_name,
                    arguments,
                    result,
                } => {
                    assert_eq!(tool_name, "get-library-docs");
                    let args = arguments.expect("arguments present");
                    #[derive(serde::Deserialize)]
                    struct Args {
                        context7CompatibleLibraryID: String,
                    }
                    let parsed: Args = serde_json::from_value(args).expect("args parse");
                    assert_eq!(parsed.context7CompatibleLibraryID, "/websites/react_dev");
                    // Also expect a Markdown result extracted from content
                    let result = result.expect("result present");
                    match result.r#type {
                        executors::logs::ToolResultValueType::Markdown => {}
                        _ => panic!("expected markdown result"),
                    }
                    assert!(
                        result
                            .value
                            .as_str()
                            .unwrap_or_default()
                            .contains("CODE SNIPPETS")
                    );
                }
                other => panic!("expected Tool(get-library-docs), got {:?}", other),
            }
        }
        _ => panic!("expected ToolUse"),
    }
}

#[tokio::test]
async fn test_tool_write_file() {
    let sample = r#"
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call","toolCallId":"write_file-1758668883504","title":"Writing to drill.md","kind":"edit","status":"in_progress","locations":[{"type":"ToolCallLocation","path":"/var/tmp/vibe-kanban-dev/worktrees/01be-this-is-a-tool-u/drill.md"}]}}
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call_update","toolCallId":"write_file-1758668883504","status":"completed","content":[{"type":"diff","path":"drill.md","oldText":"","newText":"This is a drill file.\n"}]}}
"#;
    let worktree = PathBuf::from("/var/tmp/vibe-kanban-dev/worktrees/01be-this-is-a-tool-u");
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &worktree);
    for line in sample.trim().lines() {
        msg_store.push_stdout(format!("{}\n", line.trim_end_matches('\n')));
    }
    drain().await;
    let hist = msg_store.get_history();
    let entry = last_tooluse_entry(&hist);
    match entry.entry_type {
        NormalizedEntryType::ToolUse {
            tool_name,
            action_type,
            status,
        } => {
            assert_eq!(tool_name, "Writing to drill.md");
            assert!(matches!(status, ToolStatus::Success));
            match action_type {
                ActionType::FileEdit { path, changes } => {
                    // Expect relative path and a write of the new content for a brand new file
                    assert_eq!(path, "drill.md");
                    assert!(!changes.is_empty());
                    match &changes[0] {
                        executors::logs::FileChange::Write { content } => {
                            assert_eq!(content, "This is a drill file.\n");
                        }
                        other => panic!("expected write change, got {:?}", other),
                    }
                }
                _ => panic!("expected file edit action"),
            }
        }
        _ => panic!("expected ToolUse"),
    }
}

#[tokio::test]
async fn test_tool_replace() {
    let sample = r#"
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call","toolCallId":"replace-1758668889335","title":"drill.md: This is a drill file. => This is a drill markdown file....","kind":"edit","status":"in_progress","locations":[{"type":"ToolCallLocation","path":"/var/tmp/vibe-kanban-dev/worktrees/01be-this-is-a-tool-u/drill.md"}]}}
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call_update","toolCallId":"replace-1758668889335","status":"completed","content":[{"type":"diff","path":"drill.md","oldText":"This is a drill file.\n","newText":"This is a drill markdown file.\n"}]}}
"#;
    let worktree = PathBuf::from("/var/tmp/vibe-kanban-dev/worktrees/01be-this-is-a-tool-u");
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &worktree);
    for line in sample.trim().lines() {
        msg_store.push_stdout(format!("{}\n", line.trim_end_matches('\n')));
    }
    drain().await;
    let hist = msg_store.get_history();
    let entry = last_tooluse_entry(&hist);
    match entry.entry_type {
        NormalizedEntryType::ToolUse {
            tool_name,
            action_type,
            status,
        } => {
            assert_eq!(
                tool_name,
                "drill.md: This is a drill file. => This is a drill markdown file...."
            );
            assert!(matches!(status, ToolStatus::Success));
            match action_type {
                ActionType::FileEdit { path, changes } => {
                    assert_eq!(path, "drill.md");
                    assert!(!changes.is_empty());
                    // Expect an edit unified diff capturing the replacement
                    match &changes[0] {
                        executors::logs::FileChange::Edit { unified_diff, .. } => {
                            assert!(unified_diff.contains("--- a/drill.md"));
                            assert!(unified_diff.contains("+++ b/drill.md"));
                            assert!(unified_diff.contains("-This is a drill file."));
                            assert!(unified_diff.contains("+This is a drill markdown file."));
                        }
                        other => panic!("expected edit diff, got {:?}", other),
                    }
                }
                _ => panic!("expected file edit action"),
            }
        }
        _ => panic!("expected ToolUse"),
    }
}

#[tokio::test]
async fn test_tool_run_shell_command() {
    let sample = r#"
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","toolCall":{"toolCallId":"run_shell_command-1758668892185","kind":"execute","status":"pending","title":"rm /var/tmp/vibe-kanban-dev/worktrees/01be-this-is-a-tool-u/drill.md (This command will permanently delete the drill.md file.)","content":[],"locations":[]},"options":[{"optionId":"proceed_always","name":"Always Allow rm","kind":"allow_always"},{"optionId":"proceed_once","name":"Allow","kind":"allow_once"},{"optionId":"cancel","name":"Reject","kind":"reject_once"}]}
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call_update","toolCallId":"run_shell_command-1758668892185","status":"completed","content":[]}}
"#;
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &PathBuf::from("/tmp"));
    for line in sample.trim().lines() {
        msg_store.push_stdout(format!("{}\n", line.trim_end_matches('\n')));
    }
    drain().await;
    let hist = msg_store.get_history();
    let entry = last_tooluse_entry(&hist);
    match entry.entry_type {
        NormalizedEntryType::ToolUse {
            action_type,
            status,
            ..
        } => {
            assert!(matches!(status, ToolStatus::Success));
            match action_type {
                ActionType::CommandRun { command, result } => {
                    assert_eq!(
                        command,
                        "rm /var/tmp/vibe-kanban-dev/worktrees/01be-this-is-a-tool-u/drill.md"
                    );
                    let res = result.expect("result present");
                    assert!(matches!(
                        res.exit_status,
                        Some(CommandExitStatus::Success { success: true })
                    ));
                    assert_eq!(res.output.as_deref(), None);
                }
                other => panic!("expected command run, got {:?}", other),
            }
        }
        _ => panic!("expected ToolUse"),
    }
}

#[tokio::test]
async fn test_tool_run_shell_command_with_result_1() {
    let sample = r#"
[acp-raw] {"sessionId":"5a567a18-8918-4a7a-8bc0-29075f0e41c2","toolCall":{"toolCallId":"run_shell_command-1758677311799","kind":"execute","status":"pending","title":"echi hi (Run `echi hi` to see if it's a valid command.)","content":[],"locations":[]},"options":[{"optionId":"proceed_always","name":"Always Allow echi","kind":"allow_always"},{"optionId":"proceed_once","name":"Allow","kind":"allow_once"},{"optionId":"cancel","name":"Reject","kind":"reject_once"}]}
[acp-raw] {"sessionId":"5a567a18-8918-4a7a-8bc0-29075f0e41c2","update":{"sessionUpdate":"tool_call_update","toolCallId":"run_shell_command-1758677311799","status":"completed","content":[{"type":"content","content":{"type":"text","text":"bash: line 1: echi: command not found"}}]}}
"#;
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &PathBuf::from("/tmp"));
    for line in sample.trim().lines() {
        msg_store.push_stdout(format!("{}\n", line.trim_end_matches('\n')));
    }
    drain().await;
    let hist = msg_store.get_history();
    let entry = last_tooluse_entry(&hist);
    match entry.entry_type {
        NormalizedEntryType::ToolUse {
            action_type,
            status,
            ..
        } => {
            assert!(matches!(status, ToolStatus::Success));
            match action_type {
                ActionType::CommandRun { command, result } => {
                    assert_eq!(command, "echi hi");
                    let res = result.expect("result present");
                    assert!(matches!(
                        res.exit_status,
                        Some(CommandExitStatus::Success { success: true })
                    ));
                    assert!(
                        res.output
                            .as_deref()
                            .unwrap_or("")
                            .contains("command not found")
                    );
                }
                other => panic!("expected command run, got {:?}", other),
            }
        }
        _ => panic!("expected ToolUse"),
    }
}

#[tokio::test]
async fn test_tool_run_shell_command_with_result_2() {
    let sample = r#"
[acp-raw] {"sessionId":"5a567a18-8918-4a7a-8bc0-29075f0e41c2","toolCall":{"toolCallId":"run_shell_command-1758677314172","kind":"execute","status":"pending","title":"echo hi (Run `echo hi` to see if it's a valid command.)","content":[],"locations":[]},"options":[{"optionId":"proceed_always","name":"Always Allow echo","kind":"allow_always"},{"optionId":"proceed_once","name":"Allow","kind":"allow_once"},{"optionId":"cancel","name":"Reject","kind":"reject_once"}]}
[acp-raw] {"sessionId":"5a567a18-8918-4a7a-8bc0-29075f0e41c2","update":{"sessionUpdate":"tool_call_update","toolCallId":"run_shell_command-1758677314172","status":"completed","content":[{"type":"content","content":{"type":"text","text":"hi"}}]}}
"#;
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &PathBuf::from("/tmp"));
    for line in sample.trim().lines() {
        msg_store.push_stdout(format!("{}\n", line.trim_end_matches('\n')));
    }
    drain().await;
    let hist = msg_store.get_history();
    let entry = last_tooluse_entry(&hist);
    match entry.entry_type {
        NormalizedEntryType::ToolUse {
            action_type,
            status,
            ..
        } => {
            assert!(matches!(status, ToolStatus::Success));
            match action_type {
                ActionType::CommandRun { command, result } => {
                    assert_eq!(command, "echo hi");
                    let res = result.expect("result present");
                    assert!(matches!(
                        res.exit_status,
                        Some(CommandExitStatus::Success { success: true })
                    ));
                    assert!(res.output.as_deref().unwrap_or("").contains("hi"));
                }
                other => panic!("expected command run, got {:?}", other),
            }
        }
        _ => panic!("expected ToolUse"),
    }
}

#[tokio::test]
async fn test_tool_save_memory() {
    let sample = r####"
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","toolCall":{"toolCallId":"save_memory-1758668894623","kind":"think","status":"pending","title":"in ~/.gemini/GEMINI.md","content":[{"type":"diff","path":"/home/user/.gemini/GEMINI.md","oldText":"## Gemini Added Memories\n- The use..."}],"locations":[]},"options":[{"optionId":"proceed_always","name":"Allow All Edits","kind":"allow_always"},{"optionId":"proceed_once","name":"Allow","kind":"allow_once"},{"optionId":"cancel","name":"Reject","kind":"reject_once"}]}
[acp-raw] {"sessionId":"5f4486ec-c51c-4c21-bf77-8569b238abd8","update":{"sessionUpdate":"tool_call_update","toolCallId":"save_memory-1758668894623","status":"completed","content":[{"type":"content","content":{"type":"text","text":"Okay, I've remembered that: \"I have completed a tool use drill, using each tool exactly once.\""}}]}}
"####;
    let msg_store = Arc::new(MsgStore::new());
    let gem = make_gemini();
    gem.normalize_logs(msg_store.clone(), &PathBuf::from("/tmp"));
    for line in sample.trim().lines() {
        msg_store.push_stdout(format!("{}\n", line.trim_end_matches('\n')));
    }
    drain().await;
    let hist = msg_store.get_history();
    let entry = last_tooluse_entry(&hist);
    match entry.entry_type {
        NormalizedEntryType::ToolUse {
            tool_name: _display,
            action_type,
            status,
        } => {
            assert!(matches!(status, ToolStatus::Success));
            // Treat think/save_memory as a generic tool to expose result
            match action_type {
                ActionType::Tool {
                    tool_name,
                    arguments,
                    result,
                } => {
                    assert_eq!(tool_name, "save_memory");
                    let args_val = arguments.expect("args present");
                    if let Some(obj) = args_val.as_object() {
                        if let Some(content) = obj.get("content").and_then(|v| v.as_array()) {
                            assert!(!content.is_empty());
                            let first = &content[0];
                            assert_eq!(first.get("type").and_then(|v| v.as_str()), Some("diff"));
                            assert_eq!(
                                first.get("path").and_then(|v| v.as_str()),
                                Some("/home/user/.gemini/GEMINI.md")
                            );
                            assert!(
                                first
                                    .get("oldText")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .contains("## Gemini Added Memories")
                            );
                        } else if let Some(s) = obj.get("content").and_then(|v| v.as_str()) {
                            // Fallback: content as aggregated text
                            assert!(s.contains("I've remembered"));
                        } else {
                            panic!("expected content array or text in arguments");
                        }
                    } else if let Some(s) = args_val.as_str() {
                        // Fallback: arguments as text
                        assert!(s.contains("I've remembered"));
                    } else {
                        panic!("unexpected arguments shape");
                    }
                    let res = result.expect("result present");
                    match res.r#type {
                        executors::logs::ToolResultValueType::Markdown => {}
                        _ => panic!("expected markdown result"),
                    }
                    assert!(
                        res.value
                            .as_str()
                            .unwrap_or_default()
                            .contains("I've remembered")
                    );
                }
                other => panic!("expected Tool(save_memory), got {:?}", other),
            }
            assert_eq!(entry.content, "Saving memory");
        }
        _ => panic!("expected ToolUse"),
    }
}

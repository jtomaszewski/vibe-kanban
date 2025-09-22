use std::{
    collections::{BTreeSet, HashMap},
    path::{Path, PathBuf},
    sync::Arc,
};

use futures::StreamExt;
use lazy_static::lazy_static;
use regex::Regex;
use workspace_utils::msg_store::MsgStore;

pub use super::AcpAgentHarness;
use super::{AcpEvent, AcpEventParser, StreamingState, StreamingText, parser::ParsedLine};
use crate::logs::{
    ActionType, FileChange, NormalizedEntry, NormalizedEntryType, ToolResult, ToolResultValueType,
    ToolStatus as LogToolStatus,
    stderr_processor::normalize_stderr_logs,
    utils::{ConversationPatch, EntryIndexProvider},
};

pub fn normalize_logs(msg_store: Arc<MsgStore>, worktree_path: &Path) {
    // stderr normalization
    let entry_index = EntryIndexProvider::start_from(&msg_store);
    normalize_stderr_logs(msg_store.clone(), entry_index.clone());

    // stdout normalization (main loop)
    let worktree_path = worktree_path.to_path_buf();
    // Type aliases to simplify complex state types and appease clippy
    tokio::spawn(async move {
        type ToolState = (
            usize,
            agent_client_protocol::ToolKind,
            String,
            Option<PathBuf>,
            Option<serde_json::Value>,
        );
        type ToolStates = std::collections::HashMap<String, ToolState>;

        let mut stored_session_id = false;
        let mut streaming: StreamingState = StreamingState::default();
        let mut tool_states: ToolStates = HashMap::new();

        let mut stdout_lines = msg_store.stdout_lines_stream();
        while let Some(Ok(line)) = stdout_lines.next().await {
            if let Some(parsed) = AcpEventParser::parse_line(&line) {
                match parsed {
                    ParsedLine::SessionId(id) => {
                        if !stored_session_id {
                            msg_store.push_session_id(id);
                            stored_session_id = true;
                        }
                    }
                    ParsedLine::Error(msg) => {
                        let idx = entry_index.next();
                        let entry = NormalizedEntry {
                            timestamp: None,
                            entry_type: NormalizedEntryType::ErrorMessage,
                            content: msg,
                            metadata: None,
                        };
                        msg_store.push_patch(ConversationPatch::add_normalized_entry(idx, entry));
                    }
                    ParsedLine::Done => {
                        streaming.assistant_text = None;
                        streaming.thinking_text = None;
                    }
                    ParsedLine::Event(event) => match event {
                        AcpEvent::SessionStart(sid) => {
                            if !stored_session_id {
                                msg_store.push_session_id(sid);
                                stored_session_id = true;
                            }
                        }
                        AcpEvent::Message(content) => {
                            streaming.thinking_text = None;
                            if let agent_client_protocol::ContentBlock::Text(text) = content {
                                let is_new = streaming.assistant_text.is_none();
                                if is_new {
                                    let idx = entry_index.next();
                                    streaming.assistant_text = Some(StreamingText {
                                        index: idx,
                                        content: String::new(),
                                        started_at: chrono::Utc::now(),
                                    });
                                }
                                if let Some(ref mut s) = streaming.assistant_text {
                                    s.content.push_str(&text.text);
                                    let entry = NormalizedEntry {
                                        timestamp: None,
                                        entry_type: NormalizedEntryType::AssistantMessage,
                                        content: s.content.clone(),
                                        metadata: None,
                                    };
                                    let patch = if is_new {
                                        ConversationPatch::add_normalized_entry(s.index, entry)
                                    } else {
                                        ConversationPatch::replace(s.index, entry)
                                    };
                                    msg_store.push_patch(patch);
                                }
                            }
                        }
                        AcpEvent::Thought(content) => {
                            streaming.assistant_text = None;
                            if let agent_client_protocol::ContentBlock::Text(text) = content {
                                let is_new = streaming.thinking_text.is_none();
                                if is_new {
                                    let idx = entry_index.next();
                                    streaming.thinking_text = Some(StreamingText {
                                        index: idx,
                                        content: String::new(),
                                        started_at: chrono::Utc::now(),
                                    });
                                }
                                if let Some(ref mut s) = streaming.thinking_text {
                                    s.content.push_str(&text.text);
                                    let entry = NormalizedEntry {
                                        timestamp: None,
                                        entry_type: NormalizedEntryType::Thinking,
                                        content: s.content.clone(),
                                        metadata: None,
                                    };
                                    let patch = if is_new {
                                        ConversationPatch::add_normalized_entry(s.index, entry)
                                    } else {
                                        ConversationPatch::replace(s.index, entry)
                                    };
                                    msg_store.push_patch(patch);
                                }
                            }
                        }
                        AcpEvent::Plan(plan) => {
                            streaming.assistant_text = None;
                            streaming.thinking_text = None;
                            let mut body = String::from("Plan:\n");
                            for (i, e) in plan.entries.iter().enumerate() {
                                body.push_str(&format!("{}. {}\n", i + 1, e.content));
                            }
                            let idx = entry_index.next();
                            let entry = NormalizedEntry {
                                timestamp: None,
                                entry_type: NormalizedEntryType::SystemMessage,
                                content: body,
                                metadata: None,
                            };
                            msg_store
                                .push_patch(ConversationPatch::add_normalized_entry(idx, entry));
                        }
                        AcpEvent::AvailableCommands(cmds) => {
                            let mut body = String::from("Available commands:\n");
                            for c in &cmds {
                                body.push_str(&format!("- {}\n", c.name));
                            }
                            let idx = entry_index.next();
                            let entry = NormalizedEntry {
                                timestamp: None,
                                entry_type: NormalizedEntryType::SystemMessage,
                                content: body,
                                metadata: None,
                            };
                            msg_store
                                .push_patch(ConversationPatch::add_normalized_entry(idx, entry));
                        }
                        AcpEvent::CurrentMode(mode_id) => {
                            let idx = entry_index.next();
                            let entry = NormalizedEntry {
                                timestamp: None,
                                entry_type: NormalizedEntryType::SystemMessage,
                                content: format!("Current mode: {}", mode_id.0),
                                metadata: None,
                            };
                            msg_store
                                .push_patch(ConversationPatch::add_normalized_entry(idx, entry));
                        }
                        AcpEvent::RequestPermission(perm) => {
                            if let Ok(tc) =
                                agent_client_protocol::ToolCall::try_from(perm.tool_call)
                            {
                                let is_new = !tool_states.contains_key(&tc.id.0.to_string());
                                let idx = if is_new {
                                    entry_index.next()
                                } else {
                                    tool_states[&tc.id.0.to_string()].0
                                };
                                let path = tc.locations.first().map(|l| {
                                    PathBuf::from(workspace_utils::path::make_path_relative(
                                        &l.path.to_string_lossy(),
                                        &worktree_path.to_string_lossy(),
                                    ))
                                });
                                let action = map_to_action_type(&tc, &path);
                                let entry = NormalizedEntry {
                                    timestamp: None,
                                    entry_type: NormalizedEntryType::ToolUse {
                                        tool_name: tc.title.clone(),
                                        action_type: action,
                                        status: convert_tool_status(&tc.status),
                                    },
                                    content: get_tool_content(&tc),
                                    metadata: None,
                                };
                                let patch = if is_new {
                                    ConversationPatch::add_normalized_entry(idx, entry)
                                } else {
                                    ConversationPatch::replace(idx, entry)
                                };
                                msg_store.push_patch(patch);
                                if is_new {
                                    let saved_args = build_input_arguments(&tc);
                                    tool_states.insert(
                                        tc.id.0.to_string(),
                                        (idx, tc.kind, tc.title, path, saved_args),
                                    );
                                }
                            }
                        }
                        AcpEvent::ToolCall(tc) => {
                            streaming.assistant_text = None;
                            streaming.thinking_text = None;
                            let is_new = !tool_states.contains_key(&tc.id.0.to_string());
                            let idx = if is_new {
                                entry_index.next()
                            } else {
                                tool_states[&tc.id.0.to_string()].0
                            };
                            let path = tc.locations.first().map(|l| {
                                PathBuf::from(workspace_utils::path::make_path_relative(
                                    &l.path.to_string_lossy(),
                                    &worktree_path.to_string_lossy(),
                                ))
                            });
                            let action = map_to_action_type(&tc, &path);
                            let entry = NormalizedEntry {
                                timestamp: None,
                                entry_type: NormalizedEntryType::ToolUse {
                                    tool_name: tc.title.clone(),
                                    action_type: action,
                                    status: convert_tool_status(&tc.status),
                                },
                                content: get_tool_content(&tc),
                                metadata: None,
                            };
                            let patch = if is_new {
                                ConversationPatch::add_normalized_entry(idx, entry)
                            } else {
                                ConversationPatch::replace(idx, entry)
                            };
                            msg_store.push_patch(patch);
                            if is_new {
                                let saved_args = build_input_arguments(&tc);
                                tool_states.insert(
                                    tc.id.0.to_string(),
                                    (idx, tc.kind, tc.title, path, saved_args),
                                );
                            }
                        }
                        AcpEvent::ToolUpdate(update) => {
                            let tool_id = update.id.0.to_string();
                            if let Ok(tc) =
                                agent_client_protocol::ToolCall::try_from(update.clone())
                            {
                                streaming.assistant_text = None;
                                streaming.thinking_text = None;
                                let is_new = !tool_states.contains_key(&tc.id.0.to_string());
                                let idx = if is_new {
                                    entry_index.next()
                                } else {
                                    tool_states[&tc.id.0.to_string()].0
                                };
                                let path = tc.locations.first().map(|l| {
                                    PathBuf::from(workspace_utils::path::make_path_relative(
                                        &l.path.to_string_lossy(),
                                        &worktree_path.to_string_lossy(),
                                    ))
                                });
                                let action = map_to_action_type(&tc, &path);
                                let entry = NormalizedEntry {
                                    timestamp: None,
                                    entry_type: NormalizedEntryType::ToolUse {
                                        tool_name: tc.title.clone(),
                                        action_type: action,
                                        status: convert_tool_status(&tc.status),
                                    },
                                    content: get_tool_content(&tc),
                                    metadata: None,
                                };
                                let patch = if is_new {
                                    ConversationPatch::add_normalized_entry(idx, entry)
                                } else {
                                    ConversationPatch::replace(idx, entry)
                                };
                                msg_store.push_patch(patch);
                                if is_new {
                                    let saved_args = build_input_arguments(&tc);
                                    tool_states.insert(
                                        tc.id.0.to_string(),
                                        (idx, tc.kind, tc.title, path, saved_args),
                                    );
                                }
                            } else if let Some(tracked) = tool_states.get(&tool_id) {
                                // Reconstruct a stub ToolCall to compute action and content consistently
                                let fields = &update.fields;
                                let tc_stub = agent_client_protocol::ToolCall {
                                    id: update.id.clone(),
                                    title: tracked.2.clone(),
                                    kind: tracked.1,
                                    status: fields.status.unwrap_or_default(),
                                    content: fields.content.clone().unwrap_or_default(),
                                    locations: tracked
                                        .3
                                        .as_ref()
                                        .map(|p| {
                                            vec![agent_client_protocol::ToolCallLocation {
                                                path: p.clone(),
                                                line: None,
                                                meta: None,
                                            }]
                                        })
                                        .unwrap_or_default(),
                                    raw_input: fields.raw_input.clone(),
                                    raw_output: fields.raw_output.clone(),
                                    meta: None,
                                };
                                // Map action then prefer saved arguments for think tools
                                let mut action = map_to_action_type(&tc_stub, &tracked.3);
                                action = match action {
                                    ActionType::Tool {
                                        tool_name,
                                        arguments,
                                        result,
                                    } => {
                                        let new_args = if matches!(
                                            tracked.1,
                                            agent_client_protocol::ToolKind::Think
                                        ) {
                                            // For think tools, prefer original input args over update-provided args
                                            tracked.4.clone().or(arguments)
                                        } else {
                                            arguments
                                        };
                                        ActionType::Tool {
                                            tool_name,
                                            arguments: new_args,
                                            result,
                                        }
                                    }
                                    other => other,
                                };
                                let content = get_tool_content(&tc_stub);
                                let entry = NormalizedEntry {
                                    timestamp: None,
                                    entry_type: NormalizedEntryType::ToolUse {
                                        tool_name: tracked.2.clone(),
                                        action_type: action,
                                        status: update
                                            .fields
                                            .status
                                            .map(|s| convert_tool_status(&s))
                                            .unwrap_or(LogToolStatus::Created),
                                    },
                                    content,
                                    metadata: None,
                                };
                                msg_store.push_patch(ConversationPatch::replace(tracked.0, entry));
                            } else {
                                // No tracked state and cannot reconstruct full ToolCall: create a minimal entry from update
                                let fields = &update.fields;
                                let idx = entry_index.next();
                                let title = extract_tool_name_from_id(update.id.0.as_ref())
                                    .unwrap_or_else(|| update.id.0.to_string());
                                let kind = fields
                                    .kind
                                    .unwrap_or(agent_client_protocol::ToolKind::Think);
                                let tc_stub = agent_client_protocol::ToolCall {
                                    id: update.id.clone(),
                                    title: title.clone(),
                                    kind,
                                    status: fields.status.unwrap_or_default(),
                                    content: fields.content.clone().unwrap_or_default(),
                                    locations: vec![],
                                    raw_input: fields.raw_input.clone(),
                                    raw_output: fields.raw_output.clone(),
                                    meta: None,
                                };
                                let mut action = map_to_action_type(&tc_stub, &None);
                                action = match action {
                                    ActionType::Tool {
                                        tool_name,
                                        arguments,
                                        result,
                                    } => {
                                        let new_args = if arguments.is_some() {
                                            arguments
                                        } else if matches!(
                                            kind,
                                            agent_client_protocol::ToolKind::Think
                                        ) {
                                            build_input_arguments(&tc_stub)
                                        } else {
                                            None
                                        };
                                        ActionType::Tool {
                                            tool_name,
                                            arguments: new_args,
                                            result,
                                        }
                                    }
                                    other => other,
                                };
                                let content = get_tool_content(&tc_stub);
                                let entry = NormalizedEntry {
                                    timestamp: None,
                                    entry_type: NormalizedEntryType::ToolUse {
                                        tool_name: title,
                                        action_type: action,
                                        status: fields
                                            .status
                                            .as_ref()
                                            .map(convert_tool_status)
                                            .unwrap_or(LogToolStatus::Created),
                                    },
                                    content,
                                    metadata: None,
                                };
                                msg_store.push_patch(ConversationPatch::add_normalized_entry(
                                    idx, entry,
                                ));
                            }
                        }
                        AcpEvent::Error(err) => {
                            let idx = entry_index.next();
                            let entry = NormalizedEntry {
                                timestamp: None,
                                entry_type: NormalizedEntryType::ErrorMessage,
                                content: err,
                                metadata: None,
                            };
                            msg_store
                                .push_patch(ConversationPatch::add_normalized_entry(idx, entry));
                        }
                    },
                }
            }
        }

        fn map_to_action_type(
            tc: &agent_client_protocol::ToolCall,
            path: &Option<PathBuf>,
        ) -> ActionType {
            match tc.kind {
                agent_client_protocol::ToolKind::Read => {
                    // Special-case: read_many_files style titles parsed via helper
                    if let Some(mut args) = AcpEventParser::parse_read_many_files(&tc.title)
                        .or_else(|| parse_read_many_files_fallback(&tc.title))
                    {
                        // Union with fallback extraction to be robust to formatting quirks
                        if let Some(fb) = parse_read_many_files_fallback(&tc.title) {
                            let mut set: BTreeSet<String> = args.patterns.into_iter().collect();
                            for p in fb.patterns {
                                set.insert(p);
                            }
                            args.patterns = set.into_iter().collect();
                            if args.separator.is_none() {
                                args.separator = fb.separator;
                            }
                        }
                        if args.target_dir.as_os_str().is_empty()
                            && let Some(td) = extract_target_dir_from_tool_content(tc)
                        {
                            args.target_dir = td;
                        }
                        let result = collect_text_content(tc).map(|text| ToolResult {
                            r#type: ToolResultValueType::Markdown,
                            value: serde_json::Value::String(text),
                        });
                        return ActionType::Tool {
                            tool_name: "read_many_files".to_string(),
                            arguments: Some(serde_json::to_value(args).unwrap_or_default()),
                            result,
                        };
                    }
                    ActionType::FileRead {
                        path: path
                            .clone()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .to_string(),
                    }
                }
                agent_client_protocol::ToolKind::Edit => {
                    let changes = extract_file_changes(tc, path);
                    ActionType::FileEdit {
                        path: path
                            .clone()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .to_string(),
                        changes,
                    }
                }
                agent_client_protocol::ToolKind::Execute => {
                    let command = AcpEventParser::parse_execute_command(&tc.title);
                    // Prefer structured raw_output, else fallback to aggregated text content
                    let mut result = if let Some(out_val) = tc.raw_output.as_ref() {
                        serde_json::from_value::<super::ShellOutput>(out_val.clone())
                            .ok()
                            .map(|out| {
                                let mut exit_status = out
                                    .exit_code
                                    .map(|code| crate::logs::CommandExitStatus::ExitCode { code });
                                let output = out.stdout.or(out.stderr).unwrap_or_default();
                                if exit_status.is_none() && !output.is_empty() {
                                    exit_status = Some(crate::logs::CommandExitStatus::Success {
                                        success: true,
                                    });
                                }
                                crate::logs::CommandRunResult {
                                    exit_status,
                                    output: Some(output),
                                }
                            })
                    } else {
                        collect_text_content(tc).map(|text| crate::logs::CommandRunResult {
                            exit_status: Some(crate::logs::CommandExitStatus::Success {
                                success: true,
                            }),
                            output: Some(text),
                        })
                    };
                    // If we have no output but status is completed, mark as success
                    if result.is_none()
                        && matches!(tc.status, agent_client_protocol::ToolCallStatus::Completed)
                    {
                        result = Some(crate::logs::CommandRunResult {
                            exit_status: Some(crate::logs::CommandExitStatus::Success {
                                success: true,
                            }),
                            output: None,
                        });
                    }
                    ActionType::CommandRun { command, result }
                }
                agent_client_protocol::ToolKind::Delete => ActionType::FileEdit {
                    path: path
                        .clone()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .to_string(),
                    changes: vec![FileChange::Delete],
                },
                agent_client_protocol::ToolKind::Move => {
                    let new_path = tc
                        .raw_input
                        .as_ref()
                        .and_then(|v| serde_json::from_value::<super::MoveArgs>(v.clone()).ok())
                        .and_then(|args| args.resolve_new_path().map(|s| s.to_string()))
                        .unwrap_or_default();
                    ActionType::FileEdit {
                        path: path
                            .clone()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .to_string(),
                        changes: vec![crate::logs::FileChange::Rename { new_path }],
                    }
                }
                agent_client_protocol::ToolKind::Search => {
                    let query = tc
                        .raw_input
                        .as_ref()
                        .and_then(|v| serde_json::from_value::<super::SearchArgs>(v.clone()).ok())
                        .map(|a| a.query)
                        .unwrap_or_else(|| tc.title.clone());
                    ActionType::Search { query }
                }
                agent_client_protocol::ToolKind::Fetch => {
                    let mut url = tc
                        .raw_input
                        .as_ref()
                        .and_then(|v| serde_json::from_value::<super::FetchArgs>(v.clone()).ok())
                        .map(|a| a.url)
                        .unwrap_or_default();
                    if url.is_empty() {
                        // Fallback: try to extract first URL from the title
                        if let Some(extracted) = extract_url_from_text(&tc.title) {
                            url = extracted;
                        }
                    }
                    ActionType::WebFetch { url }
                }
                agent_client_protocol::ToolKind::Think => {
                    let tool_name = extract_tool_name_from_id(tc.id.0.as_ref())
                        .unwrap_or_else(|| tc.title.clone());
                    // For think/save_memory, surface both title and aggregated text content as arguments
                    let text = collect_text_content(tc);
                    let arguments = Some(match &text {
                        Some(t) => serde_json::json!({ "title": tc.title, "content": t }),
                        None => serde_json::json!({ "title": tc.title }),
                    });
                    let result = if let Some(output) = &tc.raw_output {
                        Some(ToolResult {
                            r#type: ToolResultValueType::Json,
                            value: output.clone(),
                        })
                    } else {
                        collect_text_content(tc).map(|text| ToolResult {
                            r#type: ToolResultValueType::Markdown,
                            value: serde_json::Value::String(text),
                        })
                    };
                    ActionType::Tool {
                        tool_name,
                        arguments,
                        result,
                    }
                }
                agent_client_protocol::ToolKind::SwitchMode => ActionType::Other {
                    description: "switch_mode".to_string(),
                },
                agent_client_protocol::ToolKind::Other => {
                    // Derive a friendlier tool name from the id if it looks like name-<digits>
                    let tool_name = extract_tool_name_from_id(tc.id.0.as_ref())
                        .unwrap_or_else(|| tc.title.clone());

                    // Some tools embed JSON args into the title instead of raw_input
                    let arguments = if let Some(raw) = &tc.raw_input {
                        Some(raw.clone())
                    } else if tc.title.trim_start().starts_with('{') {
                        // Title contains JSON arguments for the tool
                        serde_json::from_str::<serde_json::Value>(&tc.title).ok()
                    } else {
                        None
                    };
                    // Extract result: prefer raw_output (structured), else text content as Markdown
                    let result = if let Some(output) = &tc.raw_output {
                        Some(ToolResult {
                            r#type: ToolResultValueType::Json,
                            value: output.clone(),
                        })
                    } else {
                        collect_text_content(tc).map(|text| ToolResult {
                            r#type: ToolResultValueType::Markdown,
                            value: serde_json::Value::String(text),
                        })
                    };
                    ActionType::Tool {
                        tool_name,
                        arguments,
                        result,
                    }
                }
            }
        }

        fn extract_file_changes(
            tc: &agent_client_protocol::ToolCall,
            fallback_path: &Option<PathBuf>,
        ) -> Vec<FileChange> {
            let mut changes = Vec::new();
            for c in &tc.content {
                if let agent_client_protocol::ToolCallContent::Diff { diff } = c {
                    let path = diff.path.to_string_lossy().to_string();
                    let rel = if !path.is_empty() {
                        path
                    } else {
                        fallback_path
                            .clone()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .to_string()
                    };
                    let old_text_opt = diff.old_text.as_deref();
                    // If the file is new (empty or None old_text), treat as a Write
                    if old_text_opt.unwrap_or("").is_empty() {
                        changes.push(FileChange::Write {
                            content: diff.new_text.clone(),
                        });
                    } else {
                        let unified = workspace_utils::diff::create_unified_diff(
                            &rel,
                            old_text_opt.unwrap_or(""),
                            &diff.new_text,
                        );
                        changes.push(FileChange::Edit {
                            unified_diff: unified,
                            has_line_numbers: false,
                        });
                    }
                }
            }
            if changes.is_empty()
                && let Some(agent_client_protocol::ToolCallContent::Diff { diff }) = tc
                    .content
                    .iter()
                    .find(|c| matches!(c, agent_client_protocol::ToolCallContent::Diff { .. }))
            {
                changes.push(FileChange::Write {
                    content: diff.new_text.clone(),
                });
            }
            changes
        }

        fn get_tool_content(tc: &agent_client_protocol::ToolCall) -> String {
            let mut base = match tc.kind {
                agent_client_protocol::ToolKind::Execute => {
                    AcpEventParser::parse_execute_command(&tc.title)
                }
                agent_client_protocol::ToolKind::Think => "Saving memory".to_string(),
                agent_client_protocol::ToolKind::Other => {
                    let tool_name = extract_tool_name_from_id(tc.id.0.as_ref())
                        .unwrap_or_else(|| "tool".to_string());
                    if tc.title.is_empty() {
                        tool_name
                    } else {
                        format!("{}: {}", tool_name, tc.title)
                    }
                }
                agent_client_protocol::ToolKind::Read => {
                    if AcpEventParser::parse_read_many_files(&tc.title).is_some() {
                        // Concise description for read_many_files
                        if let Some(td) = extract_target_dir_from_tool_content(tc) {
                            format!("Read files in {}", td.to_string_lossy())
                        } else {
                            "Read files".to_string()
                        }
                    } else {
                        tc.title.clone()
                    }
                }
                _ => tc.title.clone(),
            };
            if tc
                .content
                .iter()
                .any(|c| matches!(c, agent_client_protocol::ToolCallContent::Terminal { .. }))
            {
                base.push_str(" [terminal]");
            }
            base
        }

        fn extract_tool_name_from_id(id: &str) -> Option<String> {
            if let Some(idx) = id.rfind('-') {
                let (head, tail) = id.split_at(idx);
                if tail
                    .trim_start_matches('-')
                    .chars()
                    .all(|c| c.is_ascii_digit())
                {
                    return Some(head.to_string());
                }
            }
            None
        }

        fn extract_url_from_text(text: &str) -> Option<String> {
            // Simple URL extractor
            lazy_static! {
                static ref URL_RE: Regex =
                    Regex::new(r#"https?://[^\s"')]+"#).expect("valid regex");
            }
            URL_RE.find(text).map(|m| m.as_str().to_string())
        }

        fn collect_text_content(tc: &agent_client_protocol::ToolCall) -> Option<String> {
            let mut out = String::new();
            for c in &tc.content {
                if let agent_client_protocol::ToolCallContent::Content { content } = c
                    && let agent_client_protocol::ContentBlock::Text(t) = content
                {
                    out.push_str(&t.text);
                    if !out.ends_with('\n') {
                        out.push('\n');
                    }
                }
            }
            if out.is_empty() { None } else { Some(out) }
        }

        fn build_input_arguments(
            tc: &agent_client_protocol::ToolCall,
        ) -> Option<serde_json::Value> {
            if let Some(raw) = &tc.raw_input {
                return Some(raw.clone());
            }
            if !tc.content.is_empty()
                && let Ok(val) = serde_json::to_value(&tc.content)
            {
                return Some(serde_json::json!({ "content": val }));
            }
            if !tc.title.is_empty() {
                return Some(serde_json::json!({ "title": tc.title }));
            }
            None
        }

        fn extract_target_dir_from_tool_content(
            tc: &agent_client_protocol::ToolCall,
        ) -> Option<PathBuf> {
            // Search text content blocks for Target Dir: `...`
            for c in &tc.content {
                if let agent_client_protocol::ToolCallContent::Content { content } = c
                    && let agent_client_protocol::ContentBlock::Text(txt) = content
                {
                    let s = &txt.text;
                    // Try backtick-delimited path first
                    if let Some(start) = s.find("Target Dir:") {
                        let after = &s[start + "Target Dir:".len()..];
                        // handle optional space and backtick
                        let after = after.trim_start();
                        if let Some(stripped) = after.strip_prefix('`') {
                            if let Some(end) = stripped.find('`') {
                                let v = &stripped[..end];
                                return Some(PathBuf::from(v));
                            }
                        } else {
                            // until end of line
                            let line = after.lines().next().unwrap_or("").trim();
                            if !line.is_empty() {
                                return Some(PathBuf::from(line.to_string()));
                            }
                        }
                    }
                }
            }
            None
        }

        // No special-casing for generic MCP misc tools — arguments are raw JSON if present

        fn parse_read_many_files_fallback(title: &str) -> Option<super::ReadManyFilesArgs> {
            let lower = title.to_lowercase();
            let pat_pos = lower.find("patterns:")? + 9;
            let after = &title[pat_pos..];
            let end_at = after.find('.').unwrap_or(after.len());
            let block = &title[pat_pos..pat_pos + end_at];

            // Extract patterns from both backticks and path-like tokens
            let mut set: BTreeSet<String> = BTreeSet::new();
            if let Ok(re_bt) = Regex::new(r"`([^`]*)`") {
                for cap in re_bt.captures_iter(block) {
                    if let Some(m) = cap.get(1) {
                        let s = m.as_str().trim();
                        if !s.is_empty() {
                            set.insert(s.to_string());
                        }
                    }
                }
            }
            if let Ok(re_path) = Regex::new(r"([A-Za-z0-9_\-*/.]+/[A-Za-z0-9_\-*/.]+)") {
                for cap in re_path.captures_iter(block) {
                    if let Some(m) = cap.get(1) {
                        let s = m.as_str().trim().trim_end_matches('.');
                        if !s.is_empty() {
                            set.insert(s.to_string());
                        }
                    }
                }
            }
            let mut patterns: Vec<String> = set.into_iter().collect();
            if patterns.is_empty() {
                // Fallback: push the raw block to allow downstream partial matching
                let cleaned = block.trim().to_string();
                if !cleaned.is_empty() {
                    patterns.push(cleaned);
                }
            }

            // Extract separator if present later in title (quoted string)
            let separator = if let Some(sep_idx) = lower.find("separator:") {
                let after = &title[sep_idx + 10..];
                if let Ok(re) = Regex::new(r#"\"([^\"]+)\""#) {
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

            if patterns.is_empty() {
                return None;
            }

            Some(super::ReadManyFilesArgs {
                patterns,
                target_dir: PathBuf::new(),
                excludes: vec![],
                separator,
            })
        }

        fn convert_tool_status(status: &agent_client_protocol::ToolCallStatus) -> LogToolStatus {
            match status {
                agent_client_protocol::ToolCallStatus::Pending
                | agent_client_protocol::ToolCallStatus::InProgress => LogToolStatus::Created,
                agent_client_protocol::ToolCallStatus::Completed => LogToolStatus::Success,
                agent_client_protocol::ToolCallStatus::Failed => LogToolStatus::Failed,
            }
        }
    });
}

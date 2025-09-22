use std::{collections::HashMap, path::PathBuf};

use agent_client_protocol as acp;
use serde::{Deserialize, Serialize};

// ========================
// Internal Event Types (for log normalization)
// ========================

/// Parsed event types for internal processing
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AcpEvent {
    SessionStart(String),
    Message(acp::ContentBlock),
    Thought(acp::ContentBlock),
    ToolCall(acp::ToolCall),
    ToolUpdate(acp::ToolCallUpdate),
    Plan(acp::Plan),
    AvailableCommands(Vec<acp::AvailableCommand>),
    CurrentMode(acp::SessionModeId),
    RequestPermission(acp::RequestPermissionRequest),
    Error(String),
}

// ========================
// Session Management Types
// ========================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionState {
    pub session_id: String,
    pub created_at: chrono::DateTime<chrono::Utc>,
    pub tool_states: HashMap<String, ToolState>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolState {
    pub id: String,
    pub kind: String,   // Store as string to avoid coupling to acp::ToolKind
    pub status: String, // Store as string to avoid coupling to acp::ToolCallStatus
    pub title: String,
    pub created_at: chrono::DateTime<chrono::Utc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<chrono::DateTime<chrono::Utc>>,
}

// ========================
// Streaming State (for normalizer)
// ========================

#[derive(Debug, Clone, Default)]
pub struct StreamingState {
    pub assistant_text: Option<StreamingText>,
    pub thinking_text: Option<StreamingText>,
    pub current_tool: Option<String>,
}

#[derive(Debug, Clone)]
pub struct StreamingText {
    pub index: usize,
    pub content: String,
    pub started_at: chrono::DateTime<chrono::Utc>,
}

// ========================
// Special parsing support
// ========================

/// Arguments for read_many_files tool (custom parsing)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadManyFilesArgs {
    pub patterns: Vec<String>,
    pub target_dir: PathBuf,
    #[serde(default)]
    pub excludes: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub separator: Option<String>,
}

// ========================
// Typed raw_input/raw_output for common tools
// ========================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoveArgs {
    #[serde(default)]
    pub new_path: Option<String>,
    #[serde(default)]
    pub to: Option<String>,
    #[serde(default)]
    pub destination: Option<String>,
}

impl MoveArgs {
    pub fn resolve_new_path(&self) -> Option<&str> {
        self.new_path
            .as_deref()
            .or(self.to.as_deref())
            .or(self.destination.as_deref())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchArgs {
    pub query: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FetchArgs {
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShellOutput {
    #[serde(default)]
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub stdout: Option<String>,
    #[serde(default)]
    pub stderr: Option<String>,
}

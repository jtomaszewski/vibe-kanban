use std::{
    collections::HashMap,
    fs::{self, OpenOptions},
    io::Write,
    path::PathBuf,
};

use anyhow::Result;
use convert_case::{Case, Casing};
use serde::{Deserialize, Serialize};

use super::types::SessionState;

/// Manages session persistence and state for ACP interactions
pub struct SessionManager {
    base_dir: PathBuf,
}

impl SessionManager {
    /// Create a new session manager with the given namespace
    pub fn new(namespace: impl Into<String>) -> Result<Self> {
        let namespace = namespace.into();
        let mut vk_dir = dirs::home_dir()
            .ok_or_else(|| anyhow::anyhow!("Could not determine home directory"))?
            .join(".vibe-kanban");

        if cfg!(debug_assertions) {
            vk_dir = vk_dir.join("dev");
        }

        let base_dir = vk_dir.join(&namespace);

        fs::create_dir_all(&base_dir)?;

        Ok(Self { base_dir })
    }

    /// Get the file path for a session
    fn session_file_path(&self, session_id: &str) -> PathBuf {
        self.base_dir.join(format!("{session_id}.jsonl"))
    }

    /// Append a raw JSON line to the session log
    ///
    /// We normalize ACP payloads by:
    /// - Removing top-level `sessionId`
    /// - Unwrapping the `update` envelope (store its object directly)
    /// - Dropping top-level `options` (permission menu). Note: `options` is
    ///   mutually exclusive with `update`, so when `update` is present we do not
    ///   perform any `options` stripping.
    pub fn append_raw_line(&self, session_id: &str, raw_json: &str) -> Result<()> {
        let normalized =
            Self::normalize_session_event(raw_json).unwrap_or_else(|| raw_json.to_string());

        let path = self.session_file_path(session_id);
        let mut file = OpenOptions::new().create(true).append(true).open(path)?;

        writeln!(file, "{normalized}")?;
        Ok(())
    }

    /// Attempt to normalize a raw ACP JSON event into a cleaner shape.
    /// Rules:
    /// - Remove top-level `sessionId` always.
    /// - If `update` is present with an object that has `sessionUpdate`, emit
    ///   a single-key object where key = camelCase(sessionUpdate) and value =
    ///   the `update` object minus `sessionUpdate`.
    /// - If `update` is absent, remove only top-level `options`.
    ///
    /// Returns None if the input is not a JSON object.
    fn normalize_session_event(raw_json: &str) -> Option<String> {
        let mut value: serde_json::Value = serde_json::from_str(raw_json).ok()?;

        // Only operate on objects
        let obj = value.as_object_mut()?;

        // Drop noisy sessionId if present
        obj.remove("sessionId");

        // unwrap update envelope if present
        if let Some(update_val) = obj.remove("update") {
            if let Some(mut update_obj) = update_val.as_object().cloned()
                && let Some(session_update) = update_obj
                    .remove("sessionUpdate")
                    .and_then(|v| v.as_str().map(|s| s.to_string()))
            {
                let key = session_update.to_case(Case::Camel);

                // Special simplification for agent text chunks
                if (key == "agentMessageChunk" || key == "agentThoughtChunk")
                    && update_obj
                        .get("content")
                        .and_then(|v| v.as_object())
                        .is_some()
                {
                    let content = update_obj.get("content").unwrap();
                    if let Some(content_obj) = content.as_object()
                        && content_obj.get("type").and_then(|v| v.as_str()) == Some("text")
                        && let Some(text) = content_obj.get("text").and_then(|v| v.as_str())
                    {
                        let simplified = if key == "agentMessageChunk" {
                            serde_json::json!({ "assistant": text })
                        } else {
                            serde_json::json!({ "thinking": text })
                        };
                        return serde_json::to_string(&simplified).ok();
                    }
                }

                // Default: re-envelope under camelCase key
                let mut out = serde_json::Map::new();
                out.insert(key, serde_json::Value::Object(update_obj));
                return serde_json::to_string(&serde_json::Value::Object(out)).ok();
            }
            serde_json::to_string(&update_val).ok()
        } else {
            // remove permission menu if present
            let mut cloned = obj.clone();
            cloned.remove("options");
            serde_json::to_string(&serde_json::Value::Object(cloned)).ok()
        }
    }

    /// Read the raw JSONL content of a session
    pub fn read_session_raw(&self, session_id: &str) -> Result<String> {
        let path = self.session_file_path(session_id);
        if !path.exists() {
            return Ok(String::new());
        }

        fs::read_to_string(path).map_err(Into::into)
    }

    /// Fork a session to create a new one with the same history
    pub fn fork_session(&self, old_id: &str, new_id: &str) -> Result<()> {
        let old_path = self.session_file_path(old_id);
        let new_path = self.session_file_path(new_id);

        if old_path.exists() {
            fs::copy(&old_path, &new_path)?;
        } else {
            // Create empty new file if old doesn't exist
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&new_path)?;
        }

        Ok(())
    }

    /// Delete a session
    pub fn delete_session(&self, session_id: &str) -> Result<()> {
        let path = self.session_file_path(session_id);
        if path.exists() {
            fs::remove_file(path)?;
        }
        Ok(())
    }

    /// List all session IDs
    pub fn list_sessions(&self) -> Result<Vec<String>> {
        let mut sessions = Vec::new();

        if let Ok(entries) = fs::read_dir(&self.base_dir) {
            for entry in entries.filter_map(Result::ok) {
                if let Some(name) = entry.file_name().to_str()
                    && name.ends_with(".jsonl")
                {
                    sessions.push(name.trim_end_matches(".jsonl").to_string());
                }
            }
        }

        sessions.sort();
        Ok(sessions)
    }

    /// Build a session state from raw JSONL
    pub fn build_session_state(&self, session_id: &str) -> Result<SessionState> {
        // For now, just return an empty state since we can't parse the events
        // without making AcpEvent serializable (which we can't because ACP types don't implement it)
        Ok(SessionState {
            session_id: session_id.to_string(),
            created_at: chrono::Utc::now(),
            tool_states: HashMap::new(),
        })
    }

    /// Generate a resume prompt from session history
    pub fn generate_resume_prompt(&self, session_id: &str, current_prompt: &str) -> Result<String> {
        let session_context = self.read_session_raw(session_id)?;

        Ok(format!(
            concat!(
                "RESUME CONTEXT FOR CONTINUING TASK\n\n",
                "=== EXECUTION HISTORY ===\n",
                "The following is the conversation history from this session:\n",
                "{}\n\n",
                "=== CURRENT REQUEST ===\n",
                "{}\n\n",
                "=== INSTRUCTIONS ===\n",
                "You are continuing work on the above task. The execution history shows ",
                "the previous conversation in this session. Please continue from where ",
                "the previous execution left off, taking into account all the context provided above."
            ),
            session_context, current_prompt
        ))
    }
}

/// Session metadata stored separately from events
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionMetadata {
    pub session_id: String,
    pub created_at: chrono::DateTime<chrono::Utc>,
    pub updated_at: chrono::DateTime<chrono::Utc>,
    pub parent_session: Option<String>,
    pub tags: Vec<String>,
}

impl SessionManager {
    /// Save session metadata
    pub fn save_metadata(&self, metadata: &SessionMetadata) -> Result<()> {
        let path = self
            .base_dir
            .join(format!("{}.meta.json", metadata.session_id));
        let json = serde_json::to_string_pretty(metadata)?;
        fs::write(path, json)?;
        Ok(())
    }

    /// Load session metadata
    pub fn load_metadata(&self, session_id: &str) -> Result<Option<SessionMetadata>> {
        let path = self.base_dir.join(format!("{session_id}.meta.json"));
        if !path.exists() {
            return Ok(None);
        }

        let json = fs::read_to_string(path)?;
        let metadata = serde_json::from_str(&json)?;
        Ok(Some(metadata))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_session_manager_creation() {
        let result = SessionManager::new("test_sessions");
        assert!(result.is_ok());
    }
}

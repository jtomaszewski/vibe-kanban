use std::{
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
};

use agent_client_protocol as proto;
use agent_client_protocol::Agent as _;
use command_group::{AsyncCommandGroup, AsyncGroupChild};
use futures::StreamExt;
use tokio::{io::AsyncWriteExt, process::Command, sync::mpsc};
use tokio_util::compat::{TokioAsyncReadCompatExt, TokioAsyncWriteCompatExt};
use tracing::error;
use workspace_utils::shell::get_shell_command;

use super::{AcpClient, SessionManager};
use crate::executors::{ExecutorError, SpawnedChild};

/// Reusable harness for ACP-based conns (Gemini, Qwen, etc.)
pub struct AcpAgentHarness;

impl Default for AcpAgentHarness {
    fn default() -> Self {
        Self::new()
    }
}

impl AcpAgentHarness {
    pub fn new() -> Self {
        Self
    }

    pub async fn spawn_with_command(
        &self,
        current_dir: &Path,
        prompt: String,
        full_command: String,
    ) -> Result<SpawnedChild, ExecutorError> {
        let (shell_cmd, shell_arg) = get_shell_command();
        let mut command = Command::new(shell_cmd);
        command
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .current_dir(current_dir)
            .arg(shell_arg)
            .arg(full_command)
            .env("NODE_NO_WARNINGS", "1");

        let mut child = command.group_spawn()?;

        let (exit_tx, exit_rx) = tokio::sync::oneshot::channel::<()>();
        Self::bootstrap_acp_connection(
            &mut child,
            current_dir.to_path_buf(),
            None,
            prompt,
            Some(exit_tx),
        )
        .await?;

        Ok(SpawnedChild {
            child,
            exit_signal: Some(exit_rx),
        })
    }

    pub async fn spawn_follow_up_with_command(
        &self,
        current_dir: &Path,
        prompt: String,
        session_id: &str,
        full_command: String,
    ) -> Result<SpawnedChild, ExecutorError> {
        let (shell_cmd, shell_arg) = get_shell_command();
        let mut command = Command::new(shell_cmd);
        command
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .current_dir(current_dir)
            .arg(shell_arg)
            .arg(full_command)
            .env("NODE_NO_WARNINGS", "1");

        let mut child = command.group_spawn()?;

        let (exit_tx, exit_rx) = tokio::sync::oneshot::channel::<()>();
        Self::bootstrap_acp_connection(
            &mut child,
            current_dir.to_path_buf(),
            Some(session_id.to_string()),
            prompt,
            Some(exit_tx),
        )
        .await?;

        Ok(SpawnedChild {
            child,
            exit_signal: Some(exit_rx),
        })
    }

    async fn bootstrap_acp_connection(
        child: &mut AsyncGroupChild,
        cwd: PathBuf,
        existing_session: Option<String>,
        prompt: String,
        exit_signal: Option<tokio::sync::oneshot::Sender<()>>,
    ) -> Result<(), ExecutorError> {
        // Take child's stdio for ACP wiring
        let orig_stdout = child.inner().stdout.take().ok_or_else(|| {
            ExecutorError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "Child process has no stdout",
            ))
        })?;
        let orig_stdin = child.inner().stdin.take().ok_or_else(|| {
            ExecutorError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "Child process has no stdin",
            ))
        })?;

        // Create replacement pipe for stdout tee
        let (pipe_reader, pipe_writer) = os_pipe::pipe().map_err(|e| {
            ExecutorError::Io(std::io::Error::other(format!("Failed to create pipe: {e}")))
        })?;
        child.inner().stdout = Some(Self::wrap_fd_as_child_stdout(pipe_reader)?);

        // Create output appender channel
        let writer = Self::wrap_fd_as_tokio_writer(pipe_writer)?;
        let shared_writer = Arc::new(tokio::sync::Mutex::new(writer));
        let (app_tx, mut app_rx) = mpsc::unbounded_channel::<String>();

        // Spawn output appender task
        {
            let shared_writer = shared_writer.clone();
            tokio::spawn(async move {
                while let Some(line) = app_rx.recv().await {
                    let mut data = line.into_bytes();
                    data.push(b'\n');
                    let mut w = shared_writer.lock().await;
                    let _ = w.write_all(&data).await;
                }
            });
        }

        // Create duplex for ACP client input
        let (mut to_acp_writer, acp_incoming_reader) = tokio::io::duplex(64 * 1024);
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);

        // Forward stdout to ACP incoming
        tokio::spawn(async move {
            let mut stdout_stream = tokio_util::io::ReaderStream::new(orig_stdout);
            while let Some(res) = stdout_stream.next().await {
                if *shutdown_rx.borrow() {
                    break;
                }
                match res {
                    Ok(data) => {
                        let _ = to_acp_writer.write_all(&data).await;
                    }
                    Err(_) => break,
                }
            }
        });

        // Build and run ACP client
        let outgoing = orig_stdin.compat_write();
        let incoming = acp_incoming_reader.compat();

        let shutdown_tx_local = shutdown_tx.clone();
        let mut exit_signal_tx = exit_signal;

        // Run ACP client in a LocalSet
        tokio::task::spawn_blocking(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("build runtime");

            rt.block_on(async move {
                let local = tokio::task::LocalSet::new();
                local
                    .run_until(async move {
                        // Create event and raw channels
                        // Typed events available for future use; raw lines forwarded and persisted
                        let (event_tx, mut _event_rx) =
                            mpsc::unbounded_channel::<crate::executors::gemini::acp::AcpEvent>();
                        let (raw_tx, mut raw_rx) = mpsc::unbounded_channel::<String>();

                        // Create session manager
                        let session_manager = match SessionManager::new("gemini_sessions") {
                            Ok(sm) => sm,
                            Err(e) => {
                                error!("Failed to create session manager: {}", e);
                                return;
                            }
                        };
                        let session_manager = std::sync::Arc::new(session_manager);

                        // Create ACP client
                        let client = AcpClient::new(event_tx.clone(), raw_tx);

                        // Set up connection
                        let (conn, io_fut) =
                            proto::ClientSideConnection::new(client, outgoing, incoming, |fut| {
                                tokio::task::spawn_local(fut);
                            });

                        // Drive I/O
                        let io_handle = tokio::task::spawn_local(async move {
                            let _ = io_fut.await;
                        });

                        // Initialize
                        let _ = conn
                            .initialize(proto::InitializeRequest {
                                protocol_version: proto::V1,
                                client_capabilities: proto::ClientCapabilities {
                                    fs: proto::FileSystemCapability {
                                        read_text_file: false,
                                        write_text_file: false,
                                        meta: None,
                                    },
                                    terminal: false,
                                    meta: None,
                                },
                                meta: None,
                            })
                            .await;

                        // Authenticate
                        let _ = conn
                            .authenticate(proto::AuthenticateRequest {
                                method_id: proto::AuthMethodId("oauth-personal".into()),
                                meta: None,
                            })
                            .await;

                        // Handle session creation/forking
                        let (acp_session_id, display_session_id, prompt_to_send) =
                            if let Some(existing) = existing_session {
                                // Fork existing session
                                let new_ui_id = uuid::Uuid::new_v4().to_string();
                                let _ = session_manager.fork_session(&existing, &new_ui_id);

                                let history = session_manager.read_session_raw(&new_ui_id).ok();
                                let meta =
                                    history.map(|h| serde_json::json!({ "history_jsonl": h }));

                                match conn
                                    .new_session(proto::NewSessionRequest {
                                        mcp_servers: vec![],
                                        cwd: cwd.clone(),
                                        meta,
                                    })
                                    .await
                                {
                                    Ok(resp) => {
                                        let resume_prompt = session_manager
                                            .generate_resume_prompt(&new_ui_id, &prompt)
                                            .unwrap_or_else(|_| prompt.clone());
                                        (resp.session_id.0.to_string(), new_ui_id, resume_prompt)
                                    }
                                    Err(e) => {
                                        error!("Failed to create session: {}", e);
                                        return;
                                    }
                                }
                            } else {
                                // New session
                                match conn
                                    .new_session(proto::NewSessionRequest {
                                        mcp_servers: vec![],
                                        cwd: cwd.clone(),
                                        meta: None,
                                    })
                                    .await
                                {
                                    Ok(resp) => {
                                        let sid = resp.session_id.0.to_string();
                                        (sid.clone(), sid, prompt)
                                    }
                                    Err(e) => {
                                        error!("Failed to create session: {}", e);
                                        return;
                                    }
                                }
                            };

                        // Emit session ID
                        let _ = app_tx.send(format!("[acp-session] {display_session_id}"));

                        // Start raw event forwarder and persistence
                        let app_tx_clone = app_tx.clone();
                        let sess_id_for_writer = display_session_id.clone();
                        let sm_for_writer = session_manager.clone();
                        tokio::spawn(async move {
                            while let Some(raw) = raw_rx.recv().await {
                                // Forward to stdout
                                let _ = app_tx_clone.send(raw.clone());
                                // Persist to session file
                                if let Some(json) = raw.strip_prefix("[acp-raw] ") {
                                    let _ =
                                        sm_for_writer.append_raw_line(&sess_id_for_writer, json);
                                }
                            }
                        });

                        // Save prompt to session
                        let _ = session_manager.append_raw_line(
                            &display_session_id,
                            &serde_json::to_string(&serde_json::json!({ "user": prompt_to_send }))
                                .unwrap_or_default(),
                        );

                        // Build prompt request
                        let req = proto::PromptRequest {
                            session_id: proto::SessionId(acp_session_id.clone().into()),
                            prompt: vec![proto::ContentBlock::Text(proto::TextContent {
                                annotations: None,
                                text: prompt_to_send,
                                meta: None,
                            })],
                            meta: None,
                        };

                        // Send the prompt and await completion to obtain stop_reason
                        match conn.prompt(req).await {
                            Ok(resp) => {
                                // Emit done with stop_reason for richer consumers
                                let _ = app_tx.send(format!(
                                    "[acp-done] {}",
                                    serde_json::json!({
                                        "stop_reason": resp.stop_reason
                                    })
                                ));
                            }
                            Err(e) => {
                                let _ = app_tx
                                    .send(format!("[acp-error] failed to process prompt: {e}"));
                            }
                        }
                        // Notify container of completion
                        if let Some(tx) = exit_signal_tx.take() {
                            let _ = tx.send(());
                        }

                        // Cancel session work
                        let _ = conn
                            .cancel(proto::CancelNotification {
                                session_id: proto::SessionId(acp_session_id.into()),
                                meta: None,
                            })
                            .await;

                        // Cleanup
                        drop(conn);
                        let _ = shutdown_tx_local.send(true);
                        let _ = io_handle.await;
                        drop(app_tx);
                    })
                    .await;
            });
        });

        Ok(())
    }

    // OS file descriptor helpers
    fn wrap_fd_as_child_stdout(
        pipe_reader: os_pipe::PipeReader,
    ) -> Result<tokio::process::ChildStdout, ExecutorError> {
        #[cfg(unix)]
        {
            use std::os::unix::io::{FromRawFd, IntoRawFd, OwnedFd};
            let raw_fd = pipe_reader.into_raw_fd();
            let owned_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
            let std_stdout = std::process::ChildStdout::from(owned_fd);
            tokio::process::ChildStdout::from_std(std_stdout).map_err(ExecutorError::Io)
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::{FromRawHandle, IntoRawHandle, OwnedHandle};
            let raw_handle = pipe_reader.into_raw_handle();
            let owned_handle = unsafe { OwnedHandle::from_raw_handle(raw_handle) };
            let std_stdout = std::process::ChildStdout::from(owned_handle);
            tokio::process::ChildStdout::from_std(std_stdout).map_err(ExecutorError::Io)
        }
    }

    fn wrap_fd_as_tokio_writer(
        pipe_writer: os_pipe::PipeWriter,
    ) -> Result<impl tokio::io::AsyncWrite, ExecutorError> {
        #[cfg(unix)]
        {
            use std::os::unix::io::{FromRawFd, IntoRawFd, OwnedFd};
            let raw_fd = pipe_writer.into_raw_fd();
            let owned_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
            let std_file = std::fs::File::from(owned_fd);
            Ok(tokio::fs::File::from_std(std_file))
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::{FromRawHandle, IntoRawHandle, OwnedHandle};
            let raw_handle = pipe_writer.into_raw_handle();
            let owned_handle = unsafe { OwnedHandle::from_raw_handle(raw_handle) };
            let std_file = std::fs::File::from(owned_handle);
            Ok(tokio::fs::File::from_std(std_file))
        }
    }
}

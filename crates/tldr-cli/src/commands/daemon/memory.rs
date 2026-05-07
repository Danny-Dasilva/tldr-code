//! Process-wide memory defenses for the TLDR daemon
//!
//! Ports the memory-pressure protections from the Python sibling `llm-tldr`:
//!
//! 1. **Hard ceiling via `RLIMIT_AS`** — sets a virtual-address-space cap at
//!    daemon startup (Linux/BSD only; macOS `RLIMIT_AS` is a no-op and is
//!    skipped intentionally). The kernel will kill the process if it exceeds
//!    this, turning a runaway allocation into a clean crash instead of an
//!    OOM-killed host.
//!
//! 2. **Reactive pressure handler** — a background polling loop samples the
//!    daemon's RSS. When RSS crosses `MEMORY_CLEANUP_THRESHOLD_BYTES`, every
//!    registered cleanup callback is fired (drain the salsa cache, prune
//!    stale sessions, etc.). If after cleanup the RSS is still above
//!    `MEMORY_SHUTDOWN_THRESHOLD_BYTES`, the daemon initiates a graceful
//!    shutdown — a supervisor can respawn it fresh.
//!
//! 3. **Cleanup-callback registry** — other modules register `Arc<dyn Fn()>`
//!    closures (thread-safe, `Send + Sync`) that drop caches when called.
//!    This avoids circular type dependencies between the daemon core and its
//!    cache subsystems.
//!
//! All thresholds are tunable via env vars:
//!
//! | Env var                              | Default | Purpose                          |
//! |--------------------------------------|---------|----------------------------------|
//! | `TLDR_MEMORY_LIMIT_GB`               | 4       | `RLIMIT_AS` ceiling (GiB)        |
//! | `TLDR_MEMORY_CLEANUP_THRESHOLD_GB`   | 1.0     | Fire cleanup callbacks above    |
//! | `TLDR_MEMORY_SHUTDOWN_THRESHOLD_GB`  | 1.5     | Graceful shutdown above         |
//! | `TLDR_MEMORY_POLL_SECS`              | 10      | RSS sampling interval            |
//! | `TLDR_IDLE_TIMEOUT_SECS`             | 1800    | Idle auto-exit (existing)        |

use std::sync::{Arc, Mutex, OnceLock};

// =============================================================================
// Defaults
// =============================================================================

/// Hard VM-size ceiling in gibibytes when `TLDR_MEMORY_LIMIT_GB` is unset.
pub const DEFAULT_MEMORY_LIMIT_GB: u64 = 4;

/// RSS above this triggers registered cleanup callbacks (in bytes).
pub const DEFAULT_CLEANUP_THRESHOLD_BYTES: u64 = 1024 * 1024 * 1024; // 1 GiB

/// RSS still above this after cleanup triggers graceful shutdown (in bytes).
pub const DEFAULT_SHUTDOWN_THRESHOLD_BYTES: u64 = 1536 * 1024 * 1024; // 1.5 GiB

/// Default RSS sampling interval in seconds.
pub const DEFAULT_POLL_SECS: u64 = 10;

// =============================================================================
// Settings
// =============================================================================

/// Resolved memory-guard settings for the running daemon instance.
#[derive(Debug, Clone, Copy)]
pub struct MemorySettings {
    /// `RLIMIT_AS` ceiling in bytes (0 means "disabled / not applied").
    pub limit_bytes: u64,
    /// Whether the kernel `RLIMIT_AS` call was actually applied.
    pub limit_applied: bool,
    /// RSS threshold that fires cleanup callbacks, bytes.
    pub cleanup_threshold_bytes: u64,
    /// RSS threshold that triggers graceful shutdown, bytes.
    pub shutdown_threshold_bytes: u64,
    /// Polling interval for the RSS watcher, seconds.
    pub poll_secs: u64,
}

impl MemorySettings {
    /// Resolve all knobs from environment variables, falling back to defaults.
    pub fn from_env() -> Self {
        let limit_gb: u64 = env_u64("TLDR_MEMORY_LIMIT_GB", DEFAULT_MEMORY_LIMIT_GB);
        let limit_bytes = limit_gb.saturating_mul(1024 * 1024 * 1024);

        let cleanup_threshold_bytes = env_f64_gb_to_bytes(
            "TLDR_MEMORY_CLEANUP_THRESHOLD_GB",
            DEFAULT_CLEANUP_THRESHOLD_BYTES,
        );
        let shutdown_threshold_bytes = env_f64_gb_to_bytes(
            "TLDR_MEMORY_SHUTDOWN_THRESHOLD_GB",
            DEFAULT_SHUTDOWN_THRESHOLD_BYTES,
        );
        let poll_secs = env_u64("TLDR_MEMORY_POLL_SECS", DEFAULT_POLL_SECS).max(1);

        Self {
            limit_bytes,
            limit_applied: false,
            cleanup_threshold_bytes,
            shutdown_threshold_bytes,
            poll_secs,
        }
    }
}

fn env_u64(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn env_f64_gb_to_bytes(key: &str, default_bytes: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .map(|gb| (gb.max(0.0) * 1024.0 * 1024.0 * 1024.0) as u64)
        .unwrap_or(default_bytes)
}

// =============================================================================
// RLIMIT_AS hard ceiling
// =============================================================================

/// Apply a virtual-memory ceiling via `setrlimit(RLIMIT_AS)`.
///
/// * On Linux/FreeBSD/NetBSD this enforces a hard cap — any allocation that
///   would push the process above `bytes` fails with ENOMEM, usually aborting
///   the allocator.
/// * On macOS `RLIMIT_AS` is silently ignored by the kernel, so we skip the
///   call and rely on the RSS polling loop as the only defense.
/// * `bytes == 0` disables the ceiling.
#[allow(unused_variables)]
pub fn apply_address_space_limit(bytes: u64) -> bool {
    if bytes == 0 {
        return false;
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        match rlimit::setrlimit(rlimit::Resource::AS, bytes, bytes) {
            Ok(()) => return true,
            Err(e) => {
                eprintln!(
                    "tldr-daemon: failed to apply RLIMIT_AS={} bytes: {}",
                    bytes, e
                );
                return false;
            }
        }
    }

    #[allow(unreachable_code)]
    {
        // macOS + Windows: no effective RLIMIT_AS equivalent here.
        false
    }
}

// =============================================================================
// Cleanup-callback registry
// =============================================================================

/// Callback signature for memory-pressure cleanup hooks.
///
/// Callbacks must be `Send + Sync` because the poller thread fires them, and
/// must be fast & non-blocking — they run synchronously in the polling loop.
pub type CleanupCallback = Arc<dyn Fn() + Send + Sync + 'static>;

static CLEANUP_REGISTRY: OnceLock<Mutex<Vec<CleanupCallback>>> = OnceLock::new();

fn registry() -> &'static Mutex<Vec<CleanupCallback>> {
    CLEANUP_REGISTRY.get_or_init(|| Mutex::new(Vec::new()))
}

/// Register a cleanup callback to fire when RSS crosses the cleanup threshold.
///
/// Callbacks are invoked in registration order. Idempotent: the same closure
/// can be registered multiple times, and each registration fires independently.
pub fn register_cleanup_callback(cb: CleanupCallback) {
    if let Ok(mut guard) = registry().lock() {
        guard.push(cb);
    }
}

/// Invoke every registered cleanup callback. Exposed for tests and the
/// background polling loop.
pub fn run_cleanup_callbacks() {
    // Snapshot under the lock so callbacks can themselves re-register
    // without deadlocking.
    let snapshot: Vec<CleanupCallback> = match registry().lock() {
        Ok(guard) => guard.clone(),
        Err(_) => return,
    };
    for cb in snapshot {
        cb();
    }
}

/// Number of registered callbacks — exposed for diagnostics/tests.
pub fn registered_callback_count() -> usize {
    registry().lock().map(|g| g.len()).unwrap_or(0)
}

/// Clear all registered cleanup callbacks. **Test-only**; the production
/// daemon never unregisters.
#[cfg(test)]
pub fn clear_cleanup_callbacks() {
    if let Ok(mut guard) = registry().lock() {
        guard.clear();
    }
}

// =============================================================================
// RSS polling
// =============================================================================

/// Sample the current process's resident set size in bytes.
///
/// Returns 0 if `sysinfo` cannot locate the current PID (should never happen
/// on supported platforms, but we degrade gracefully rather than panic).
pub fn current_rss_bytes() -> u64 {
    use sysinfo::{Pid, ProcessRefreshKind, RefreshKind, System};

    let pid = Pid::from_u32(std::process::id());
    let refresh_kind = ProcessRefreshKind::new().with_memory();
    let mut system = System::new_with_specifics(RefreshKind::new().with_processes(refresh_kind));
    system.refresh_processes_specifics(
        sysinfo::ProcessesToUpdate::Some(&[pid]),
        true,
        refresh_kind,
    );

    system.process(pid).map(|p| p.memory()).unwrap_or(0)
}

/// Decision returned by the poller after a single RSS sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PressureAction {
    /// RSS is within limits; nothing to do.
    Ok,
    /// Cleanup fired and brought RSS back under the shutdown threshold.
    Cleaned,
    /// Cleanup fired but RSS is still above the shutdown threshold — daemon
    /// should exit gracefully so a supervisor can respawn it.
    Shutdown,
}

/// Inspect the current RSS and take the appropriate action. Pure — returns the
/// decision rather than performing the shutdown itself so callers can wire it
/// into their own shutdown pathway.
pub fn evaluate_pressure(settings: &MemorySettings) -> PressureAction {
    let rss = current_rss_bytes();
    if rss <= settings.cleanup_threshold_bytes {
        return PressureAction::Ok;
    }

    let before_mib = rss / (1024 * 1024);
    eprintln!(
        "tldr-daemon: memory pressure cleanup (RSS={} MiB > {} MiB threshold)",
        before_mib,
        settings.cleanup_threshold_bytes / (1024 * 1024)
    );

    run_cleanup_callbacks();

    let after = current_rss_bytes();
    let after_mib = after / (1024 * 1024);
    eprintln!(
        "tldr-daemon: memory pressure cleanup done (RSS: {} MiB -> {} MiB)",
        before_mib, after_mib
    );

    if after > settings.shutdown_threshold_bytes {
        eprintln!(
            "tldr-daemon: RSS={} MiB still above shutdown threshold {} MiB; exiting for supervisor respawn",
            after_mib,
            settings.shutdown_threshold_bytes / (1024 * 1024)
        );
        PressureAction::Shutdown
    } else {
        PressureAction::Cleaned
    }
}

// =============================================================================
// Startup banner
// =============================================================================

/// Emit a single-line banner describing the active memory guard configuration.
/// Called once from daemon startup.
pub fn log_startup_banner(settings: &MemorySettings) {
    let ceiling = if settings.limit_applied {
        format!(
            "{} GiB (RLIMIT_AS applied)",
            settings.limit_bytes / (1024 * 1024 * 1024)
        )
    } else if cfg!(target_os = "macos") {
        "disabled (macOS)".to_string()
    } else {
        "disabled".to_string()
    };

    eprintln!(
        "tldr-daemon: memory guard active — ceiling={}, cleanup>{} MiB, shutdown>{} MiB, poll={}s",
        ceiling,
        settings.cleanup_threshold_bytes / (1024 * 1024),
        settings.shutdown_threshold_bytes / (1024 * 1024),
        settings.poll_secs,
    );
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex as StdMutex;

    /// The cleanup registry is process-global, so any test that registers or
    /// fires callbacks must serialize with every other test that does the
    /// same. `#[test]` cases run in parallel by default inside cargo.
    static REGISTRY_TEST_LOCK: StdMutex<()> = StdMutex::new(());

    #[test]
    fn memory_settings_default() {
        // Unset any test-polluting env vars and re-read defaults.
        for key in [
            "TLDR_MEMORY_LIMIT_GB",
            "TLDR_MEMORY_CLEANUP_THRESHOLD_GB",
            "TLDR_MEMORY_SHUTDOWN_THRESHOLD_GB",
            "TLDR_MEMORY_POLL_SECS",
        ] {
            std::env::remove_var(key);
        }
        let s = MemorySettings::from_env();
        assert_eq!(s.limit_bytes, 4 * 1024 * 1024 * 1024);
        assert_eq!(s.cleanup_threshold_bytes, DEFAULT_CLEANUP_THRESHOLD_BYTES);
        assert_eq!(s.shutdown_threshold_bytes, DEFAULT_SHUTDOWN_THRESHOLD_BYTES);
        assert_eq!(s.poll_secs, DEFAULT_POLL_SECS);
    }

    #[test]
    fn env_f64_gb_parses_decimals() {
        std::env::set_var("TLDR_MEMORY_CLEANUP_THRESHOLD_GB_TEST", "1.5");
        let got = env_f64_gb_to_bytes("TLDR_MEMORY_CLEANUP_THRESHOLD_GB_TEST", 999);
        assert_eq!(got, (1.5 * 1024.0 * 1024.0 * 1024.0) as u64);
        std::env::remove_var("TLDR_MEMORY_CLEANUP_THRESHOLD_GB_TEST");
    }

    #[test]
    fn cleanup_callbacks_fire_in_order() {
        let _guard = REGISTRY_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        clear_cleanup_callbacks();
        let counter = Arc::new(AtomicUsize::new(0));
        let c1 = counter.clone();
        register_cleanup_callback(Arc::new(move || {
            c1.fetch_add(1, Ordering::SeqCst);
        }));
        let c2 = counter.clone();
        register_cleanup_callback(Arc::new(move || {
            c2.fetch_add(10, Ordering::SeqCst);
        }));
        assert_eq!(registered_callback_count(), 2);

        run_cleanup_callbacks();
        assert_eq!(counter.load(Ordering::SeqCst), 11);

        clear_cleanup_callbacks();
    }

    #[test]
    fn current_rss_is_nonzero_in_test_process() {
        // In CI/any real process the RSS must be > 0. Guards against silent
        // sysinfo regressions.
        let rss = current_rss_bytes();
        assert!(rss > 0, "expected positive RSS, got {}", rss);
    }

    #[test]
    fn evaluate_pressure_ok_when_below_threshold() {
        clear_cleanup_callbacks();
        let settings = MemorySettings {
            limit_bytes: 0,
            limit_applied: false,
            // Put the threshold well above any plausible test-binary RSS so
            // we deterministically get Ok.
            cleanup_threshold_bytes: u64::MAX,
            shutdown_threshold_bytes: u64::MAX,
            poll_secs: 10,
        };
        assert_eq!(evaluate_pressure(&settings), PressureAction::Ok);
    }

    #[test]
    fn evaluate_pressure_fires_callbacks_when_above_threshold() {
        let _guard = REGISTRY_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        clear_cleanup_callbacks();
        let fired = Arc::new(AtomicUsize::new(0));
        let f = fired.clone();
        register_cleanup_callback(Arc::new(move || {
            f.fetch_add(1, Ordering::SeqCst);
        }));

        let settings = MemorySettings {
            limit_bytes: 0,
            limit_applied: false,
            cleanup_threshold_bytes: 0,         // force "above threshold"
            shutdown_threshold_bytes: u64::MAX, // but below shutdown
            poll_secs: 10,
        };
        let action = evaluate_pressure(&settings);
        assert_eq!(action, PressureAction::Cleaned);
        assert_eq!(fired.load(Ordering::SeqCst), 1);

        clear_cleanup_callbacks();
    }

    #[test]
    fn evaluate_pressure_returns_shutdown_when_callbacks_insufficient() {
        let _guard = REGISTRY_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        clear_cleanup_callbacks();
        let settings = MemorySettings {
            limit_bytes: 0,
            limit_applied: false,
            cleanup_threshold_bytes: 0,  // every call fires cleanup
            shutdown_threshold_bytes: 0, // and always exceeds shutdown
            poll_secs: 10,
        };
        assert_eq!(evaluate_pressure(&settings), PressureAction::Shutdown);
    }

    #[test]
    fn apply_address_space_limit_zero_is_noop() {
        assert!(!apply_address_space_limit(0));
    }
}

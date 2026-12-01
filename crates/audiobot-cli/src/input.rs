//! Terminal push-to-talk: hold Space to record, release to stop.
//!
//! When the terminal supports the Kitty keyboard protocol, Space key-up ends
//! recording. Repeat-gap inference is used as a backup (and as the primary
//! signal on terminals without key-up, e.g. Terminal.app).
//!
//! macOS "Delay Until Repeat" is often 500ms–1s, so we must not treat the
//! gap before the first auto-repeat as a release.

use anyhow::{Context, Result};
use crossterm::event::{
    self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, KeyboardEnhancementFlags,
    PushKeyboardEnhancementFlags,
};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode, supports_keyboard_enhancement};
use crossterm::{execute, queue};
use std::io::{Write, stdout};
use std::time::{Duration, Instant};

/// Wait this long after the initial Press for the first auto-repeat before
/// deciding the key was only tapped (must exceed macOS delay-until-repeat).
const INITIAL_REPEAT_GRACE: Duration = Duration::from_millis(1200);

/// Once auto-repeat is flowing, end the hold after this quiet period.
const RELEASE_AFTER_REPEAT: Duration = Duration::from_millis(280);

pub enum PttEvent {
    Press,
    Release,
    /// Clear chat conversation history (`r`).
    Reset,
    Quit,
}

pub struct PttInput {
    /// True key-up available (Kitty protocol).
    key_up: bool,
    enhancement_pushed: bool,
    holding: bool,
    /// Saw at least one Repeat (or re-Press) after the initial Press.
    seen_repeat: bool,
    last_space: Option<Instant>,
}

impl PttInput {
    pub fn new() -> Result<Self> {
        enable_raw_mode().context("enable raw mode")?;

        let key_up = supports_keyboard_enhancement().unwrap_or(false);
        let mut enhancement_pushed = false;
        if key_up {
            let mut out = stdout();
            enhancement_pushed = queue!(
                out,
                PushKeyboardEnhancementFlags(
                    KeyboardEnhancementFlags::REPORT_EVENT_TYPES
                        | KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES
                )
            )
            .is_ok()
                && out.flush().is_ok();
        }

        let key_up = key_up && enhancement_pushed;
        if key_up {
            eprintln!("audiobot: Space release via key-up (repeat-gap backup once repeats start)");
        } else {
            eprintln!("audiobot: no key-up reports; hold Space (auto-repeat) to keep recording");
        }

        Ok(Self {
            key_up,
            enhancement_pushed,
            holding: false,
            seen_repeat: false,
            last_space: None,
        })
    }

    /// Block until the next push-to-talk event.
    pub fn next_event(&mut self) -> Result<PttEvent> {
        loop {
            let timeout = Duration::from_millis(50);

            if event::poll(timeout).context("poll keyboard")? {
                match event::read().context("read keyboard")? {
                    Event::Key(key) => {
                        if let Some(ev) = self.handle_key(key) {
                            return Ok(ev);
                        }
                    }
                    Event::Resize(_, _) => {}
                    _ => {}
                }
            }

            if let (Some(limit), Some(last)) = (self.release_timeout(), self.last_space)
                && last.elapsed() >= limit
            {
                return Ok(self.end_hold());
            }
        }
    }

    /// When to infer release from a quiet period (no Space events).
    fn release_timeout(&self) -> Option<Duration> {
        if !self.holding {
            return None;
        }
        // With true key-up, wait for Release until we observe repeats — then
        // also allow repeat-gap in case Release is dropped for Space.
        if self.key_up && !self.seen_repeat {
            return None;
        }
        if self.seen_repeat {
            Some(RELEASE_AFTER_REPEAT)
        } else {
            Some(INITIAL_REPEAT_GRACE)
        }
    }

    fn end_hold(&mut self) -> PttEvent {
        self.holding = false;
        self.seen_repeat = false;
        self.last_space = None;
        PttEvent::Release
    }

    fn handle_key(&mut self, key: KeyEvent) -> Option<PttEvent> {
        if key.modifiers.contains(KeyModifiers::CONTROL)
            && key.code == KeyCode::Char('c')
            && key.kind != KeyEventKind::Release
        {
            return Some(PttEvent::Quit);
        }

        if matches!(key.code, KeyCode::Char('q') | KeyCode::Char('Q'))
            && matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat)
        {
            return Some(PttEvent::Quit);
        }

        if matches!(key.code, KeyCode::Char('r') | KeyCode::Char('R'))
            && matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat)
        {
            return Some(PttEvent::Reset);
        }

        if key.code != KeyCode::Char(' ') {
            return None;
        }

        match key.kind {
            KeyEventKind::Press => {
                self.last_space = Some(Instant::now());
                if !self.holding {
                    self.holding = true;
                    self.seen_repeat = false;
                    Some(PttEvent::Press)
                } else {
                    // Legacy terminals re-send Press instead of Repeat while held.
                    self.seen_repeat = true;
                    None
                }
            }
            KeyEventKind::Repeat => {
                self.last_space = Some(Instant::now());
                if self.holding {
                    self.seen_repeat = true;
                } else {
                    // Held through transcription / missed the initial Press:
                    // treat continued repeats as a new hold.
                    self.holding = true;
                    self.seen_repeat = true;
                    return Some(PttEvent::Press);
                }
                None
            }
            KeyEventKind::Release => {
                if self.holding {
                    Some(self.end_hold())
                } else {
                    None
                }
            }
        }
    }
}

impl Drop for PttInput {
    fn drop(&mut self) {
        let mut out = stdout();
        if self.enhancement_pushed {
            let _ = execute!(out, crossterm::event::PopKeyboardEnhancementFlags);
        }
        let _ = disable_raw_mode();
    }
}

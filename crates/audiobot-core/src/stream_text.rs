//! Split streaming LLM text into speakable sentence/clause chunks for TTS.

/// Minimum buffered characters before a comma/semicolon/colon may end a clause.
const MIN_CLAUSE_CHARS: usize = 48;

/// Accumulates token text deltas and yields speakable chunks as punctuation closes.
#[derive(Debug, Default)]
pub struct SpeakableChunker {
    buf: String,
}

impl SpeakableChunker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Push newly generated text; returns any completed speakable chunks.
    pub fn push(&mut self, delta: &str) -> Vec<String> {
        if delta.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(delta);
        let mut out = Vec::new();
        while let Some(end) = find_chunk_end(&self.buf) {
            let chunk = self.buf[..end].trim().to_string();
            let rest = self.buf[end..].trim_start().to_string();
            self.buf = rest;
            if !chunk.is_empty() {
                out.push(chunk);
            }
        }
        out
    }

    /// Flush any remaining buffered text at end of generation.
    pub fn flush(&mut self) -> Option<String> {
        let chunk = self.buf.trim().to_string();
        self.buf.clear();
        if chunk.is_empty() {
            None
        } else {
            Some(chunk)
        }
    }
}

fn find_chunk_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    if len == 0 {
        return None;
    }

    // Prefer hard sentence boundaries / newlines.
    let mut i = 0;
    while i < len {
        let ch = bytes[i];
        if ch == b'\n' {
            return Some(next_char_boundary(s, i + 1));
        }
        if matches!(ch, b'.' | b'!' | b'?') {
            let end = consume_sentence_end(bytes, i);
            if end == len || bytes[end].is_ascii_whitespace() {
                return Some(end);
            }
        }
        i += 1;
    }

    // Soft clause split once the buffer is long enough for natural speech chunks.
    if s.chars().count() >= MIN_CLAUSE_CHARS {
        let mut last_clause: Option<usize> = None;
        let mut i = 0;
        while i < len {
            let ch = bytes[i];
            if matches!(ch, b',' | b';' | b':') {
                let after = next_char_boundary(s, i + 1);
                if after < len && bytes[after].is_ascii_whitespace() {
                    last_clause = Some(after);
                }
            }
            i += 1;
        }
        if let Some(end) = last_clause {
            return Some(end);
        }
    }

    None
}

fn consume_sentence_end(bytes: &[u8], mut i: usize) -> usize {
    // Swallow runs like "!!?" or "..."
    while i < bytes.len() && matches!(bytes[i], b'.' | b'!' | b'?') {
        i += 1;
    }
    i
}

fn next_char_boundary(s: &str, mut i: usize) -> usize {
    if i >= s.len() {
        return s.len();
    }
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_on_sentence_end() {
        let mut c = SpeakableChunker::new();
        assert!(c.push("Hello there").is_empty());
        let chunks = c.push(". How are you? Fine");
        assert_eq!(chunks, vec!["Hello there.", "How are you?"]);
        assert_eq!(c.flush().as_deref(), Some("Fine"));
    }

    #[test]
    fn splits_long_clause_on_comma() {
        let mut c = SpeakableChunker::new();
        let long = "This is a fairly long clause that should eventually split, and continue";
        let chunks = c.push(long);
        assert_eq!(chunks, vec!["This is a fairly long clause that should eventually split,"]);
        assert_eq!(c.flush().as_deref(), Some("and continue"));
    }

    #[test]
    fn flush_remainder() {
        let mut c = SpeakableChunker::new();
        assert!(c.push("No punctuation yet").is_empty());
        assert_eq!(c.flush().as_deref(), Some("No punctuation yet"));
        assert!(c.flush().is_none());
    }
}

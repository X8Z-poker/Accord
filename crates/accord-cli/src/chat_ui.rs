//! Embedded zero-CDN browser chat UI served at `GET /` by the Gateway.

pub const INDEX_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Accord — Distributed Chat</title>
<style>
:root {
  --bg: #0b0e14;
  --panel: #131822;
  --border: #232c3d;
  --text: #e6edf3;
  --muted: #8b949e;
  --accent: #3b82f6;
  --accent-hover: #2563eb;
  --user-bg: #1e293b;
  --err-bg: #3b1219;
  --err-border: #7f1d1d;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  height: 100vh;
  display: flex;
  flex-direction: column;
  background: var(--bg);
  color: var(--text);
  font: 15px/1.55 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 12px 20px;
  background: var(--panel);
  border-bottom: 1px solid var(--border);
}
.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  font-weight: 600;
  font-size: 16px;
}
.badge {
  font-size: 12px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  padding: 3px 8px;
  border-radius: 999px;
  background: #172554;
  color: #93c5fd;
  border: 1px solid #1e40af;
}
.controls {
  display: flex;
  align-items: center;
  gap: 8px;
}
input[type="password"], input[type="number"] {
  background: var(--bg);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 5px 9px;
  font-size: 13px;
}
button {
  background: var(--accent);
  color: #fff;
  border: none;
  border-radius: 6px;
  padding: 7px 14px;
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
}
button:hover:not(:disabled) { background: var(--accent-hover); }
button:disabled { opacity: 0.55; cursor: not-allowed; }
button.secondary {
  background: transparent;
  border: 1px solid var(--border);
  color: var(--muted);
}
button.secondary:hover:not(:disabled) { color: var(--text); border-color: var(--muted); }
main {
  flex: 1;
  overflow-y: auto;
  padding: 20px;
  display: flex;
  flex-direction: column;
  gap: 14px;
  max-width: 920px;
  width: 100%;
  margin: 0 auto;
}
.msg {
  padding: 12px 16px;
  border-radius: 10px;
  border: 1px solid var(--border);
  background: var(--panel);
  white-space: pre-wrap;
  word-break: break-word;
}
.msg.user {
  align-self: flex-end;
  background: var(--user-bg);
  max-width: 82%;
}
.msg.assistant { align-self: stretch; }
.msg.error {
  background: var(--err-bg);
  border-color: var(--err-border);
  color: #fca5a5;
}
.meta {
  font-size: 12px;
  color: var(--muted);
  margin-top: 6px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
footer {
  background: var(--panel);
  border-top: 1px solid var(--border);
  padding: 14px 20px;
}
.composer {
  max-width: 920px;
  margin: 0 auto;
  display: flex;
  gap: 10px;
}
textarea {
  flex: 1;
  resize: none;
  min-height: 46px;
  max-height: 180px;
  background: var(--bg);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px 12px;
  font: inherit;
}
textarea:focus { outline: 1px solid var(--accent); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>Accord</span>
    <span id="modelBadge" class="badge">connecting...</span>
  </div>
  <div class="controls">
    <input id="apiKey" type="password" placeholder="Bearer token (optional)" autocomplete="off" style="width:170px">
    <button id="clearBtn" class="secondary" type="button">New Chat</button>
  </div>
</header>
<main id="chatLog"></main>
<footer>
  <form id="chatForm" class="composer">
    <textarea id="promptInput" rows="2" placeholder="Send a message... (Enter to send, Shift+Enter for newline)" autofocus></textarea>
    <button id="sendBtn" type="submit">Send</button>
  </form>
</footer>
<script>
(() => {
  const log = document.getElementById('chatLog');
  const form = document.getElementById('chatForm');
  const input = document.getElementById('promptInput');
  const sendBtn = document.getElementById('sendBtn');
  const clearBtn = document.getElementById('clearBtn');
  const badge = document.getElementById('modelBadge');
  const keyInput = document.getElementById('apiKey');

  let history = [];
  let activeController = null;
  let currentModel = 'accord';

  function authHeaders() {
    const h = { 'Content-Type': 'application/json' };
    const k = keyInput.value.trim();
    if (k) h['Authorization'] = 'Bearer ' + k;
    return h;
  }

  async function refreshModel() {
    try {
      const r = await fetch('/v1/models', { headers: authHeaders() });
      if (!r.ok) { badge.textContent = r.status === 401 ? 'auth required' : 'ready'; return; }
      const j = await r.json();
      if (j.data && j.data[0] && j.data[0].id) {
        currentModel = j.data[0].id;
        badge.textContent = currentModel;
      }
    } catch (_) { badge.textContent = 'offline'; }
  }

  function addBubble(role, text) {
    const div = document.createElement('div');
    div.className = 'msg ' + role;
    const body = document.createElement('div');
    body.textContent = text;
    div.appendChild(body);
    const meta = document.createElement('div');
    meta.className = 'meta';
    div.appendChild(meta);
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
    return { div, body, meta };
  }

  clearBtn.addEventListener('click', () => {
    if (activeController) activeController.abort();
    history = [];
    log.innerHTML = '';
  });

  keyInput.addEventListener('change', refreshModel);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      form.requestSubmit();
    }
  });

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const content = input.value.trim();
    if (!content || activeController) return;
    input.value = '';
    history.push({ role: 'user', content });
    addBubble('user', content);

    const bot = addBubble('assistant', '');
    sendBtn.disabled = true;
    activeController = new AbortController();
    const t0 = performance.now();
    let chunks = 0;
    let firstTokenMs = null;
    let fullText = '';
    let sawDone = false;

    try {
      const resp = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: authHeaders(),
        body: JSON.stringify({ model: currentModel, messages: history, stream: true, stream_options: { include_usage: true } }),
        signal: activeController.signal
      });
      if (!resp.ok) {
        const errTxt = await resp.text();
        throw new Error('HTTP ' + resp.status + ': ' + errTxt);
      }
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      const processEvent = (rawEvent) => {
        for (const line of rawEvent.split('\n')) {
          const clean = line.replace(/\r$/, '');
          if (!clean.startsWith('data: ')) continue;
          const data = clean.slice(6).trim();
          if (data === '[DONE]') { sawDone = true; continue; }
          const parsed = JSON.parse(data);
          if (parsed.error) throw new Error(parsed.error.message || 'stream error');
          const delta = parsed.choices && parsed.choices[0] && parsed.choices[0].delta;
          if (delta && delta.content) {
            if (firstTokenMs === null) firstTokenMs = performance.now() - t0;
            chunks += 1;
            fullText += delta.content;
            bot.body.textContent = fullText;
            const elapsedSec = Math.max((performance.now() - t0 - (firstTokenMs || 0)) / 1000, 0.001);
            const rate = chunks > 1 ? ((chunks - 1) / elapsedSec).toFixed(1) + ' tok/s' : 'streaming...';
            bot.meta.textContent = 'TTFT ' + Math.round(firstTokenMs) + ' ms · ' + chunks + ' chunks · ' + rate;
            log.scrollTop = log.scrollHeight;
          }
          if (parsed.usage && typeof parsed.usage.completion_tokens === 'number') {
            const tokCount = parsed.usage.completion_tokens;
            const nowMs = performance.now() - t0;
            const ttftMs = firstTokenMs === null ? nowMs : firstTokenMs;
            const decodeSec = Math.max((nowMs - ttftMs) / 1000, 0.001);
            const rate = tokCount > 1
              ? ((tokCount - 1) / decodeSec).toFixed(1) + ' tok/s'
              : (tokCount === 1 ? (1 / Math.max(nowMs / 1000, 0.001)).toFixed(1) + ' tok/s' : '0.0 tok/s');
            bot.meta.textContent = 'TTFT ' + Math.round(ttftMs) + ' ms · ' + tokCount + ' tokens · ' + rate;
          }
        }
      };
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf('\n\n')) !== -1) {
          const rawEvent = buf.slice(0, idx);
          buf = buf.slice(idx + 2);
          processEvent(rawEvent);
        }
      }
      buf += dec.decode();
      if (buf.trim()) processEvent(buf);
      if (!sawDone) throw new Error('Stream ended before completion ([DONE] not received)');
      history.push({ role: 'assistant', content: fullText });
    } catch (err) {
      bot.div.className = 'msg error';
      bot.body.textContent = String(err.message || err);
      history.pop();
    } finally {
      activeController = null;
      sendBtn.disabled = false;
      input.focus();
    }
  });

  refreshModel();
})();
</script>
</body>
</html>
"#;

#[cfg(test)]
mod tests {
    use super::INDEX_HTML;

    #[test]
    fn chat_ui_requires_done_before_committing_history_and_uses_usage_completion_tokens() {
        let saw_done_decl = INDEX_HTML
            .find("let sawDone = false;")
            .expect("chat UI must track sawDone");
        let saw_done_set = INDEX_HTML
            .find("if (data === '[DONE]') { sawDone = true; continue; }")
            .expect("chat UI must mark sawDone on [DONE]");
        let saw_done_guard = INDEX_HTML
            .find("if (!sawDone) throw new Error('Stream ended before completion ([DONE] not received)');")
            .expect("chat UI must reject streams ending without [DONE]");
        let history_push = INDEX_HTML
            .find("history.push({ role: 'assistant', content: fullText });")
            .expect("chat UI must push completed assistant reply to history");

        assert!(saw_done_decl < saw_done_set);
        assert!(saw_done_set < saw_done_guard);
        assert!(
            saw_done_guard < history_push,
            "sawDone guard must run before committing assistant reply to history"
        );
        assert!(
            INDEX_HTML.contains("stream_options: { include_usage: true }"),
            "chat UI must explicitly request stream_options.include_usage: true"
        );
        assert!(
            INDEX_HTML.contains("parsed.usage && typeof parsed.usage.completion_tokens === 'number'"),
            "chat UI must read parsed.usage.completion_tokens for final token stats"
        );
        assert!(
            INDEX_HTML.contains("bot.meta.textContent = 'TTFT ' + Math.round(ttftMs) + ' ms · ' + tokCount + ' tokens · ' + rate;"),
            "chat UI must update final metadata with true completion_tokens and tok/s"
        );
    }
}

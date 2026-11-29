(function() {
  const MAX_TERMINAL_CHARS = 120000;
  const MAX_HISTORY = 30;

  let ws = null;
  let connected = false;
  let running = false;
  let commandCatalog = {};
  let reconnectTimer = null;
  let commandWsPort = 8766;  // Default fallback

  const outputEl = document.getElementById('terminal-output');
  const inputEl = document.getElementById('command-input');
  const runBtn = document.getElementById('run-btn');
  const clearBtn = document.getElementById('clear-btn');
  const statusEl = document.getElementById('command-status');
  const serverStatusEl = document.getElementById('server-status');
  const backendPill = document.getElementById('backend-pill');
  const runPill = document.getElementById('run-pill');
  const commandListEl = document.getElementById('command-list');
  const historyListEl = document.getElementById('history-list');

  // Vision preview elements
  const liveFeed = document.getElementById('live-feed');
  const personCountBadge = document.getElementById('person-count');
  let currentVideoUrl = null; // For revoking previous object URLs

  document.addEventListener('DOMContentLoaded', () => {
    updateClock();
    setInterval(updateClock, 1000);
    bindEvents();
    loadServerConfig().then(() => connectCommandServer());
    appendOutput('[SYS] DroneGuard Command Center ready.\n');
    appendOutput('[SYS] Start server.py, then enter a whitelisted command ID such as 1.\n\n');
  });

  function updateClock() {
    const clock = document.getElementById('hdr-clock');
    if (clock) clock.textContent = new Date().toTimeString().slice(0, 8) + ' UTC+5:30';
  }

  function loadServerConfig() {
    return fetch('server_config.json')
      .then(res => res.json())
      .then(config => {
        commandWsPort = config.command_ws_port || 8766;
        appendOutput(`[SYS] Loaded config - Command port: ${commandWsPort}\n`);
      })
      .catch(err => {
        appendOutput(`[SYS] Config file not found, using default port ${commandWsPort}\n`);
      });
  }

  function bindEvents() {
    runBtn.addEventListener('click', runCommand);
    clearBtn.addEventListener('click', () => {
      outputEl.textContent = '';
      appendOutput('[SYS] Terminal cleared.\n');
    });
    inputEl.addEventListener('keydown', event => {
      if (event.key === 'Enter') runCommand();
    });
  }

  function setConnected(isConnected, text) {
    connected = isConnected;
    serverStatusEl.textContent = text;
    serverStatusEl.className = 'ws-indicator ' + (isConnected ? 'live' : text === 'CONNECTING' ? 'sim' : 'err');
    setPill(backendPill, text, isConnected);
    runBtn.disabled = !isConnected || running;
    statusEl.textContent = isConnected ? 'READY' : text;
    statusEl.className = 'status-value ' + (isConnected ? 'ok' : 'err');
    setPill(runPill, text, isConnected);
  }

  function setPill(el, text, cls) {
    el.className = 'pill ' + (cls || '');
    const label = el.querySelector('.pill-text');
    if (label) label.textContent = text;
  }

  function appendOutput(text) {
    outputEl.textContent += text;
    if (outputEl.textContent.length > MAX_TERMINAL_CHARS) {
      outputEl.textContent = outputEl.textContent.slice(-MAX_TERMINAL_CHARS);
    }
    outputEl.scrollTop = outputEl.scrollHeight;
  }

  function runCommand() {
    const command = inputEl.value.trim();
    if (!command || running || !connected) return;

    appendOutput(`\n> ${command}\n`);
    addHistory(command, 'SENT');
    setRunState(true, `RUNNING ${command}`);
    send({ type: 'run', command });
  }

  function handleServerMessage(message) {
    if (message.type === 'catalog') {
      commandCatalog = message.commands || {};
      renderCommandCatalog();
      return;
    }

    if (message.type === 'status') {
      appendOutput(`[SYS] ${message.message}\n`);
      if (message.state === 'running') setRunState(true, message.message);
      if (message.state === 'idle') setRunState(false, message.message || 'IDLE');
      return;
    }

    if (message.type === 'output') {
      appendOutput(message.data || '');
      return;
    }

    if (message.type === 'error') {
      appendOutput(`[ERR] ${message.message}\n`);
      setRunState(false, 'ERROR');
      addHistory(inputEl.value.trim(), 'ERROR');
      return;
    }

    if (message.type === 'complete') {
      const label = `EXIT ${message.returncode}`;
      appendOutput(`\n[SYS] Command complete: ${label}\n`);
      setRunState(false, label);
      addHistory(inputEl.value.trim(), label);
      return;
    }

    // ----> NEW: Vision feed handling <----
    if (message.type === 'vision_frame') {
      // Revoke previous object URL if exists
      if (currentVideoUrl) {
        URL.revokeObjectURL(currentVideoUrl);
      }
      const binary = atob(message.data);
      const buffer = Uint8Array.from(binary, c => c.charCodeAt(0));
      const blob = new Blob([buffer], {type: 'image/jpeg'});
      currentVideoUrl = URL.createObjectURL(blob);
      const video = document.getElementById('live-feed');
      if (video) {
        video.src = currentVideoUrl;
        video.style.display = 'block';
      }
      // Show count badge when video is available
      const badgeContainer = document.querySelector('.person-count-badge');
      if (badgeContainer) badgeContainer.style.display = 'inline-block';
    } else if (message.type === 'person_count_update') {
      const count = message.data;
      const badge = document.getElementById('person-count');
      if (badge) badge.textContent = count;
    } else if (message.type === 'vision_error') {
      // Camera not available - show friendly message
      const video = document.getElementById('live-feed');
      if (video) {
        video.style.display = 'none';
        // Show error message in the vision preview area
        const visionPreview = document.querySelector('.vision-preview');
        if (visionPreview) {
          let errorEl = document.getElementById('vision-error');
          if (!errorEl) {
            errorEl = document.createElement('div');
            errorEl.id = 'vision-error';
            errorEl.style.cssText = 'color: var(--amber); text-align: center; padding: 20px;';
            visionPreview.appendChild(errorEl);
          }
          errorEl.innerHTML = `
            <div style="font-size: 2rem;">📷</div>
            <div style="margin-top: 10px; font-weight: 600;">Camera Unavailable</div>
            <div style="margin-top: 5px; font-size: 0.8rem; color: var(--text-dim);">
              ${message.data || 'No camera detected or permission denied'}
            </div>
          `;
        }
      }
      // Hide count badge
      const badgeContainer = document.querySelector('.person-count-badge');
      if (badgeContainer) badgeContainer.style.display = 'none';
    }
    // ----> END NEW HANDLING <----
  }

  function addHistory(command, result) {
    if (!command) return;
    const item = document.createElement('li');
    item.textContent = `${new Date().toTimeString().slice(0, 8)}  ID ${command}  ${result}`;
    historyListEl.prepend(item);
    while (historyListEl.children.length > MAX_HISTORY) {
      historyListEl.removeChild(historyListEl.lastChild);
    }
  }

  function send(payload) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return false;
    ws.send(JSON.stringify(payload));
    return true;
  }

  async function stream_command_output(ws, stream) {
    while (true) {
      const chunk = await stream.read();
      if (!chunk) break;
      await ws.send(JSON.stringify({type: 'output', data: chunk}));
    }
  }

  function renderCommandCatalog() {
    const entries = Object.entries(commandCatalog);
    if (!entries.length) {
      commandListEl.innerHTML = '<div class="command-item"><strong>--</strong><span>No commands advertised.</span></div>';
      return;
    }
    commandListEl.innerHTML = entries
      .map(([id, script]) => `<div class="command-item"><strong>${escapeHtml(id)}</strong><span>${escapeHtml(script)}</span></div>`)
      .join('');
  }

  function addHistory(command, result) {
    if (!command) return;
    const item = document.createElement('li');
    item.textContent = `${new Date().toTimeString().slice(0, 8)}  ID ${command}  ${result}`;
    historyListEl.prepend(item);
    while (historyListEl.children.length > MAX_HISTORY) {
      historyListEl.removeChild(historyListEl.lastChild);
    }
  }

  function escapeHtml(value) {
    return String(value).replace(/&&/g, '&amp;')
      .replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  function setRunState(isRunning, text) {
    running = isRunning;
    runBtn.disabled = !connected || running;
    inputEl.disabled = running;
    statusEl.textContent = text;
    statusEl.className = 'status-value ' + (isRunning ? 'warn' : text.startsWith('EXIT 0') || text === 'IDLE' ? 'ok' : '');
    setPill(runPill, text, isRunning);
  }

  function setPill(el, text, cls) {
    el.className = 'pill ' + (cls || '');
    const label = el.querySelector('.pill-text');
    if (label) label.textContent = text;
  }

  // Vision feed handling remains in handleServerMessage via the additions above
})();
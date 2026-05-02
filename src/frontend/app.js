/* ─────────────────────────────────────────────────────────
   DocRAG — Frontend Application Logic
   ───────────────────────────────────────────────────────── */

const API = '';   // same origin — FastAPI serves this page

// ── State ─────────────────────────────────────────────────
const state = {
  conversationHistory: [],
  processingDocs: {},    // { doc_id: intervalId }
};

// ── DOM refs ───────────────────────────────────────────────
const $  = id => document.getElementById(id);
const uploadZone    = $('uploadZone');
const fileInput     = $('fileInput');
const uploadQueue   = $('uploadQueue');
const docList       = $('docList');
const chatArea      = $('chatArea');
const messages      = $('messages');
const welcome       = $('welcome');
const queryInput    = $('queryInput');
const sendBtn       = $('sendBtn');
const charCount     = $('charCount');
const clearChatBtn  = $('clearChatBtn');
const refreshDocsBtn= $('refreshDocsBtn');
const statusDot     = $('statusDot');
const statusText    = $('statusText');
const sidebar       = $('sidebar');
const sidebarToggle = $('sidebarToggle');
const mobileMenuBtn = $('mobileMenuBtn');
const toastContainer= $('toastContainer');

// ── Toast notifications ────────────────────────────────────
function toast(msg, type = 'info', duration = 3500) {
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  const icons = { success: '✓', error: '✕', info: 'ℹ' };
  el.innerHTML = `<span style="font-weight:700;color:var(--text)">${icons[type]}</span>${msg}`;
  toastContainer.appendChild(el);
  setTimeout(() => { el.style.opacity='0'; el.style.transform='translateY(12px)';
    el.style.transition='.2s ease'; setTimeout(()=>el.remove(),220); }, duration);
}

// ── Health check ───────────────────────────────────────────
async function checkHealth() {
  try {
    const r = await fetch(`${API}/health`);
    if (r.ok) {
      statusDot.className = 'status-dot online';
      statusText.textContent = 'Backend online';
    } else throw new Error();
  } catch {
    statusDot.className = 'status-dot offline';
    statusText.textContent = 'Backend offline';
  }
}

// ── File icon helper ───────────────────────────────────────
function fileIcon(name) {
  const ext = (name || '').split('.').pop().toLowerCase();
  const icons = { pdf:'📄', docx:'📝', doc:'📝', png:'🖼️', jpg:'🖼️', jpeg:'🖼️' };
  return icons[ext] || '📁';
}

// ── Format file size ───────────────────────────────────────
function fmtSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024**2) return `${(bytes/1024).toFixed(1)} KB`;
  return `${(bytes/1024**2).toFixed(1)} MB`;
}

// ── Load documents from API ────────────────────────────────
async function loadDocuments() {
  try {
    const r = await fetch(`${API}/api/v1/documents`);
    if (!r.ok) return;
    const data = await r.json();
    renderDocList(data.documents || []);
  } catch { /* silent */ }
}

function renderDocList(docs) {
  if (!docs.length) {
    docList.innerHTML = `
      <div class="doc-empty">
        <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" opacity="0.3">
          <path d="M13 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/>
          <polyline points="13 2 13 9 20 9"/>
        </svg>
        <span>No documents yet</span>
      </div>`;
    return;
  }
  docList.innerHTML = docs.map(doc => {
    const status = doc.status || 'Ready';
    const badgeClass = status === 'Ready' ? 'ready' : status.toLowerCase().includes('error') ? 'error' : 'processing';
    const badgeDot = badgeClass === 'processing'
      ? `<span style="display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--yellow);animation:bounce 1s infinite;"></span>`
      : '';
    return `
      <div class="doc-item" data-id="${doc.doc_id}">
        <div class="doc-icon">${fileIcon(doc.filename)}</div>
        <div class="doc-info">
          <div class="doc-name" title="${doc.filename}">${doc.filename}</div>
          <div class="doc-badge ${badgeClass}">${badgeDot}${status}</div>
        </div>
        <button class="doc-delete" data-id="${doc.doc_id}" title="Delete document">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polyline points="3 6 5 6 21 6"/>
            <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/>
          </svg>
        </button>
      </div>`;
  }).join('');

  // attach delete handlers
  docList.querySelectorAll('.doc-delete').forEach(btn => {
    btn.addEventListener('click', e => {
      e.stopPropagation();
      deleteDocument(btn.dataset.id);
    });
  });

  // poll in-progress docs
  docs.forEach(doc => {
    if (doc.status && doc.status !== 'Ready' && !state.processingDocs[doc.doc_id]) {
      state.processingDocs[doc.doc_id] = setInterval(() => pollDocStatus(doc.doc_id), 2500);
    }
  });
}

async function deleteDocument(docId) {
  if (!confirm('Delete this document and all its chunks from the database?')) return;
  try {
    const r = await fetch(`${API}/api/v1/documents/${docId}`, { method: 'DELETE' });
    if (r.ok) { toast('Document deleted', 'success'); loadDocuments(); }
    else toast('Failed to delete document', 'error');
  } catch { toast('Network error', 'error'); }
}

// ── Upload files ───────────────────────────────────────────
async function uploadFile(file) {
  // Add to queue UI
  const queueId = `q_${Date.now()}_${Math.random().toString(36).slice(2)}`;
  uploadQueue.classList.remove('hidden');
  uploadQueue.insertAdjacentHTML('afterbegin', `
    <div class="queue-item" id="${queueId}">
      <div class="queue-item-name">${file.name} <span style="color:var(--text-3);font-weight:400">(${fmtSize(file.size)})</span></div>
      <div class="queue-item-status">
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" style="animation:spin 1s linear infinite">
          <line x1="12" y1="2" x2="12" y2="6"/><line x1="12" y1="18" x2="12" y2="22"/>
          <line x1="4.93" y1="4.93" x2="7.76" y2="7.76"/><line x1="16.24" y1="16.24" x2="19.07" y2="19.07"/>
          <line x1="2" y1="12" x2="6" y2="12"/><line x1="18" y1="12" x2="22" y2="12"/>
          <line x1="4.93" y1="19.07" x2="7.76" y2="16.24"/><line x1="16.24" y1="7.76" x2="19.07" y2="4.93"/>
        </svg>
        Uploading…
      </div>
      <div class="queue-progress"><div class="queue-progress-bar" id="${queueId}_bar" style="width:30%"></div></div>
    </div>`);
  injectSpinKeyframe();

  const formData = new FormData();
  formData.append('file', file);

  try {
    const bar = $(`${queueId}_bar`);
    if (bar) bar.style.width = '60%';

    const r = await fetch(`${API}/api/v1/upload`, { method: 'POST', body: formData });

    // Safely parse response — backend may return plain text on 500
    let data;
    const responseText = await r.text();
    try { data = JSON.parse(responseText); } catch { data = { detail: responseText }; }

    if (!r.ok) throw new Error(data.detail || `Upload failed (HTTP ${r.status})`);

    if (bar) bar.style.width = '80%';
    const item = $(queueId);
    if (item) {
      item.querySelector('.queue-item-status').innerHTML = `<span style="color:var(--yellow)">⏳ Processing… (${data.doc_id})</span>`;
    }

    toast(`"${file.name}" uploaded — processing in background`, 'success');
    // Poll status
    state.processingDocs[data.doc_id] = setInterval(() => pollDocStatus(data.doc_id, queueId), 2000);
    loadDocuments();

  } catch (err) {
    const item = $(queueId);
    if (item) item.querySelector('.queue-item-status').innerHTML = `<span style="color:var(--red)">✕ ${err.message}</span>`;
    toast(`Upload failed: ${err.message}`, 'error');
  }
}

async function pollDocStatus(docId, queueId = null) {
  try {
    const r = await fetch(`${API}/api/v1/status/${docId}`);
    const data = await r.json();
    const status = data.status || '';

    if (status === 'Ready') {
      clearInterval(state.processingDocs[docId]);
      delete state.processingDocs[docId];
      if (queueId) {
        const bar = $(`${queueId}_bar`);
        if (bar) bar.style.width = '100%';
        setTimeout(() => { const item = $(queueId); if (item) item.remove(); checkQueueEmpty(); }, 1200);
      }
      toast(`Document ready to query!`, 'success');
      loadDocuments();
    } else if (queueId) {
      const item = $(queueId);
      if (item) item.querySelector('.queue-item-status').innerHTML = `<span style="color:var(--yellow)">⏳ ${status}</span>`;
    }
  } catch { /* silent */ }
}

function checkQueueEmpty() {
  if (!uploadQueue.querySelector('.queue-item')) uploadQueue.classList.add('hidden');
}

// ── Chat / Search ──────────────────────────────────────────
async function sendQuery(queryText) {
  if (!queryText.trim()) return;
  if (sendBtn.disabled) return;

  const query = queryText.trim();
  queryInput.value = '';
  autoResize();
  updateCharCount();
  sendBtn.disabled = true;

  // Hide welcome
  welcome.style.display = 'none';

  // User message
  appendMessage('user', query);

  // Add to conversation history
  state.conversationHistory.push({ role: 'user', content: query });

  // Typing indicator
  const typingId = appendTyping();

  try {
    const r = await fetch(`${API}/api/v1/search`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query,
        top_k: 5,
        conversation_history: state.conversationHistory.slice(-8),  // last 4 turns
      }),
    });

    removeTyping(typingId);

    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${r.status}`);
    }

    const data = await r.json();
    const answer = data.generated_answer || 'No answer generated.';
    const sources = data.source_files || [];

    appendMessage('ai', answer, sources);
    state.conversationHistory.push({ role: 'assistant', content: answer });

  } catch (err) {
    removeTyping(typingId);
    appendMessage('ai', `**Error:** ${err.message}`, []);
    toast(`Query failed: ${err.message}`, 'error');
  } finally {
    sendBtn.disabled = false;
    queryInput.focus();
    scrollToBottom();
  }
}

// ── Message rendering ──────────────────────────────────────
function appendMessage(role, text, sources = []) {
  const isUser = role === 'user';
  const avatarLabel = isUser ? 'You' : 'AI';
  const avatarChar = isUser ? 'U' : '✦';
  const roleLabel = isUser ? 'You' : 'DocRAG';

  const sourcesHTML = sources.length
    ? `<div class="msg-sources">${sources.map(s => `
        <span class="source-chip">
          <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M13 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/>
            <polyline points="13 2 13 9 20 9"/>
          </svg>${escapeHtml(s)}</span>`).join('')}</div>`
    : '';

  const msgEl = document.createElement('div');
  msgEl.className = `msg ${role}`;
  msgEl.innerHTML = `
    <div class="msg-avatar" title="${avatarLabel}">${avatarChar}</div>
    <div class="msg-body">
      <div class="msg-role">${roleLabel}</div>
      <div class="msg-content">${formatText(text)}</div>
      ${sourcesHTML}
    </div>`;
  messages.appendChild(msgEl);
  scrollToBottom();
  return msgEl;
}

function appendTyping() {
  const id = `typing_${Date.now()}`;
  const el = document.createElement('div');
  el.className = 'msg ai';
  el.id = id;
  el.innerHTML = `
    <div class="msg-avatar">✦</div>
    <div class="msg-body">
      <div class="msg-role">DocRAG</div>
      <div class="msg-content"><div class="typing-dots"><span></span><span></span><span></span></div></div>
    </div>`;
  messages.appendChild(el);
  scrollToBottom();
  return id;
}

function removeTyping(id) {
  const el = $(id);
  if (el) el.remove();
}

// ── Text formatting (simple markdown-like) ─────────────────
function formatText(text) {
  let html = escapeHtml(text);
  // Bold
  html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  // Inline code
  html = html.replace(/`([^`]+)`/g, '<code>$1</code>');
  // Blockquote
  html = html.replace(/^&gt; (.+)$/gm, '<blockquote>$1</blockquote>');
  // Unordered lists
  html = html.replace(/^[\*\-] (.+)$/gm, '<li>$1</li>');
  html = html.replace(/(<li>.*<\/li>)/s, '<ul>$1</ul>');
  // Ordered lists
  html = html.replace(/^\d+\. (.+)$/gm, '<li>$1</li>');
  // Paragraphs — split on double newlines
  const paras = html.split(/\n{2,}/);
  html = paras.map(p => {
    p = p.trim().replace(/\n/g, '<br>');
    if (!p) return '';
    if (p.startsWith('<ul>') || p.startsWith('<ol>') || p.startsWith('<blockquote>')) return p;
    return `<p>${p}</p>`;
  }).filter(Boolean).join('');
  return html;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
    .replace(/"/g,'&quot;').replace(/'/g,'&#39;');
}

function scrollToBottom() {
  requestAnimationFrame(() => { chatArea.scrollTop = chatArea.scrollHeight; });
}

// ── Textarea auto-resize ───────────────────────────────────
function autoResize() {
  queryInput.style.height = 'auto';
  queryInput.style.height = Math.min(queryInput.scrollHeight, 200) + 'px';
}

function updateCharCount() {
  const len = queryInput.value.length;
  charCount.textContent = `${len} / 2000`;
  charCount.style.color = len > 1800 ? 'var(--yellow)' : 'var(--text-3)';
}

// ── Spin keyframe (injected once) ──────────────────────────
function injectSpinKeyframe() {
  if (document.getElementById('spin-kf')) return;
  const s = document.createElement('style');
  s.id = 'spin-kf';
  s.textContent = '@keyframes spin { to { transform: rotate(360deg); } }';
  document.head.appendChild(s);
}

// ── Event listeners ────────────────────────────────────────

// Upload zone
uploadZone.addEventListener('click', () => fileInput.click());
uploadZone.addEventListener('dragover', e => { e.preventDefault(); uploadZone.classList.add('drag-over'); });
uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
uploadZone.addEventListener('drop', e => {
  e.preventDefault();
  uploadZone.classList.remove('drag-over');
  [...e.dataTransfer.files].forEach(uploadFile);
});
fileInput.addEventListener('change', () => {
  [...fileInput.files].forEach(uploadFile);
  fileInput.value = '';
});

// Send
sendBtn.addEventListener('click', () => sendQuery(queryInput.value));
queryInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendQuery(queryInput.value); }
});
queryInput.addEventListener('input', () => { autoResize(); updateCharCount(); });

// Chips
document.querySelectorAll('.chip').forEach(chip => {
  chip.addEventListener('click', () => {
    queryInput.value = chip.dataset.query;
    autoResize(); updateCharCount();
    sendQuery(queryInput.value);
  });
});

// Clear chat
clearChatBtn.addEventListener('click', () => {
  if (!state.conversationHistory.length) return;
  if (!confirm('Clear the conversation?')) return;
  messages.innerHTML = '';
  state.conversationHistory = [];
  welcome.style.display = 'flex';
  toast('Conversation cleared', 'info');
});

// Refresh docs
refreshDocsBtn.addEventListener('click', () => { loadDocuments(); toast('Refreshed', 'info', 1500); });

// Sidebar toggle
sidebarToggle.addEventListener('click', () => sidebar.classList.toggle('collapsed'));
mobileMenuBtn.addEventListener('click', () => sidebar.classList.toggle('mobile-open'));

// ── Init ───────────────────────────────────────────────────
checkHealth();
loadDocuments();
setInterval(checkHealth, 30_000);
setInterval(loadDocuments, 15_000);

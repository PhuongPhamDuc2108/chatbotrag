const API_URL = 'http://127.0.0.1:5000/api';

document.addEventListener('DOMContentLoaded', () => {
    fetchHistory();
    const fileInput = document.getElementById('pdfFile');
    if(fileInput) {
        fileInput.addEventListener('change', function() {
            if(this.files[0]) document.getElementById('fileName').innerText = this.files[0].name;
        });
    }
});

async function sendMessage() {
    const input = document.getElementById('queryInput');
    const query = input.value.trim();
    if (!query) return;

    addMessage(query, 'user');
    input.value = '';
    
    updateStatus("AI đang phân tích...", true);
    const refContent = document.getElementById('refContent');
    if(refContent) refContent.innerHTML = '<div class="empty-ref" style="text-align:center; padding:20px; color:#94a3b8"><i class="fa-solid fa-spinner fa-spin"></i> Đang tìm kiếm...</div>';

    try {
        const res = await fetch(`${API_URL}/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query })
        });
        
        if (!res.ok) throw new Error("API Error");
        const data = await res.json();
        
        addMessage(data.answer, 'bot', data.images);
        renderReferences(data.debug);
        updateStatus("Sẵn sàng");
    } catch (err) {
        console.error(err);
        addMessage("⚠️ Lỗi kết nối server.", 'bot');
        updateStatus("Lỗi kết nối");
        if(refContent) refContent.innerHTML = '<div class="empty-ref" style="text-align:center; padding:20px; color:#ef4444">Lỗi.</div>';
    }
}

function addMessage(text, sender, images = []) {
    const container = document.getElementById('chatBox'); // ID chính xác
    if (!container) return;

    const div = document.createElement('div');
    div.classList.add('msg', sender);
    
    const htmlContent = sender === 'bot' ? marked.parse(text) : `<p>${text}</p>`;
    
    let imgHtml = '';
    if (images && images.length > 0) {
        imgHtml = `<div class="img-grid">
            ${images.map(img => `
                <div class="img-card" onclick="openModal('${API_URL}${img.url.replace('/api', '')}', '${img.caption}')">
                    <img src="${API_URL}${img.url.replace('/api', '')}" 
                         loading="lazy"
                         onerror="this.onerror=null;this.src='https://placehold.co/130x90?text=Lỗi+Ảnh';">
                    <span>${img.caption}</span>
                </div>
            `).join('')}
        </div>`;
    }

    div.innerHTML = `
        <div class="avatar"><i class="fa-solid ${sender === 'bot' ? 'fa-robot' : 'fa-user'}"></i></div>
        <div class="bubble">
            ${htmlContent}
            ${imgHtml}
        </div>
    `;
    container.appendChild(div);
    container.scrollTop = container.scrollHeight;
}

function renderReferences(debugData) {
    const container = document.getElementById('refContent');
    if(!container) return;
    container.innerHTML = '';
    
    if (!debugData || debugData.length === 0) {
        container.innerHTML = '<div class="empty-ref" style="text-align:center; padding:20px; color:#94a3b8">Không tìm thấy thông tin liên quan.</div>';
        return;
    }

    debugData.forEach((item, index) => {
        const percent = Math.min(Math.round(item.score * 100), 100);
        const div = document.createElement('div');
        div.className = 'ref-item';
        div.innerHTML = `
            <div class="ref-top">
                <span style="font-weight:700; color:#1e293b">#${index + 1} ${item.heading}</span>
                <span class="ref-score">${(item.score * 100).toFixed(1)}%</span>
            </div>
            <div class="ref-text">"${item.content}"</div>
            <div style="height:4px; background:#f1f5f9; border-radius:2px; margin-top:8px;">
                <div style="width:${percent}%; height:100%; background:linear-gradient(90deg, #3b82f6, #06b6d4); border-radius:2px;"></div>
            </div>
            <div style="margin-top:6px; font-size:11px; color:#64748b;">
                Trang: ${item.page} • Nguồn: ${item.source}
            </div>
        `;
        container.appendChild(div);
    });
}

// --- API Calls (Giữ nguyên) ---
async function uploadPDF() {
    const fileInput = document.getElementById('pdfFile');
    if (!fileInput.files[0]) return showToast("Vui lòng chọn file PDF!");
    updateStatus("Đang xử lý PDF...", true);
    const formData = new FormData();
    formData.append('file', fileInput.files[0]);
    try {
        const res = await fetch(`${API_URL}/upload`, { method: 'POST', body: formData });
        const data = await res.json();
        showToast(data.message);
        fetchHistory();
        updateStatus("Sẵn sàng");
    } catch { showToast("Lỗi upload!"); updateStatus("Lỗi"); }
}

async function updateManual() {
    const h = document.getElementById('manualHeading').value;
    const c = document.getElementById('manualContent').value;
    if(!h || !c) return showToast("Thiếu thông tin!");
    updateStatus("Đang lưu...", true);
    await fetch(`${API_URL}/manual_update`, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ heading: h, content: c }) });
    showToast("Đã cập nhật!");
    fetchHistory();
    updateStatus("Sẵn sàng");
}

async function clearMemory() {
    if(confirm("Xóa toàn bộ dữ liệu?")) {
        await fetch(`${API_URL}/clear`, { method: 'POST' });
        location.reload();
    }
}

async function fetchHistory() {
    try {
        const res = await fetch(`${API_URL}/history`);
        const data = await res.json();
        const ul = document.getElementById('fileList');
        if (ul) {
            ul.innerHTML = '';
            Object.keys(data).forEach(name => {
                ul.innerHTML += `<li><strong style="color:#3b82f6">${name}</strong> <br><small style="color:#94a3b8">${data[name][data[name].length-1]}</small></li>`;
            });
        }
    } catch {}
}

function updateStatus(text, loading = false) {
    const badge = document.getElementById('statusText');
    const dot = document.querySelector('.pulse-dot');
    if(badge) badge.innerText = text;
    if(dot) {
        dot.style.background = loading ? '#eab308' : '#10b981';
        dot.style.animation = loading ? 'pulse 1s infinite' : 'none';
    }
}

function switchTab(tab) {
    document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
    document.querySelectorAll('.nav-btn').forEach(el => el.classList.remove('active'));
    document.getElementById(`tab-${tab}`).classList.add('active');
    // Logic active button
    const btns = document.querySelectorAll('.nav-btn');
    if(tab === 'pdf') btns[0].classList.add('active'); 
    else btns[1].classList.add('active');
}

function toggleRef() {
    const drawer = document.getElementById('refDrawer');
    const icon = document.getElementById('refIcon');
    if(drawer) drawer.classList.toggle('collapsed');
    if(icon) {
        icon.classList.toggle('fa-chevron-up');
        icon.classList.toggle('fa-chevron-down');
    }
}

function showToast(msg) {
    const x = document.getElementById("toast");
    x.innerText = msg;
    x.className = "toast show";
    setTimeout(() => { x.className = x.className.replace("show", ""); }, 3000);
}

function handleEnter(e) { if(e.key === 'Enter') sendMessage(); }

function openModal(src, caption) {
    document.getElementById("imgModal").style.display = "block";
    document.getElementById("modalImg").src = src;
    document.getElementById("modalCaption").innerText = caption;
}
function closeModal() { document.getElementById("imgModal").style.display = "none"; }
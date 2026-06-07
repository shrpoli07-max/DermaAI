const themeToggleBtn = document.getElementById('theme-toggle');
const htmlEl = document.documentElement;

themeToggleBtn.addEventListener('click', () => {
    const currentTheme = htmlEl.getAttribute('data-theme');
    const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
    htmlEl.setAttribute('data-theme', newTheme);
});

// DOM Elements
const views = {
    login: document.getElementById('login-view'),
    upload: document.getElementById('upload-view'),
    scanning: document.getElementById('scanning-view'),
    results: document.getElementById('results-view')
};

const loginForm = document.getElementById('login-form');
const authControls = document.getElementById('auth-controls');
const logoutBtn = document.getElementById('logout-btn');

// Check Session on Load
document.addEventListener('DOMContentLoaded', () => {
    if (sessionStorage.getItem('isAuthenticated') === 'true') {
        authControls.classList.remove('hidden');
        document.getElementById('dashboard-wrap').classList.remove('hidden');
        changeView('upload');
    }
});

// Mock Login logic
if (loginForm) {
    loginForm.addEventListener('submit', (e) => {
        e.preventDefault();
        const btn = loginForm.querySelector('button');
        const originalText = btn.innerHTML;
        btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Authenticating...';
        
        // Fake a fast secure login animation delay
        setTimeout(() => {
            sessionStorage.setItem('isAuthenticated', 'true');
            authControls.classList.remove('hidden');
            document.getElementById('dashboard-wrap').classList.remove('hidden');
            btn.innerHTML = originalText;
            changeView('upload');
        }, 1200);
    });
}

if (logoutBtn) {
    logoutBtn.addEventListener('click', () => {
        sessionStorage.removeItem('isAuthenticated');
        authControls.classList.add('hidden');
        document.getElementById('dashboard-wrap').classList.add('hidden');
        resetUpload(); // clears file selected state
        changeView('login');
    });
}

const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const fileSelectedActions = document.getElementById('file-selected-actions');
const fileNameDisplay = document.getElementById('file-name-display');
const startScanBtn = document.getElementById('start-scan-btn');
const cancelUploadBtn = document.getElementById('cancel-upload-btn');
const scanningPreviewImg = document.getElementById('scanning-preview-img');
const scanProgress = document.getElementById('scan-progress');
const scanStatus = document.getElementById('scan-status');
const newScanBtn = document.getElementById('new-scan-btn');

let selectedFile = null;

function changeView(viewName) {
    Object.values(views).forEach(v => v.classList.remove('active'));
    setTimeout(() => {
        Object.values(views).forEach(v => v.classList.add('hidden'));
        views[viewName].classList.remove('hidden');
        views[viewName].classList.add('active');
    }, 400); // match transition exact time
}

// Drag & Drop
dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('drag-active'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-active'));
dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-active');
    if(e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', () => { if(fileInput.files.length) handleFile(fileInput.files[0]); });

function handleFile(file) {
    if(!file.type.startsWith('image/')) {
        alert("Please upload an image file.");
        return;
    }
    selectedFile = file;
    fileNameDisplay.textContent = file.name;
    dropZone.style.display = 'none';
    fileSelectedActions.classList.remove('hidden');

    const reader = new FileReader();
    reader.onload = e => scanningPreviewImg.src = e.target.result;
    reader.readAsDataURL(file);
}

cancelUploadBtn.addEventListener('click', resetUpload);

function resetUpload() {
    selectedFile = null;
    fileNameDisplay.textContent = "";
    dropZone.style.display = 'block';
    fileSelectedActions.classList.add('hidden');
    fileInput.value = "";
}

const scanHistoryList = document.getElementById('scan-history-list');
const sessionScans = [];

function trackScan(fileName, data) {
    const emptyMsg = document.getElementById('empty-archive-msg');
    if (emptyMsg) {
        emptyMsg.remove();
    }
    
    let icon = '<i class="fa-solid fa-check text-success"></i>';
    if(data.label.toLowerCase().includes('normal')){
        icon = '<i class="fa-solid fa-circle-check text-success"></i>';
    }else if(data.severity_level === 'High' || data.severity_level === 'Critical'){
        icon = '<i class="fa-solid fa-triangle-exclamation text-danger"></i>';
    } else {
        icon = '<i class="fa-solid fa-circle-exclamation text-warning"></i>';
    }
    
    const li = document.createElement('li');
    li.innerHTML = `${icon} <span style="display:flex; flex-direction:column; gap:0.2rem;"><strong>${fileName}</strong><small style="color:var(--text-secondary); font-size:0.75rem;">${data.sub_type}</small></span>`;
    
    // Interactive State Restoration
    li.addEventListener('click', () => {
        populateResults(data);
        changeView('results');
        
        if(data.match_image) {
            document.getElementById('db-match-img').src = "data:image/jpeg;base64," + data.match_image;
            document.getElementById('db-loading').classList.add('hidden');
            document.getElementById('db-results').classList.remove('hidden');
        }
        if(data.similarity_score) {
            document.getElementById('db-similarity').textContent = data.similarity_score;
        }
        
        if(data.clinical_extract) {
            document.getElementById('db-extract').textContent = data.clinical_extract;
        } else {
            fetchKnowledge(data.sub_type, data);
        }
    });

    scanHistoryList.prepend(li);
    sessionScans.push(data);
}

startScanBtn.addEventListener('click', async () => {
    if(!selectedFile) return;
    
    changeView('scanning');
    scanStatus.textContent = "";
    scanStatus.style.color = "";
    scanProgress.style.background = "";
    
    // Simulate progress bar
    let progress = 0;

    const progressInterval = setInterval(() => {
        progress += Math.random() * 10;
        if(progress > 90) progress = 90;
        scanProgress.style.width = `${progress}%`;
    }, 400);

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });
        
        if(!response.ok) throw new Error("API Network error");
        
        const data = await response.json();
        
        if (data.error) {
            clearInterval(progressInterval);
            scanProgress.style.width = "100%";
            scanProgress.style.background = "var(--danger)";
            scanStatus.innerHTML = `<i class="fa-solid fa-shield-halved"></i> ${data.error}`;
            scanStatus.style.color = "var(--danger)";
            
            setTimeout(() => {
                resetUpload();
                changeView('upload');
            }, 5000);
            return;
        }
        
        clearInterval(progressInterval);
        
        scanProgress.style.width = `100%`;
        
        // Dynamically add to actual archive
        trackScan(selectedFile.name, data);

        setTimeout(() => {
            populateResults(data);
            changeView('results');
            fetchKnowledge(data.sub_type, data);
        }, 1200);

    } catch(err) {
        clearInterval(progressInterval);
        alert("Failed to scan image. Is the backend running?");
        changeView('upload');
    }
});

function populateResults(data) {
    document.getElementById('overlay-img').src = "data:image/jpeg;base64," + data.overlay_image;
    document.getElementById('original-img').src = "data:image/jpeg;base64," + data.original_image;
    
    document.getElementById('res-label').textContent = data.label;
    if (data.label.toLowerCase().includes('normal')) {
        document.getElementById('res-label').style.color = 'var(--success)';
    } else if (data.severity_level === 'Critical' || data.severity_level === 'High') {
        document.getElementById('res-label').style.color = 'var(--danger)';
    } else if (data.severity_level === 'Medium') {
        document.getElementById('res-label').style.color = 'var(--warning)';
    } else {
        document.getElementById('res-label').style.color = 'var(--text-secondary)';
    }

    document.getElementById('res-subtype').textContent = data.sub_type;
    document.getElementById('res-raw-confidence').textContent = data.raw_confidence.toFixed(1) + "%";
    document.getElementById('res-confidence').textContent = data.confidence.toFixed(1) + "%";
    
    // Reactive Risk Assessment Card Badge Colors
    const severityCard = document.getElementById('res-severity-card');
    const severityLevel = document.getElementById('res-severity-level');
    severityLevel.textContent = data.severity_level;
    
    if (severityCard) {
        if (data.severity_level === 'Critical') {
            severityCard.style.border = '1px solid rgba(239, 68, 68, 0.6)';
            severityCard.style.background = 'rgba(239, 68, 68, 0.1)';
            severityLevel.style.color = '#b91c1c'; // Deep Red
        } else if (data.severity_level === 'High') {
            severityCard.style.border = '1px solid rgba(239, 68, 68, 0.4)';
            severityCard.style.background = 'rgba(239, 68, 68, 0.05)';
            severityLevel.style.color = 'var(--danger)';
        } else if (data.severity_level === 'Medium') {
            severityCard.style.border = '1px solid rgba(245, 158, 11, 0.4)';
            severityCard.style.background = 'rgba(245, 158, 11, 0.05)';
            severityLevel.style.color = 'var(--warning)';
        } else {
            severityCard.style.border = '1px solid rgba(16, 185, 129, 0.4)';
            severityCard.style.background = 'rgba(16, 185, 129, 0.05)';
            severityLevel.style.color = 'var(--success)';
        }
    }
    
    // Severity Intensity Index text & bar reactively colored
    const sevScoreEl = document.getElementById('res-severity-score');
    const sevBarEl = document.getElementById('res-severity-bar');
    
    if (data.confidence < 70) {
        sevScoreEl.textContent = "Insufficient confidence for severity assessment";
        sevBarEl.style.width = "0%";
        sevBarEl.style.background = 'rgba(255,255,255,0.1)';
    } else {
        sevScoreEl.textContent = data.severity_score + "/100";
        setTimeout(() => {
            sevBarEl.style.width = data.severity_score + "%";
        }, 500);
        
        // Dynamic color gradients on severity bar
        if (data.severity_score >= 86) {
            sevBarEl.style.background = 'linear-gradient(90deg, var(--success), var(--warning), var(--danger), #7f1d1d)';
        } else if (data.severity_score >= 66) {
            sevBarEl.style.background = 'linear-gradient(90deg, var(--success), var(--warning), var(--danger))';
        } else if (data.severity_score >= 36) {
            sevBarEl.style.background = 'linear-gradient(90deg, var(--success), var(--warning))';
        } else {
            sevBarEl.style.background = 'linear-gradient(90deg, var(--success), #34d399)';
        }
    }

    if (data.alert_hospital) {
        const emergencyAlert = document.getElementById('emergency-alert');
        const emergencySpan = emergencyAlert ? emergencyAlert.querySelector('span') : null;
        if (emergencySpan) {
            emergencySpan.textContent = "Critical severity detected. Please seek medical help immediately.";
        }
        emergencyAlert.classList.remove('hidden');
        document.getElementById('success-alert').classList.add('hidden');
    } else if (data.label.toLowerCase().includes('normal')) {
        document.getElementById('success-alert').classList.remove('hidden');
        document.getElementById('emergency-alert').classList.add('hidden');
    } else {
        document.getElementById('emergency-alert').classList.add('hidden');
        document.getElementById('success-alert').classList.add('hidden');
    }

    document.getElementById('res-guidance').textContent = data.guidance;
    document.getElementById('res-precaution').textContent = data.precaution;
    const expEl = document.getElementById('res-explanation');
    if (expEl) {
        expEl.textContent = data.clinical_explanation || "No assessment notes generated.";
    }

    // Render Top-5 Predictions
    const topPredsList = document.getElementById('top-predictions-list');
    if (topPredsList) {
        topPredsList.innerHTML = '';
        if (data.top_5 && data.top_5.length > 0) {
            data.top_5.forEach(pred => {
                const li = document.createElement('li');
                li.style.display = 'flex';
                li.style.flexDirection = 'column';
                li.style.gap = '0.25rem';
                
                li.innerHTML = `
                    <div style="display: flex; justify-content: space-between; font-size: 0.85rem; color: var(--text-secondary);">
                        <span>${pred.class}</span>
                        <span>Cal: <strong>${pred.probability.toFixed(1)}%</strong> | Raw: <span style="font-size: 0.8rem; opacity: 0.7;">${pred.raw_probability.toFixed(1)}%</span></span>
                    </div>
                    <div style="background: rgba(255,255,255,0.06); height: 6px; border-radius: 3px; overflow: hidden;">
                        <div style="background: var(--primary); height: 100%; width: ${pred.probability}%; transition: width 0.8s ease-out;"></div>
                    </div>
                `;
                topPredsList.appendChild(li);
            });
        }
    }
}

async function fetchKnowledge(label, predictData) {
    document.getElementById('db-loading').classList.remove('hidden');
    document.getElementById('db-results').classList.add('hidden');
    
    if(predictData && predictData.match_image) {
        document.getElementById('db-match-img').src = "data:image/jpeg;base64," + predictData.match_image;
    }
    if(predictData && predictData.similarity_score) {
        document.getElementById('db-similarity').textContent = predictData.similarity_score;
    }

    // Render Top 5 Similar Database Cases
    const simGrid = document.getElementById('similarity-matches-grid');
    if (simGrid && predictData && predictData.similarity_matches) {
        simGrid.innerHTML = '';
        predictData.similarity_matches.forEach(match => {
            const card = document.createElement('div');
            card.style.background = 'rgba(255,255,255,0.03)';
            card.style.border = '1px solid rgba(255,255,255,0.06)';
            card.style.borderRadius = '8px';
            card.style.padding = '0.4rem';
            card.style.textAlign = 'center';
            card.style.display = 'flex';
            card.style.flexDirection = 'column';
            card.style.alignItems = 'center';
            card.style.gap = '0.25rem';
            
            const imgContainer = document.createElement('div');
            imgContainer.style.width = '100%';
            imgContainer.style.aspectRatio = '1';
            imgContainer.style.borderRadius = '4px';
            imgContainer.style.overflow = 'hidden';
            imgContainer.style.background = '#000';
            
            const img = document.createElement('img');
            img.src = match.thumbnail ? `data:image/jpeg;base64,${match.thumbnail}` : '';
            img.style.width = '100%';
            img.style.height = '100%';
            img.style.objectFit = 'cover';
            imgContainer.appendChild(img);
            
            const labelSpan = document.createElement('span');
            labelSpan.textContent = match.label;
            labelSpan.style.fontSize = '0.65rem';
            labelSpan.style.fontWeight = '600';
            labelSpan.style.color = 'var(--text-secondary)';
            labelSpan.style.display = 'block';
            labelSpan.style.width = '100%';
            labelSpan.style.whiteSpace = 'nowrap';
            labelSpan.style.overflow = 'hidden';
            labelSpan.style.textOverflow = 'ellipsis';
            
            const scoreSpan = document.createElement('span');
            scoreSpan.textContent = match.similarity_score;
            scoreSpan.style.fontSize = '0.65rem';
            scoreSpan.style.fontWeight = '700';
            scoreSpan.style.color = 'var(--success)';
            
            card.appendChild(imgContainer);
            card.appendChild(labelSpan);
            card.appendChild(scoreSpan);
            simGrid.appendChild(card);
        });
    }

    // Simulate count up for effect
    let count = 0;
    const countEl = document.getElementById('api-scanned-count');
    const countInt = setInterval(() => {
        count += Math.floor(Math.random() * 150000 + 50000);
        countEl.textContent = count.toLocaleString();
    }, 40);

    try {
        const queryTerm = (label && label.toLowerCase().includes("confidence") && predictData && predictData.top_5 && predictData.top_5.length > 0)
            ? predictData.top_5[0].class
            : label;
            
        const res = await fetch(`/api/knowledge?query=${encodeURIComponent(queryTerm)}`);
        const dbData = await res.json();
        
        if(predictData) { predictData.clinical_extract = dbData.clinical_extract; }
        
        clearInterval(countInt);
        
        document.getElementById('db-extract').textContent = dbData.clinical_extract;
        
        document.getElementById('db-loading').classList.add('hidden');
        document.getElementById('db-results').classList.remove('hidden');
    } catch(err) {
        clearInterval(countInt);
        document.getElementById('db-loading').textContent = "Database API Connection Failed.";
    }
}

newScanBtn.addEventListener('click', () => {
    resetUpload();
    scanProgress.style.width = "0%";
    changeView('upload');
});

// Image tabs
document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        e.target.classList.add('active');
        
        document.querySelectorAll('.image-container img').forEach(img => img.classList.remove('active'));
        document.getElementById(e.target.dataset.target).classList.add('active');
    });
});

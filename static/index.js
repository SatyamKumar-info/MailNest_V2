/**
 * MailNest - AI Spam Email Classifier
 * Global UI Interactions, Toast Notifications & Form Validation (index.js)
 */

document.addEventListener('DOMContentLoaded', function() {
    // --- Auto-dismiss initial flash messages ---
    const existingAlerts = document.querySelectorAll('.alert');
    existingAlerts.forEach(alert => {
        setupAlertDismiss(alert, 5000);
    });

    // --- Main Workspace Interactions (Classifier Page) ---
    const classifierForm = document.getElementById('classifier-form');
    const messageInput = document.getElementById('message-input');
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const fileDetails = document.getElementById('file-details');
    const fileNameSpan = document.getElementById('file-name');
    const fileRemoveBtn = document.getElementById('file-remove-btn');
    const clearBtn = document.getElementById('clear-btn');
    const loadingSpinner = document.getElementById('loading-spinner');
    const welcomeCard = document.getElementById('welcome-result-card');
    const dynamicResultTarget = document.getElementById('dynamic-result-target');

    // --- Session Storage State Preservation ---
    const senderInEl = document.getElementById('sender-input');
    const subjectInEl = document.getElementById('subject-input');

    if (senderInEl) {
        if (sessionStorage.getItem('mailnest_draft_sender')) {
            senderInEl.value = sessionStorage.getItem('mailnest_draft_sender');
        }
        senderInEl.addEventListener('input', function() {
            sessionStorage.setItem('mailnest_draft_sender', senderInEl.value);
        });
    }

    if (subjectInEl) {
        if (sessionStorage.getItem('mailnest_draft_subject')) {
            subjectInEl.value = sessionStorage.getItem('mailnest_draft_subject');
        }
        subjectInEl.addEventListener('input', function() {
            sessionStorage.setItem('mailnest_draft_subject', subjectInEl.value);
        });
    }

    if (messageInput) {
        if (sessionStorage.getItem('mailnest_draft_message')) {
            messageInput.value = sessionStorage.getItem('mailnest_draft_message');
        }
        messageInput.addEventListener('input', function() {
            sessionStorage.setItem('mailnest_draft_message', messageInput.value);
        });
    }

    if (dynamicResultTarget && sessionStorage.getItem('mailnest_draft_result_visible') === 'true') {
        const cachedHtml = sessionStorage.getItem('mailnest_draft_result_html');
        if (cachedHtml) {
            dynamicResultTarget.innerHTML = cachedHtml;
            dynamicResultTarget.style.display = 'block';
            if (welcomeCard) welcomeCard.style.display = 'none';
        }
    }

    // --- File Drag and Drop Routine ---
    if (dropZone && fileInput) {
        dropZone.addEventListener('click', function(e) {
            if (e.target !== fileRemoveBtn && !fileDetails.contains(e.target)) {
                fileInput.click();
            }
        });
        
        fileInput.addEventListener('change', function() {
            handleFileSelect(this.files[0]);
        });
        
        ['dragenter', 'dragover'].forEach(eventName => {
            dropZone.addEventListener(eventName, function(e) {
                e.preventDefault();
                e.stopPropagation();
                dropZone.classList.add('dragover');
            }, false);
        });
        
        ['dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, function(e) {
                e.preventDefault();
                e.stopPropagation();
                dropZone.classList.remove('dragover');
            }, false);
        });
        
        dropZone.addEventListener('drop', function(e) {
            const dt = e.dataTransfer;
            const file = dt.files[0];
            handleFileSelect(file);
        });
    }
    
    function handleFileSelect(file) {
        if (!file) return;
        
        const extension = file.name.split('.').pop().toLowerCase();
        
        if (file.size > 2 * 1024 * 1024) {
            showFlashToast("File is too large. Size limit is 2MB.", "error");
            return;
        }
        
        fileNameSpan.textContent = `${file.name} (${formatBytes(file.size)})`;
        if (fileDetails) fileDetails.style.display = 'flex';
        
        if (messageInput) {
            if (extension === 'txt' || extension === 'csv') {
                messageInput.value = "";
                messageInput.disabled = true;
                messageInput.placeholder = "File attached (Email Import). Clear file to type manually...";
                sessionStorage.setItem('mailnest_draft_message', "");
            } else {
                messageInput.disabled = false;
                messageInput.placeholder = "Type or paste the email contents here to analyze...";
            }
        }
    }
    
    if (fileRemoveBtn) {
        fileRemoveBtn.addEventListener('click', function(e) {
            e.stopPropagation();
            clearAttachedFile();
        });
    }
    
    function clearAttachedFile() {
        if (fileInput) fileInput.value = "";
        if (fileDetails) fileDetails.style.display = 'none';
        if (messageInput) {
            messageInput.disabled = false;
            messageInput.placeholder = "Type or paste the email contents here to analyze...";
        }
    }
    
    // --- Clear Workspace Form ---
    if (clearBtn) {
        clearBtn.addEventListener('click', function() {
            const senderIn = document.getElementById('sender-input');
            const subjectIn = document.getElementById('subject-input');
            if (senderIn) senderIn.value = "";
            if (subjectIn) subjectIn.value = "";
            if (messageInput) messageInput.value = "";
            clearAttachedFile();
            if (dynamicResultTarget) {
                dynamicResultTarget.style.display = 'none';
                dynamicResultTarget.innerHTML = '';
            }
            if (welcomeCard) {
                welcomeCard.style.display = 'flex';
            }
            // Clear sessionStorage
            sessionStorage.removeItem('mailnest_draft_sender');
            sessionStorage.removeItem('mailnest_draft_subject');
            sessionStorage.removeItem('mailnest_draft_message');
            sessionStorage.removeItem('mailnest_draft_result_html');
            sessionStorage.removeItem('mailnest_draft_result_visible');
        });
    }
    
    // --- Form Submit Validation & AJAX fetch ---
    if (classifierForm) {
        classifierForm.addEventListener('submit', function(e) {
            e.preventDefault();
            
            const senderVal = document.getElementById('sender-input') ? document.getElementById('sender-input').value.trim() : "";
            const subjectVal = document.getElementById('subject-input') ? document.getElementById('subject-input').value.trim() : "";
            const textVal = messageInput ? messageInput.value.trim() : "";
            const hasFile = fileInput && fileInput.files.length > 0;
            
            // Client-side Validation
            if (!senderVal && !subjectVal && !textVal && !hasFile) {
                showFlashToast("Please enter email headers, body or attach a valid text/csv log.", "error");
                return;
            }
            
            const formData = new FormData(classifierForm);
            
            if (loadingSpinner) loadingSpinner.style.display = 'flex';
            if (welcomeCard) welcomeCard.style.display = 'none';
            if (dynamicResultTarget) dynamicResultTarget.style.display = 'none';
            
            fetch('/predict', {
                method: 'POST',
                body: formData,
                headers: {
                    'X-Requested-With': 'XMLHttpRequest'
                }
            })
            .then(response => {
                if (!response.ok) {
                    return response.json().then(err => { throw err; });
                }
                return response.json();
            })
            .then(data => {
                if (loadingSpinner) loadingSpinner.style.display = 'none';
                
                if (data.success) {
                    if (dynamicResultTarget) {
                        dynamicResultTarget.innerHTML = data.html;
                        dynamicResultTarget.style.display = 'block';
                        
                        // Save results to sessionStorage
                        sessionStorage.setItem('mailnest_draft_result_html', data.html);
                        sessionStorage.setItem('mailnest_draft_result_visible', 'true');
                        
                        // Bind dynamic interaction handlers from result.js
                        if (window.bindResultCardControls) {
                            window.bindResultCardControls();
                        }
                    }
                }
            })
            .catch(err => {
                if (loadingSpinner) loadingSpinner.style.display = 'none';
                if (welcomeCard) welcomeCard.style.display = 'flex';
                
                const errMsg = err.error || "An error occurred during verification.";
                showFlashToast(errMsg, "error");
                console.error(err);
            });
        });
    }

    // Helper functions
    function formatBytes(bytes, decimals = 1) {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const dm = decimals < 0 ? 0 : decimals;
        const sizes = ['Bytes', 'KB', 'MB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
    }
});

/**
 * Sets up a timeout to fade out and remove alert toasts.
 * @param {HTMLElement} alertElement 
 * @param {number} delayMs 
 */
function setupAlertDismiss(alertElement, delayMs = 4000) {
    setTimeout(() => {
        alertElement.style.opacity = '0';
        alertElement.style.transform = 'translateY(-20px)';
        alertElement.style.transition = 'opacity 0.4s ease, transform 0.4s ease';
        setTimeout(() => alertElement.remove(), 400);
    }, delayMs);
}

/**
 * Creates and displays a dynamic floating alert notification.
 * @param {string} message 
 * @param {string} category ('success', 'error', 'info')
 */
function showFlashToast(message, category = 'info') {
    const container = document.getElementById('alerts-container');
    if (!container) return;
    
    const alertDiv = document.createElement('div');
    alertDiv.className = `alert alert-${category}`;
    alertDiv.role = 'alert';
    
    let svgIcon = '';
    if (category === 'success') {
        svgIcon = '<svg viewBox="0 0 24 24" width="18" height="18" fill="currentColor"><path d="M9 16.17L4.83 12l-1.42 1.41L9 19 21 7l-1.41-1.41z"/></svg>';
    } else if (category === 'error') {
        svgIcon = '<svg viewBox="0 0 24 24" width="18" height="18" fill="currentColor"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm1 15h-2v-2h2v2zm0-4h-2V7h2v6z"/></svg>';
    } else {
        svgIcon = '<svg viewBox="0 0 24 24" width="18" height="18" fill="currentColor"><path d="M11 17h2v-6h-2v6zm1-10c.55 0 1-.45 1-1s-.45-1-1-1-1 .45-1 1 .45 1 1 1z"/></svg>';
    }
    
    alertDiv.innerHTML = `${svgIcon}<span>${message}</span>`;
    container.appendChild(alertDiv);
    
    alertDiv.style.opacity = '0';
    alertDiv.style.transform = 'translateY(-10px)';
    alertDiv.style.transition = 'opacity 0.3s ease, transform 0.3s ease';
    
    setTimeout(() => {
        alertDiv.style.opacity = '1';
        alertDiv.style.transform = 'translateY(0)';
    }, 50);
    
    setupAlertDismiss(alertDiv, 4000);
}

// Bind to window scope
window.showFlashToast = showFlashToast;

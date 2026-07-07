document.addEventListener('DOMContentLoaded', function() {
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
    
    // --- File Drag and Drop Routine ---
    if (dropZone && fileInput) {
        // Trigger file picker click
        dropZone.addEventListener('click', function(e) {
            // Avoid looping if details button or remove button clicked
            if (e.target !== fileRemoveBtn && !fileDetails.contains(e.target)) {
                fileInput.click();
            }
        });
        
        fileInput.addEventListener('change', function() {
            handleFileSelect(this.files[0]);
        });
        
        // Drag Over states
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
        
        // Handle dropped file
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
        
        // Set filename indicator
        fileNameSpan.textContent = `${file.name} (${formatBytes(file.size)})`;
        fileDetails.style.display = 'flex';
        
        if (messageInput) {
            if (extension === 'txt' || extension === 'csv') {
                messageInput.value = "";
                messageInput.disabled = true;
                messageInput.placeholder = "File attached (Email Import). Clear file to type manually...";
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
        });
    }
    
    // --- Submit Analysis Form ---
    if (classifierForm) {
        classifierForm.addEventListener('submit', function(e) {
            e.preventDefault();
            
            // Check if there is anything to analyze
            const senderVal = document.getElementById('sender-input') ? document.getElementById('sender-input').value.trim() : "";
            const subjectVal = document.getElementById('subject-input') ? document.getElementById('subject-input').value.trim() : "";
            const textVal = messageInput ? messageInput.value.trim() : "";
            const hasFile = fileInput && fileInput.files.length > 0;
            
            if (!senderVal && !subjectVal && !textVal && !hasFile) {
                showFlashToast("Please enter email headers, body or attach a valid text/csv log.", "error");
                return;
            }
            
            // Prepare payload
            const formData = new FormData(classifierForm);
            
            // Show loading animation overlay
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
                        
                        // Initialize newly rendered component actions
                        bindResultCardEvents();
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
    
    // --- Result UI Interaction hooks ---
    function bindResultCardEvents() {
        const toggleBtn = document.getElementById('toggle-preview-btn');
        const previewBody = document.getElementById('preview-body-text');
        const arrow = document.getElementById('toggle-arrow');
        
        if (toggleBtn && previewBody && arrow) {
            toggleBtn.addEventListener('click', function() {
                const isExpanded = previewBody.classList.contains('expanded');
                
                if (isExpanded) {
                    previewBody.classList.remove('expanded');
                    toggleBtn.querySelector('span').textContent = 'Show More';
                    arrow.style.transform = 'rotate(0deg)';
                } else {
                    previewBody.classList.add('expanded');
                    toggleBtn.querySelector('span').textContent = 'Show Less';
                    arrow.style.transform = 'rotate(180deg)';
                }
            });
        }
    }
    
    // Utility helpers
    function formatBytes(bytes, decimals = 1) {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const dm = decimals < 0 ? 0 : decimals;
        const sizes = ['Bytes', 'KB', 'MB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
    }
});

// --- Dynamic Feedback AJAX submissions ---
function submitFeedback(predictionId, feedbackType) {
    const feedbackActions = document.getElementById('feedback-actions');
    const feedbackThanks = document.getElementById('feedback-thanks');
    
    const params = new URLSearchParams();
    params.append('prediction_id', predictionId);
    params.append('feedback', feedbackType);
    
    fetch('/feedback', {
        method: 'POST',
        body: params,
        headers: {
            'Content-Type': 'application/x-www-form-urlencoded',
            'X-Requested-With': 'XMLHttpRequest'
        }
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            // Animate transition
            if (feedbackActions) {
                feedbackActions.style.opacity = '0';
                setTimeout(() => {
                    feedbackActions.style.display = 'none';
                    if (feedbackThanks) {
                        feedbackThanks.style.display = 'flex';
                        feedbackThanks.style.opacity = '0';
                        setTimeout(() => {
                            feedbackThanks.style.opacity = '1';
                            feedbackThanks.style.transition = 'opacity 0.4s ease';
                        }, 50);
                    }
                }, 300);
            }
            showFlashToast(data.message, "success");
        } else {
            showFlashToast(data.error || "Failed to register feedback.", "error");
        }
    })
    .catch(err => {
        console.error(err);
        showFlashToast("An error occurred during feedback registration.", "error");
    });
}

// --- Floating Alerts utility ---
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
    
    // Dismiss after 4 seconds
    setTimeout(() => {
        alertDiv.style.opacity = '0';
        alertDiv.style.transform = 'translateY(-20px)';
        alertDiv.style.transition = 'opacity 0.4s ease, transform 0.4s ease';
        setTimeout(() => alertDiv.remove(), 400);
    }, 4000);
}

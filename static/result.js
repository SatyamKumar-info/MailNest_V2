/**
 * MailNest - AI Spam Email Classifier
 * Prediction Result UI, Feedback Handling & Dynamic Highlighting (result.js)
 */

document.addEventListener('DOMContentLoaded', function() {
    bindResultCardControls();
});

/**
 * Binds collapsible preview toggle and hover-highlight interactions.
 */
function bindResultCardControls() {
    const toggleBtn  = document.getElementById('toggle-preview-btn');
    const previewBody = document.getElementById('preview-body-text');
    const arrow       = document.getElementById('toggle-arrow');

    if (toggleBtn && previewBody) {
        toggleBtn.addEventListener('click', function() {
            const expanded = previewBody.classList.contains('expanded');
            if (expanded) {
                previewBody.classList.remove('expanded');
                toggleBtn.querySelector('span').textContent = 'Show More';
                if (arrow) arrow.style.transform = 'rotate(0deg)';
            } else {
                previewBody.classList.add('expanded');
                toggleBtn.querySelector('span').textContent = 'Show Less';
                if (arrow) arrow.style.transform = 'rotate(180deg)';
            }
        });
    }

    // Phishing URLs toggle
    const togglePhishingBtn = document.getElementById('toggle-phishing-urls-btn');
    if (togglePhishingBtn) {
        togglePhishingBtn.addEventListener('click', function() {
            const hiddenCards = document.querySelectorAll('.phishing-url-card-hidden');
            const isCollapsed = togglePhishingBtn.textContent.trim() === 'Show More';
            if (isCollapsed) {
                hiddenCards.forEach(card => {
                    card.style.display = 'block';
                });
                togglePhishingBtn.textContent = 'Show Less';
            } else {
                hiddenCards.forEach(card => {
                    card.style.display = 'none';
                });
                togglePhishingBtn.textContent = 'Show More';
            }
        });
    }

    // Indicator badge → highlighted word glow matching
    const badges         = document.querySelectorAll('.indicators-list .badge, .chips-list .chip-pill');
    const highlightMarks = document.querySelectorAll('.email-preview-display mark');

    badges.forEach(badge => {
        badge.addEventListener('mouseenter', function() {
            const kw = badge.textContent.trim().toLowerCase();
            highlightMarks.forEach(mark => {
                const txt = mark.textContent.trim().toLowerCase();
                const matches =
                    kw.includes(txt) || txt.includes(kw) ||
                    (kw.includes('urgency') && ['now','immediately','urgent','hurry'].includes(txt)) ||
                    (kw.includes('financial') && ['cash','bonus','prize','money'].includes(txt));
                if (matches) {
                    mark.style.backgroundColor = 'rgba(220,168,106,0.45)';
                    mark.style.boxShadow       = '0 0 10px rgba(220,168,106,0.3)';
                    mark.style.transition      = 'all 0.25s ease';
                }
            });
        });
        badge.addEventListener('mouseleave', function() {
            highlightMarks.forEach(mark => {
                mark.style.backgroundColor = '';
                mark.style.boxShadow       = '';
            });
        });
    });

    // Bind feedback buttons dynamically to avoid inline JS syntax highlights in HTML
    const correctBtn = document.getElementById('feedback-correct-btn');
    const incorrectBtn = document.getElementById('feedback-incorrect-btn');

    if (correctBtn) {
        correctBtn.addEventListener('click', function() {
            const predId = correctBtn.getAttribute('data-prediction-id');
            const predLabel = correctBtn.getAttribute('data-prediction');
            submitFeedback(predId, predLabel, 'spam');
        });
    }
    if (incorrectBtn) {
        incorrectBtn.addEventListener('click', function() {
            const predId = incorrectBtn.getAttribute('data-prediction-id');
            const predLabel = incorrectBtn.getAttribute('data-prediction');
            submitFeedback(predId, predLabel, 'ham');
        });
    }

    // Set progress bar widths dynamically to avoid IDE inline CSS validation warnings
    const progressFills = document.querySelectorAll('.progress-fill');
    progressFills.forEach(fill => {
        const widthVal = fill.getAttribute('data-width');
        if (widthVal !== null) {
            fill.style.width = widthVal + '%';
        }
    });
}

/**
 * Submits user classification feedback via AJAX POST to /feedback.
 *
 * @param {string|number} predictionId   - DB id of the prediction record
 * @param {string}        predictedLabel - What the model predicted ('spam'|'ham')
 * @param {string}        correctedLabel - What the user says is correct ('spam'|'ham')
 * @param {string}        emailText      - Raw email text (passed from Jinja via tojson)
 */
function submitFeedback(predictionId, predictedLabel, correctedLabel, emailText) {
    const feedbackActions = document.getElementById('feedback-actions');
    const feedbackThanks  = document.getElementById('feedback-thanks');

    if (!predictionId) {
        if (window.showFlashToast) window.showFlashToast('Missing prediction ID.', 'error');
        return;
    }

    // Build full payload
    const params = new URLSearchParams();
    params.append('prediction_id',   predictionId);
    params.append('predicted_label', predictedLabel  || '');
    params.append('corrected_label', correctedLabel  || '');
    params.append('email_text',      emailText       || '');
    // Legacy field for backward compat with existing test assertions
    params.append('feedback', predictedLabel === correctedLabel ? 'correct' : 'incorrect');

    fetch('/feedback', {
        method:  'POST',
        body:    params,
        headers: {
            'Content-Type':     'application/x-www-form-urlencoded',
            'X-Requested-With': 'XMLHttpRequest'
        }
    })
    .then(res => {
        if (!res.ok) throw new Error('Server error ' + res.status);
        return res.json();
    })
    .then(data => {
        if (data.success) {
            // Animate buttons out → thank-you message in
            if (feedbackActions) {
                feedbackActions.style.opacity    = '0';
                feedbackActions.style.transition = 'opacity 0.3s ease';
                setTimeout(() => {
                    feedbackActions.style.display = 'none';
                    if (feedbackThanks) {
                        feedbackThanks.style.display  = 'flex';
                        feedbackThanks.style.opacity  = '0';
                        setTimeout(() => {
                            feedbackThanks.style.opacity    = '1';
                            feedbackThanks.style.transition = 'opacity 0.4s ease';
                        }, 50);
                    }
                }, 300);
            }
            if (window.showFlashToast) window.showFlashToast(data.message, 'success');
        } else {
            if (window.showFlashToast) window.showFlashToast(data.error || 'Feedback failed.', 'error');
        }
    })
    .catch(err => {
        console.error('[MailNest] Feedback error:', err);
        if (window.showFlashToast) window.showFlashToast('An error occurred during feedback registration.', 'error');
    });
}

// Export to global scope so Jinja onclick attributes can call them
window.submitFeedback        = submitFeedback;
window.bindResultCardControls = bindResultCardControls;

/**
 * MailNest - AI Spam Email Classifier
 * Sign In Form Validation (signin.js)
 */

document.addEventListener('DOMContentLoaded', function() {
    const signinForm = document.querySelector('form');
    if (!signinForm) return;

    signinForm.addEventListener('submit', function(e) {
        const usernameInput = document.getElementById('username');
        const passwordInput = document.getElementById('password');
        
        let isValid = true;
        let errorMessage = '';

        if (!usernameInput || !usernameInput.value.trim()) {
            isValid = false;
            errorMessage = 'Username field is required.';
            usernameInput.focus();
        } else if (!passwordInput || !passwordInput.value.trim()) {
            isValid = false;
            errorMessage = 'Password field is required.';
            passwordInput.focus();
        } else if (passwordInput.value.length < 6) {
            isValid = false;
            errorMessage = 'Password must be at least 6 characters.';
            passwordInput.focus();
        }

        if (!isValid) {
            e.preventDefault();
            if (window.showFlashToast) {
                window.showFlashToast(errorMessage, 'error');
            } else {
                alert(errorMessage);
            }
        }
    });
});

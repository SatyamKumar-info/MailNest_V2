/**
 * MailNest - AI Spam Email Classifier
 * Sign Up Form Validation (signup.js)
 */

document.addEventListener('DOMContentLoaded', function() {
    const signupForm = document.getElementById('signup-form');
    if (!signupForm) return;

    signupForm.addEventListener('submit', function(e) {
        const fullnameInput = document.getElementById('fullname');
        const usernameInput = document.getElementById('username');
        const passwordInput = document.getElementById('password');
        
        let isValid = true;
        let errorMessage = '';

        if (!fullnameInput || !fullnameInput.value.trim()) {
            isValid = false;
            errorMessage = 'Please enter your Full Name.';
            fullnameInput.focus();
        } else if (!usernameInput || !usernameInput.value.trim()) {
            isValid = false;
            errorMessage = 'Username field is required.';
            usernameInput.focus();
        } else if (/\s/.test(usernameInput.value.trim())) {
            isValid = false;
            errorMessage = 'Username must not contain spaces.';
            usernameInput.focus();
        } else if (!passwordInput || !passwordInput.value) {
            isValid = false;
            errorMessage = 'Password field is required.';
            passwordInput.focus();
        } else if (passwordInput.value.length < 6) {
            isValid = false;
            errorMessage = 'Password must be at least 6 characters long.';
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

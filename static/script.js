document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const form = document.getElementById('sentiment-form');
    const textInput = document.getElementById('text-input');
    const charCount = document.getElementById('char-count');
    const btnText = document.querySelector('.btn-text');
    const analyzeBtn = document.getElementById('analyze-btn');
    const btnLoader = document.getElementById('btn-loader');
    const btnIcon = analyzeBtn.querySelector('i');
    
    const resultContainer = document.getElementById('result-container');
    const sentimentBox = document.getElementById('sentiment-box');
    const sentimentLabel = document.getElementById('sentiment-label');
    const sentimentIcon = document.getElementById('sentiment-icon');
    const confidenceScore = document.getElementById('confidence-score');
    const confidenceBar = document.getElementById('confidence-bar');
    const resetBtn = document.getElementById('reset-btn');
    const warningBox = document.getElementById('warning-box');
    const warningText = document.getElementById('warning-text');

    const MAX_CHARS = 500;

    // Character Counter
    textInput.addEventListener('input', () => {
        const count = textInput.value.length;
        charCount.textContent = count;
        
        if (count >= MAX_CHARS) {
            charCount.style.color = 'var(--color-negative)';
        } else {
            charCount.style.color = 'var(--text-muted)';
        }
    });

    // Form Submission
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const text = textInput.value.trim();
        if (!text) return;

        // Set Loading State
        setLoadingState(true);
        
        // Hide result container if it's already showing
        resultContainer.classList.remove('showing');
        resultContainer.classList.add('hidden');
        
        try {
            // API Call
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ text: text })
            });

            if (!response.ok) {
                throw new Error('Server error: ' + response.statusText);
            }

            const data = await response.json();
            
            // Artificial delay for UI smooth feeling (optional, since inference might be fast)
            setTimeout(() => {
                displayResult(data);
                setLoadingState(false);
            }, 500);
            
        } catch (error) {
            console.error('Error:', error);
            alert('An error occurred during analysis. Make sure the server is running.');
            setLoadingState(false);
        }
    });

    // Reset button
    resetBtn.addEventListener('click', () => {
        // Only visual reset effect on button
        resetBtn.style.transform = 'rotate(-180deg)';
        setTimeout(() => resetBtn.style.transform = '', 300);
        
        // Reset Logic
        resultContainer.classList.remove('showing');
        resultContainer.classList.add('hidden');
        textInput.value = '';
        textInput.focus();
        charCount.textContent = '0';
    });

    // Helper functions
    function setLoadingState(isLoading) {
        if (isLoading) {
            btnText.textContent = 'Analyzing...';
            btnIcon.style.display = 'none';
            btnLoader.style.display = 'block';
            analyzeBtn.disabled = true;
            textInput.disabled = true;
        } else {
            btnText.textContent = 'Analyze Sentiment';
            btnIcon.style.display = 'block';
            btnLoader.style.display = 'none';
            analyzeBtn.disabled = false;
            textInput.disabled = false;
        }
    }

    function displayResult(data) {
        const sentiment = data.sentiment.toLowerCase(); // 'positive', 'negative', 'neutral'
        const confidence = data.confidence;
        
        // Reset classes
        sentimentBox.className = 'sentiment-box';
        
        // Apply new style based on sentiment
        sentimentBox.classList.add(sentiment);
        sentimentLabel.textContent = data.sentiment;
        
        // Set Icon
        const iconElement = sentimentIcon.querySelector('i');
        iconElement.className = ''; // clear classes
        
        if (sentiment === 'positive') {
            iconElement.classList.add('fa-regular', 'fa-face-smile');
            sentimentBox.style.setProperty('--icon-color', '16, 185, 129');
        } else if (sentiment === 'negative') {
            iconElement.classList.add('fa-regular', 'fa-face-angry');
            sentimentBox.style.setProperty('--icon-color', '239, 68, 68');
        } else {
            iconElement.classList.add('fa-regular', 'fa-face-meh');
            sentimentBox.style.setProperty('--icon-color', '59, 130, 246');
        }
        
        // Set confidence score and bar width (triggering CSS transition)
        confidenceScore.textContent = confidence;
        confidenceBar.style.width = '0%'; // Reset for animation
        
        // Warning logic
        if (data.warning) {
            warningText.textContent = data.warning;
            warningBox.classList.remove('hidden');
        } else {
            warningBox.classList.add('hidden');
        }

        // Show container and animate
        resultContainer.classList.remove('hidden');
        resultContainer.classList.add('showing');
        
        // Slight delay to allow CSS to register the new container before expanding bar
        setTimeout(() => {
            confidenceBar.style.width = `${confidence}%`;
            // Trigger pulse animation
            sentimentIcon.style.animation = 'none';
            sentimentIcon.offsetHeight; /* trigger reflow */
            sentimentIcon.style.animation = 'pulseEffect 1s ease-out';
        }, 50);
    }
});

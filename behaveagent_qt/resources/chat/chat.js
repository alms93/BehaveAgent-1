window.chatBridge = null;
new QWebChannel(qt.webChannelTransport, function(channel) {
    window.chatBridge = channel.objects.chatBridge;
});

function requestStopTool(toolId, toolName, buttonEl) {
    if (buttonEl) {
        buttonEl.disabled = true;
        buttonEl.textContent = 'Stopping...';
    }
    if (window.chatBridge && window.chatBridge.stopTool) {
        window.chatBridge.stopTool(toolId, toolName);
    }
    return false;
}

function requestSkipTrackingVideo(videoName, buttonEl) {
    if (buttonEl) {
        buttonEl.disabled = true;
        buttonEl.textContent = 'Skipping...';
    }
    if (window.chatBridge && window.chatBridge.skipTrackingVideo) {
        window.chatBridge.skipTrackingVideo(videoName || '');
    }
    return false;
}

function chooseTrackingModelAction(message, buttonEl) {
    if (buttonEl && message) {
        var card = buttonEl.closest('.model-choice-card');
        if (card) {
            var buttons = card.querySelectorAll('button');
            for (var i = 0; i < buttons.length; i++) {
                buttons[i].disabled = true;
            }
        }
        buttonEl.textContent = 'Selected';
    }
    if (window.chatBridge && window.chatBridge.chooseTrackingModelAction) {
        window.chatBridge.chooseTrackingModelAction(message || '');
    }
    return false;
}

function openTrackingModelPreview(previewPath) {
    if (window.chatBridge && window.chatBridge.openTrackingModelPreview) {
        window.chatBridge.openTrackingModelPreview(previewPath || '');
    }
    return false;
}

function requestRevealArtifact(artifactPath) {
    if (window.chatBridge && window.chatBridge.revealArtifact) {
        window.chatBridge.revealArtifact(artifactPath || '');
    }
    return false;
}

function requestCopyText(text, buttonEl) {
    if (window.chatBridge && window.chatBridge.copyText) {
        window.chatBridge.copyText(text || '');
    }
    if (buttonEl && !buttonEl.dataset.flashing) {
        buttonEl.dataset.flashing = '1';
        var original = buttonEl.textContent;
        buttonEl.textContent = '✓';
        setTimeout(function() {
            buttonEl.textContent = original;
            delete buttonEl.dataset.flashing;
        }, 1000);
    }
    return false;
}

function chatCopySourceText(el) {
    var clone = el.cloneNode(true);
    var buttons = clone.querySelectorAll('.chat-copy-btn');
    for (var i = 0; i < buttons.length; i++) buttons[i].remove();
    return (clone.innerText || '').trim();
}

function ensureCopyButtons(root) {
    if (!root || !root.querySelectorAll) return;
    var targets = root.querySelectorAll(
        '.message-user .message-bubble, .message-assistant .message-bubble, .message-content pre'
    );
    for (var i = 0; i < targets.length; i++) {
        var target = targets[i];
        if (target.querySelector(':scope > .chat-copy-btn')) continue;
        var btn = document.createElement('button');
        btn.type = 'button';
        btn.textContent = 'Copy';
        btn.className = 'chat-copy-btn ' + (
            target.tagName === 'PRE' ? 'chat-copy-code' : 'chat-copy-message'
        );
        target.appendChild(btn);
    }
}

function initCopyButtons() {
    var messages = document.getElementById('messages');
    if (!messages || messages.dataset.copyReady === '1') return;
    messages.dataset.copyReady = '1';
    ensureCopyButtons(messages);
    // The observer covers appends, streaming rewrites, and
    // replayed history without touching every insertion path.
    // ensureCopyButtons is idempotent, so its own inserts
    // terminate after one extra callback.
    var observer = new MutationObserver(function() {
        ensureCopyButtons(messages);
    });
    observer.observe(messages, { childList: true, subtree: true });
    messages.addEventListener('click', function(event) {
        var btn = event.target && event.target.closest
            ? event.target.closest('.chat-copy-btn')
            : null;
        if (!btn) return;
        event.preventDefault();
        var source = null;
        if (btn.classList.contains('chat-copy-code')) {
            source = btn.closest('pre');
        } else {
            var bubble = btn.closest('.message-bubble');
            if (bubble) {
                source = bubble.querySelector('.message-content') || bubble;
            }
        }
        if (source) requestCopyText(chatCopySourceText(source), btn);
    });
}

function updateChatScrollbar() {
    var messages = document.getElementById('messages');
    var bar = document.getElementById('chat-scrollbar');
    var thumb = document.getElementById('chat-scrollbar-thumb');
    if (!messages || !bar || !thumb) return;
    var scrollHeight = messages.scrollHeight;
    var clientHeight = messages.clientHeight;
    if (scrollHeight <= clientHeight + 1) {
        bar.style.display = 'none';
        return;
    }
    bar.style.display = 'block';
    var trackHeight = bar.clientHeight;
    var thumbHeight = Math.max(34, Math.round(trackHeight * clientHeight / scrollHeight));
    var maxTop = Math.max(0, trackHeight - thumbHeight);
    var maxScroll = Math.max(1, scrollHeight - clientHeight);
    var top = Math.round(maxTop * messages.scrollTop / maxScroll);
    thumb.style.height = thumbHeight + 'px';
    thumb.style.transform = 'translateY(' + top + 'px)';
}

function scrollMessagesToBottom(force) {
    var messages = document.getElementById('messages');
    if (!messages) return;
    var distance = messages.scrollHeight - messages.scrollTop - messages.clientHeight;
    if (!force && distance >= 40) {
        updateChatScrollbar();
        return;
    }
    messages.scrollTop = messages.scrollHeight;
    updateChatScrollbar();
}

function initChatScrollbar() {
    var messages = document.getElementById('messages');
    var bar = document.getElementById('chat-scrollbar');
    var thumb = document.getElementById('chat-scrollbar-thumb');
    if (!messages || !bar || !thumb || bar.dataset.ready === '1') {
        updateChatScrollbar();
        return;
    }
    bar.dataset.ready = '1';
    messages.addEventListener('scroll', updateChatScrollbar);
    window.addEventListener('resize', updateChatScrollbar);
    bar.addEventListener('mousedown', function(event) {
        if (event.target === thumb) return;
        var rect = bar.getBoundingClientRect();
        var ratio = (event.clientY - rect.top) / Math.max(1, rect.height);
        messages.scrollTop = ratio * (messages.scrollHeight - messages.clientHeight);
        updateChatScrollbar();
    });
    thumb.addEventListener('mousedown', function(event) {
        event.preventDefault();
        var startY = event.clientY;
        var startScroll = messages.scrollTop;
        function onMove(moveEvent) {
            var trackScrollable = Math.max(1, bar.clientHeight - thumb.offsetHeight);
            var contentScrollable = Math.max(1, messages.scrollHeight - messages.clientHeight);
            var delta = moveEvent.clientY - startY;
            messages.scrollTop = startScroll + delta * contentScrollable / trackScrollable;
        }
        function onUp() {
            document.removeEventListener('mousemove', onMove);
            document.removeEventListener('mouseup', onUp);
        }
        document.addEventListener('mousemove', onMove);
        document.addEventListener('mouseup', onUp);
    });
    updateChatScrollbar();
}

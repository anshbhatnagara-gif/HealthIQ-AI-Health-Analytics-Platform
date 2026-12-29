(() => {
    let theme = 'light';
    try {
        const stored = window.localStorage.getItem('healthiq-theme');
        if (stored === 'dark' || stored === 'light') {
            theme = stored;
        }
    } catch {
        theme = 'light';
    }
    document.documentElement.setAttribute('data-theme', theme);
})();

document.querySelectorAll('[data-password-toggle]').forEach((button) => {
    button.addEventListener('click', () => {
        const input = button.parentElement.querySelector('input');
        if (!input) {
            return;
        }

        const showPassword = input.type === 'password';
        input.type = showPassword ? 'text' : 'password';
        button.textContent = showPassword ? 'Hide' : 'Show';
        button.setAttribute(
            'aria-label',
            showPassword ? 'Hide password' : 'Show password',
        );
    });
});

(() => {
    const STORAGE_KEY = 'healthiq-theme';

    const getActiveTheme = () => {
        const attr = document.documentElement.getAttribute('data-theme');
        return attr === 'dark' ? 'dark' : 'light';
    };

    const syncToggleButtons = (theme) => {
        const isDark = theme === 'dark';
        document.querySelectorAll('[data-theme-toggle]').forEach((button) => {
            button.setAttribute('aria-pressed', String(isDark));
            button.setAttribute(
                'aria-label',
                isDark ? 'Switch to light mode' : 'Switch to dark mode',
            );
            const label = button.querySelector('[data-theme-label]');
            if (label) {
                label.textContent = isDark ? 'Dark' : 'Light';
            }
        });
    };

    const applyTheme = (theme) => {
        const normalized = theme === 'dark' ? 'dark' : 'light';
        document.documentElement.setAttribute('data-theme', normalized);
        try {
            window.localStorage.setItem(STORAGE_KEY, normalized);
        } catch {
            // Ignore storage errors in restricted browsing contexts.
        }
        syncToggleButtons(normalized);
        window.dispatchEvent(
            new CustomEvent('healthiq:themechange', {
                detail: { theme: normalized },
            }),
        );
    };

    const initialTheme = getActiveTheme();
    document.documentElement.setAttribute('data-theme', initialTheme);
    syncToggleButtons(initialTheme);

    document.querySelectorAll('[data-theme-toggle]').forEach((button) => {
        button.addEventListener('click', () => {
            const nextTheme = getActiveTheme() === 'dark' ? 'light' : 'dark';
            applyTheme(nextTheme);
        });
    });
})();

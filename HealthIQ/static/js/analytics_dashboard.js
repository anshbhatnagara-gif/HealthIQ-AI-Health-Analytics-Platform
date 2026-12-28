(() => {
    const showChartMessage = (container, message) => {
        container.replaceChildren(document.createTextNode(message));
        container.setAttribute('role', 'status');
    };

    const getActiveTheme = () => (
        document.documentElement.getAttribute('data-theme') === 'dark'
            ? 'dark'
            : 'light'
    );

    const getThemeRelayout = (theme) => {
        if (theme === 'dark') {
            return {
                paper_bgcolor: 'rgba(0,0,0,0)',
                plot_bgcolor: '#162032',
                'font.color': '#e2e8f0',
                'xaxis.gridcolor': '#334155',
                'xaxis.linecolor': '#475569',
                'xaxis.zerolinecolor': '#475569',
                'xaxis.tickfont.color': '#cbd5e1',
                'xaxis.title.font.color': '#e2e8f0',
                'yaxis.gridcolor': '#334155',
                'yaxis.linecolor': '#475569',
                'yaxis.zerolinecolor': '#475569',
                'yaxis.tickfont.color': '#cbd5e1',
                'yaxis.title.font.color': '#e2e8f0',
                'legend.bgcolor': 'rgba(22,32,50,0.85)',
                'legend.font.color': '#e2e8f0',
                'hoverlabel.bgcolor': '#0f172a',
                'hoverlabel.font.color': '#f1f5f9',
            };
        }
        return {
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: '#ffffff',
            'font.color': '#17233c',
            'xaxis.gridcolor': '#e2e8f0',
            'xaxis.linecolor': '#cbd5e1',
            'xaxis.zerolinecolor': '#cbd5e1',
            'xaxis.tickfont.color': '#475569',
            'xaxis.title.font.color': '#17233c',
            'yaxis.gridcolor': '#e2e8f0',
            'yaxis.linecolor': '#cbd5e1',
            'yaxis.zerolinecolor': '#cbd5e1',
            'yaxis.tickfont.color': '#475569',
            'yaxis.title.font.color': '#17233c',
            'legend.bgcolor': 'rgba(255,255,255,0.85)',
            'legend.font.color': '#17233c',
            'hoverlabel.bgcolor': '#ffffff',
            'hoverlabel.font.color': '#17233c',
        };
    };

    const applyThemeToLayout = (baseLayout, theme) => {
        const isDark = theme === 'dark';
        const textColor = isDark ? '#e2e8f0' : '#17233c';
        const tickColor = isDark ? '#cbd5e1' : '#475569';
        const gridColor = isDark ? '#334155' : '#e2e8f0';
        const lineColor = isDark ? '#475569' : '#cbd5e1';
        const layout = Object.assign({}, baseLayout);
        layout.paper_bgcolor = 'rgba(0,0,0,0)';
        layout.plot_bgcolor = isDark ? '#162032' : '#ffffff';
        layout.font = Object.assign({}, baseLayout.font, {
            color: textColor,
        });
        layout.xaxis = Object.assign({}, baseLayout.xaxis, {
            gridcolor: gridColor,
            linecolor: lineColor,
            zerolinecolor: lineColor,
            tickfont: Object.assign({}, baseLayout.xaxis && baseLayout.xaxis.tickfont, {
                color: tickColor,
            }),
            title: Object.assign(
                {},
                typeof (baseLayout.xaxis && baseLayout.xaxis.title) === 'string'
                    ? { text: baseLayout.xaxis.title }
                    : (baseLayout.xaxis && baseLayout.xaxis.title),
                { font: { color: textColor } },
            ),
        });
        layout.yaxis = Object.assign({}, baseLayout.yaxis, {
            gridcolor: gridColor,
            linecolor: lineColor,
            zerolinecolor: lineColor,
            tickfont: Object.assign({}, baseLayout.yaxis && baseLayout.yaxis.tickfont, {
                color: tickColor,
            }),
            title: Object.assign(
                {},
                typeof (baseLayout.yaxis && baseLayout.yaxis.title) === 'string'
                    ? { text: baseLayout.yaxis.title }
                    : (baseLayout.yaxis && baseLayout.yaxis.title),
                { font: { color: textColor } },
            ),
        });
        layout.legend = Object.assign({}, baseLayout.legend, {
            bgcolor: isDark ? 'rgba(22,32,50,0.85)' : 'rgba(255,255,255,0.85)',
            font: { color: textColor },
        });
        layout.hoverlabel = Object.assign({}, baseLayout.hoverlabel, {
            bgcolor: isDark ? '#0f172a' : '#ffffff',
            font: { color: isDark ? '#f1f5f9' : '#17233c' },
        });
        return layout;
    };

    const renderedCharts = [];

    document.querySelectorAll('.analytics-plot[data-chart-data-id]').forEach((container) => {
        if (!window.Plotly) {
            showChartMessage(container, 'Interactive charts could not be loaded. Please try again later.');
            return;
        }

        const chartData = document.getElementById(container.dataset.chartDataId);
        if (!chartData) {
            showChartMessage(container, 'Chart data is unavailable.');
            return;
        }

        let payload;
        try {
            payload = JSON.parse(chartData.textContent);
        } catch {
            showChartMessage(container, 'Chart data could not be read.');
            return;
        }

        const themedLayout = applyThemeToLayout(payload.layout || {}, getActiveTheme());
        window.Plotly.newPlot(
            container,
            payload.data,
            themedLayout,
            payload.config,
        ).then(() => {
            renderedCharts.push(container);
        }).catch(() => {
            showChartMessage(container, 'This chart could not be displayed.');
        });
    });

    window.addEventListener('healthiq:themechange', (event) => {
        if (!window.Plotly || !window.Plotly.relayout) {
            return;
        }
        const theme = event && event.detail && event.detail.theme === 'dark'
            ? 'dark'
            : 'light';
        const relayout = getThemeRelayout(theme);
        renderedCharts.forEach((container) => {
            window.Plotly.relayout(container, relayout).catch(() => { });
        });
    });
})();

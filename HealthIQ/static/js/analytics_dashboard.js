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

    const getThemeRelayout = (theme, hasYAxis2) => {
        const isDark = theme === 'dark';
        const textColor = isDark ? '#e2e8f0' : '#17233c';
        const tickColor = isDark ? '#cbd5e1' : '#475569';
        const gridColor = isDark ? '#334155' : '#e2e8f0';
        const lineColor = isDark ? '#475569' : '#cbd5e1';
        const relayout = {
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: isDark ? '#162032' : '#ffffff',
            'font.color': textColor,
            'xaxis.gridcolor': gridColor,
            'xaxis.linecolor': lineColor,
            'xaxis.zerolinecolor': lineColor,
            'xaxis.tickfont.color': tickColor,
            'xaxis.title.font.color': textColor,
            'yaxis.gridcolor': gridColor,
            'yaxis.linecolor': lineColor,
            'yaxis.zerolinecolor': lineColor,
            'yaxis.tickfont.color': tickColor,
            'yaxis.title.font.color': textColor,
            'legend.bgcolor': isDark ? 'rgba(22,32,50,0.85)' : 'rgba(255,255,255,0.85)',
            'legend.font.color': textColor,
            'hoverlabel.bgcolor': isDark ? '#0f172a' : '#ffffff',
            'hoverlabel.font.color': isDark ? '#f1f5f9' : '#17233c',
        };
        if (hasYAxis2) {
            relayout['yaxis2.linecolor'] = lineColor;
            relayout['yaxis2.zerolinecolor'] = lineColor;
            relayout['yaxis2.tickfont.color'] = tickColor;
            relayout['yaxis2.title.font.color'] = textColor;
        }
        return relayout;
    };

    const styleAxis = (axis, { gridColor, lineColor, tickColor, textColor, includeGrid }) => {
        const styled = Object.assign({}, axis, {
            linecolor: lineColor,
            zerolinecolor: lineColor,
            tickfont: Object.assign({}, axis && axis.tickfont, {
                color: tickColor,
            }),
            title: Object.assign(
                {},
                typeof (axis && axis.title) === 'string'
                    ? { text: axis.title }
                    : (axis && axis.title),
                { font: { color: textColor } },
            ),
        });
        if (includeGrid) {
            styled.gridcolor = gridColor;
        }
        return styled;
    };

    const applyThemeToLayout = (baseLayout, theme) => {
        const isDark = theme === 'dark';
        const palette = {
            textColor: isDark ? '#e2e8f0' : '#17233c',
            tickColor: isDark ? '#cbd5e1' : '#475569',
            gridColor: isDark ? '#334155' : '#e2e8f0',
            lineColor: isDark ? '#475569' : '#cbd5e1',
        };
        const layout = Object.assign({}, baseLayout);
        layout.paper_bgcolor = 'rgba(0,0,0,0)';
        layout.plot_bgcolor = isDark ? '#162032' : '#ffffff';
        layout.font = Object.assign({}, baseLayout.font, {
            color: palette.textColor,
        });
        layout.xaxis = styleAxis(baseLayout.xaxis, Object.assign({ includeGrid: true }, palette));
        layout.yaxis = styleAxis(baseLayout.yaxis, Object.assign({ includeGrid: true }, palette));
        if (baseLayout.yaxis2) {
            layout.yaxis2 = styleAxis(baseLayout.yaxis2, Object.assign({ includeGrid: false }, palette));
        }
        layout.legend = Object.assign({}, baseLayout.legend, {
            bgcolor: isDark ? 'rgba(22,32,50,0.85)' : 'rgba(255,255,255,0.85)',
            font: { color: palette.textColor },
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

        if (!payload || !Array.isArray(payload.data)) {
            showChartMessage(container, 'Chart data is unavailable.');
            return;
        }

        const baseLayout = payload.layout || {};
        const hasYAxis2 = Boolean(baseLayout.yaxis2);
        const themedLayout = applyThemeToLayout(baseLayout, getActiveTheme());
        window.Plotly.newPlot(
            container,
            payload.data,
            themedLayout,
            payload.config,
        ).then(() => {
            renderedCharts.push({ container, hasYAxis2 });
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
        renderedCharts.forEach(({ container, hasYAxis2 }) => {
            const relayout = getThemeRelayout(theme, hasYAxis2);
            window.Plotly.relayout(container, relayout).catch(() => { });
        });
    });
})();

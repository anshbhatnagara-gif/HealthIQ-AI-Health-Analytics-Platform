(() => {
    const showChartMessage = (container, message) => {
        container.replaceChildren(document.createTextNode(message));
        container.setAttribute('role', 'status');
    };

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

        window.Plotly.newPlot(
            container,
            payload.data,
            payload.layout,
            payload.config,
        ).catch(() => {
            showChartMessage(container, 'This chart could not be displayed.');
        });
    });
})();

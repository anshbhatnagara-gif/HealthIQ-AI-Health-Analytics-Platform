document.querySelectorAll('.health-record-form').forEach((form) => {
    const typeSelect = form.querySelector('[name="record_type"]');
    const unitSelect = form.querySelector('[name="unit"]');
    const conditionalFields = form.querySelectorAll('[data-record-types]');
    const unitChoices = {
        blood_pressure: [['mmHg', 'mmHg']],
        heart_rate: [['BPM', 'BPM']],
        blood_glucose: [['mg/dL', 'mg/dL']],
        body_temperature: [['°C', '°C'], ['°F', '°F']],
    };

    const updateFields = () => {
        const recordType = typeSelect.value;
        conditionalFields.forEach((container) => {
            const visible = container.dataset.recordTypes.split(' ').includes(recordType);
            container.hidden = !visible;
            if (!visible) {
                container.querySelector('input').value = '';
            }
        });

        const choices = unitChoices[recordType] || [];
        const selected = choices.some(([value]) => value === unitSelect.value)
            ? unitSelect.value
            : choices[0]?.[0];
        unitSelect.replaceChildren(
            ...choices.map(([value, label]) => {
                const option = document.createElement('option');
                option.value = value;
                option.textContent = label;
                option.selected = value === selected;
                return option;
            }),
        );
    };

    typeSelect.addEventListener('change', updateFields);
    updateFields();
});

// app.js - Logic for Premium UI Dashboard

document.addEventListener('DOMContentLoaded', () => {
    
    // 1. Mock Data Injection
    const mockRuns = [
        { model: "RandomForestClassifier", experiment: "classification-benchmarks", accuracy: "0.9572", stage: "Production", status: "Finished" },
        { model: "GradientBoostingClassifier", experiment: "classification-benchmarks", accuracy: "0.9410", stage: "Staging", status: "Finished" },
        { model: "LogisticRegression", experiment: "classification-benchmarks", accuracy: "0.8920", stage: "None", status: "Finished" },
        { model: "SVC (kernel=rbf)", experiment: "classification-benchmarks", accuracy: "0.9250", stage: "None", status: "Finished" },
        { model: "XGBClassifier", experiment: "hpo-random-forest", accuracy: "N/A", stage: "None", status: "Failed" }
    ];

    // 2. Render Leaderboard
    const tbody = document.getElementById('leaderboard-body');
    
    mockRuns.forEach((run, idx) => {
        const row = document.createElement('tr');
        
        // Staggered animation wrapper for rows
        row.style.animation = `fadeIn 0.5s ease-out ${(idx * 0.1) + 0.6}s backwards`;
        
        let stageBadge = `<span class="badge">None</span>`;
        if (run.stage === "Production") stageBadge = `<span class="badge prod"><i class="fa-solid fa-rocket"></i> Prod</span>`;
        if (run.stage === "Staging") stageBadge = `<span class="badge staging">Staging</span>`;
        
        let statusBadge = `<span class="badge success"><i class="fa-solid fa-check"></i> ${run.status}</span>`;
        if (run.status === "Failed") statusBadge = `<span class="badge failed"><i class="fa-solid fa-xmark"></i> ${run.status}</span>`;

        row.innerHTML = `
            <td><strong>${run.model}</strong></td>
            <td>${run.experiment}</td>
            <td style="font-family: monospace;">${run.accuracy}</td>
            <td>${stageBadge}</td>
            <td>${statusBadge}</td>
        `;
        tbody.appendChild(row);
    });

    // 3. Dynamic bar chart interactions
    const bars = document.querySelectorAll('.bar');
    const metricSelect = document.getElementById('metric-select');

    metricSelect.addEventListener('change', (e) => {
        // Randomize bar heights on select to simulate data fetching
        bars.forEach((bar, index) => {
            const newHeight = Math.floor(Math.random() * 60) + 40; // between 40 and 100
            
            // Retrigger animation by removing and adding class
            bar.style.animation = 'none';
            bar.offsetHeight; /* trigger reflow */
            bar.style.animation = `growUp 0.8s ease-out ${index * 0.05}s backwards`;
            bar.style.height = `${newHeight}%`;
        });
    });

    // Animate KPI Updates
    const animateValue = (id, start, end, duration) => {
        const obj = document.getElementById(id);
        let startTimestamp = null;
        const step = (timestamp) => {
            if (!startTimestamp) startTimestamp = timestamp;
            const progress = Math.min((timestamp - startTimestamp) / duration, 1);
            obj.innerHTML = Math.floor(progress * (end - start) + start);
            if (progress < 1) {
                window.requestAnimationFrame(step);
            }
        };
        window.requestAnimationFrame(step);
    }
    
    // Trigger KPI count up on load
    setTimeout(() => {
        animateValue("active-runs-val", 0, 24, 1500);
        animateValue("prod-models-val", 0, 8, 1000);
        animateValue("alerts-val", 0, 2, 500);
    }, 200);

});

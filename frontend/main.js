const state = {
    ws: null,
    history: [],
    obsLabels: ["Queue", "Solar", "Wind", "Carbon", "Price", "Battery"],
    obsMaxes: [200.0, 10.0, 10.0, 6.0, 600.0, 50.0],
    xaiLabels: ["Queue", "Solar", "Wind", "Carbon", "Price", "Battery", "F_Solar_1h", "F_Wind_1h", "F_Price_1h", "F_Solar_2h", "F_Wind_2h", "F_Price_2h", "F_Solar_3h", "F_Wind_3h", "F_Price_3h"],
    xaiMaxes: [200.0, 10.0, 10.0, 6.0, 600.0, 50.0, 10.0, 10.0, 600.0, 10.0, 10.0, 600.0, 10.0, 10.0, 600.0],
    currentProfile: "Standard",
    config: {
        profile: "Standard",
        weights: [1.0, 0.5, 0.2, 0.1, 0.3, 0.5],
        speed_ms: 100
    }
};

function connectWS() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    state.ws = new WebSocket(`${protocol}//${window.location.host}/ws`);

    state.ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        handleWSMessage(data);
    };

    state.ws.onclose = () => {
        console.log("WS closed, retrying...");
        setTimeout(connectWS, 2000);
    };
}

function handleWSMessage(data) {
    switch (data.type) {
        case "init":
            updateLiveState(data.obs);
            updateConfigUI(data.config);
            break;
        case "update":
            updateUI(data);
            break;
        case "reset":
            clearChart();
            updateLiveState(data.obs);
            document.getElementById('agent-status-text').innerText = "Agent Idle";
            document.getElementById('agent-status-dot').classList.remove('active');
            break;
        case "terminated":
            document.getElementById('agent-status-text').innerText = "Simulation Finished";
            document.getElementById('agent-status-dot').classList.remove('active');
            break;
    }
}

function updateLiveState(obs) {
    if (!obs) return;
    const labels = ["queue", "solar", "wind", "carbon", "price", "battery"];
    labels.forEach((label, i) => {
        const val = obs[i];
        const max = state.obsMaxes[i];
        const pct = Math.min(100, Math.max(0, (val / max) * 100));
        
        document.getElementById(`obs-${label}-bar`).style.width = `${pct}%`;
        document.getElementById(`obs-${label}-val`).innerText = val.toFixed(1);
    });
}

function updateUI(data) {
    const { step, obs, info, reward, history_summary } = data;
    
    // Status
    document.getElementById('agent-status-text').innerText = "PPO Agent Live";
    document.getElementById('agent-status-dot').classList.add('active');
    document.getElementById('step-info').innerText = `STEP ${step} / 400 · ${state.currentProfile} Profile`;

    // Live State
    updateLiveState(obs);

    // Metrics
    updateMetric('queue', info.queue_size.toFixed(1));
    updateMetric('battery', info.battery_charged > 0 ? info.battery_charged.toFixed(1) : (-info.battery_discharged).toFixed(1), true);
    updateMetric('price', `$${Math.round(info.price)}`);
    updateMetric('revenue', `$${history_summary.total_revenue.toFixed(2)}`);
    updateMetric('stability', `${(history_summary.total_stability / (step + 1) * 20).toFixed(1)}%`);

    // Forecast
    updateForecast(obs.slice(6));

    // Energy Flow
    updateEnergyFlow(info);

    // Impact
    const carbonSaved = history_summary.total_carbon_avoided;
    const carbonBaseline = history_summary.baseline_carbon;
    const carbonPct = carbonBaseline > 0 ? (carbonSaved / carbonBaseline) * 100 : 0;
    document.getElementById('carbon-saved').innerText = carbonSaved.toFixed(2);
    document.getElementById('carbon-progress').style.width = `${Math.min(100, carbonPct)}%`;
    document.getElementById('carbon-pct').innerText = `${carbonPct.toFixed(1)}% saved`;
    document.getElementById('trees-badge').innerText = `🌳 ${(carbonSaved / 0.05).toFixed(1)} trees equivalent`;

    // XAI
    updateXAI(obs);

    // Chart
    addChartBar(info, step);

    // Agent Insight
    updateInsight(info);
}

function updateMetric(id, val, isDelta = false) {
    document.getElementById(`metric-${id}`).innerText = val;
    // Simple delta logic for simulation
    const deltaEl = document.getElementById(`delta-${id}`);
    if (deltaEl && !isDelta) {
        // Just decoration for now or could track prev state
    }
}

function updateForecast(fObs) {
    const container = document.getElementById('forecast-container');
    // Keep agent insight, clear hours
    const insights = container.querySelector('div:last-child').cloneNode(true);
    container.innerHTML = '';
    
    for (let i = 0; i < 3; i++) {
        const h = i + 1;
        const solar = fObs[i*3].toFixed(1);
        const wind = fObs[i*3 + 1].toFixed(1);
        const price = fObs[i*3 + 2].toFixed(0);
        
        const hourDiv = document.createElement('div');
        hourDiv.className = 'forecast-hour';
        hourDiv.innerHTML = `
            <div class="fh-label">+${h} hr</div>
            <div class="fh-solar">☀ ${solar}</div>
            <div class="fh-wind">~ ${wind}</div>
            <div class="fh-price" style="color:${price > 300 ? 'var(--danger)' : 'var(--accent)'}">$${price}</div>
        `;
        container.appendChild(hourDiv);
        if (i < 2) {
            const div = document.createElement('div');
            div.className = 'fh-divider';
            container.appendChild(div);
        }
    }
    container.appendChild(insights);
}

function updateEnergyFlow(info) {
    const container = document.getElementById('energy-flow');
    container.innerHTML = `
        <div class="flow-node"><div class="flow-circle fn-green">${info.renewable_used.toFixed(1)}</div><div class="flow-label">Solar/Wind</div></div>
        <div style="font-size:14px;color:var(--muted)">→</div>
        <div class="flow-node"><div class="flow-circle fn-blue">${info.grid_used.toFixed(1)}</div><div class="flow-label">Grid</div></div>
        <div style="font-size:14px;color:var(--muted)">→</div>
        <div class="flow-node"><div class="flow-circle fn-white">${info.tasks_processed.toFixed(1)}</div><div class="flow-label">Tasks</div></div>
        <div style="font-size:14px;color:var(--muted)">→</div>
        <div class="flow-node"><div class="flow-circle fn-cyan">${info.battery_charged > 0 ? info.battery_charged.toFixed(1) : info.battery_discharged.toFixed(1)}</div><div class="flow-label">Battery</div></div>
        <div style="font-size:14px;color:var(--muted)">→</div>
        <div class="flow-node"><div class="flow-circle fn-gold">${info.sold_to_grid.toFixed(1)}</div><div class="flow-label">Export</div></div>
    `;

    const reasonEl = document.getElementById('flow-reasoning');
    if (info.battery_discharged > 0) {
        reasonEl.innerHTML = `Agent discharged <span style="color:var(--accent)">${info.battery_discharged.toFixed(1)} units</span> to avoid peak cost · Profit: <span style="color:var(--accent3)">$${info.revenue.toFixed(2)}</span>`;
    } else {
        reasonEl.innerHTML = `Agent processed <span style="color:var(--accent)">${info.tasks_processed.toFixed(1)} tasks</span> · Grid use: <span style="color:var(--danger)">${info.grid_used.toFixed(1)}</span> · CO2: ${info.carbon_emission.toFixed(2)}`;
    }
}

function updateXAI(obs) {
    const container = document.getElementById('xai-container');
    container.innerHTML = '';
    
    const influences = obs.map((val, i) => Math.abs(val / state.xaiMaxes[i]));
    const sum = influences.reduce((a, b) => a + b, 0);
    const normalized = influences.map(v => v / (sum || 1));
    
    const sorted = normalized.map((v, i) => ({ label: state.xaiLabels[i], val: v }))
                   .sort((a, b) => b.val - a.val)
                   .slice(0, 7);

    sorted.forEach((item, i) => {
        const row = document.createElement('div');
        row.className = 'xai-row';
        const color = i === 0 ? 'var(--danger)' : i < 3 ? 'var(--accent2)' : 'var(--muted)';
        row.innerHTML = `
            <span class="xai-name">${item.label}</span>
            <div class="xai-track"><div class="xai-fill" style="width:${item.val * 300}%;background:${color}"></div></div>
        `;
        container.appendChild(row);
    });

    document.getElementById('top-driver').innerText = sorted[0].label;
    document.getElementById('top-driver').style.color = 'var(--danger)';
}

function addChartBar(info, step) {
    const container = document.getElementById('chart-bars');
    const g = document.createElement('div');
    g.className = 'bar-group';
    
    // 1. Add Queue Background (Scaled to 200 max)
    const queueH = Math.min(100, (info.queue_size / 200) * 100);
    const qbg = document.createElement('div');
    qbg.className = 'bar-queue-bg';
    qbg.style.height = `${queueH}%`;
    g.appendChild(qbg);

    if (info.is_extreme_weather) {
        const s = document.createElement('div');
        s.className = 'bar-seg';
        s.style.cssText = `height:100%;margin-top:auto;background:rgba(255,79,79,0.25);`;
        g.appendChild(s);
    } else {
        const total = info.renewable_used + info.grid_used + info.battery_discharged;
        const h = Math.min(100, (total / 30) * 100); // Scale to 30 units
        
        const segments = [
            { val: info.renewable_used, color: 'var(--accent)' },
            { val: info.battery_discharged, color: '#14C8E6' },
            { val: info.grid_used, color: 'var(--accent3)' }
        ];

        segments.forEach(seg => {
            if (seg.val > 0) {
                const s = document.createElement('div');
                s.className = 'bar-seg';
                s.style.cssText = `height:${(seg.val / total) * h}%;background:${seg.color};opacity:0.85;`;
                g.appendChild(s);
            }
        });

        // 2. Add Price Dot (Market Status) - Scaled to 600 max
        const priceY = Math.min(100, (info.price / 600) * 100);
        const pdot = document.createElement('div');
        pdot.className = 'price-dot';
        pdot.style.bottom = `${priceY}%`;
        g.appendChild(pdot);
    }
    container.appendChild(g);
    container.scrollLeft = container.scrollWidth;
    document.getElementById('chart-t-end').innerText = `t=${step}`;
}

function clearChart() {
    document.getElementById('chart-bars').innerHTML = '';
}

function updateInsight(info) {
    const el = document.getElementById('agent-insight');
    if (info.price > 400) el.innerText = "Critical price spike detected! Maximizing discharge and prioritizing local storage.";
    else if (info.renewable_used > 5) el.innerText = "High renewable yield. Charging battery and exporting surplus energy.";
    else if (info.queue_size > 150) el.innerText = "Workload queue critical. Using grid power to avoid delay penalties.";
    else el.innerText = "Stable operations. Optimizing for long-term carbon avoidance.";
}

function updateConfigUI(config) {
    if (config.profile) {
        state.currentProfile = config.profile;
        document.querySelectorAll('.scenario-btn').forEach(btn => {
            btn.classList.toggle('active', btn.dataset.profile === config.profile);
        });
    }
    if (config.weights) {
        document.querySelectorAll('.weight-slider').forEach((slider, i) => {
            // Mapping UI to config indices
            const val = config.weights[slider.dataset.idx];
            slider.value = val * 70; // Map 0-2 back to 0-140 approx
            slider.nextElementSibling.innerText = val.toFixed(1);
        });
    }
}

// Event Listeners
document.getElementById('btn-start').onclick = () => fetch('/simulation/start', { method: 'POST' });
document.getElementById('btn-stop').onclick = () => fetch('/simulation/stop', { method: 'POST' });
document.getElementById('btn-reset').onclick = () => fetch('/simulation/reset', { method: 'POST' });
document.getElementById('btn-storm').onclick = () => fetch('/simulation/trigger-storm', { method: 'POST' });

document.querySelectorAll('.scenario-btn').forEach(btn => {
    btn.onclick = () => {
        state.currentProfile = btn.dataset.profile;
        updateConfig();
    };
});

document.querySelectorAll('.weight-slider').forEach(slider => {
    slider.oninput = () => {
        slider.nextElementSibling.innerText = (slider.value / 70).toFixed(1);
    };
    slider.onchange = () => updateConfig();
});

document.getElementById('speed-slider').onchange = () => updateConfig();

function updateConfig() {
    const weights = [1.0, 0.5, 0.2, 0.1, 0.3, 0.5]; // Default
    document.querySelectorAll('.weight-slider').forEach(slider => {
        weights[parseInt(slider.dataset.idx)] = parseFloat(slider.value / 70);
    });

    const config = {
        profile: state.currentProfile,
        weights: weights,
        speed_ms: parseInt(document.getElementById('speed-slider').value),
        model_backend: "random"
    };
    
    fetch('/simulation/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config)
    }).then(() => {
        document.getElementById('agent-status-text').innerText = "Config updated. Restart needed.";
    });
}

// Init
window.onload = connectWS;

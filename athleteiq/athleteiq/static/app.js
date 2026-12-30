// Step navigation
let currentStep = 1;

function goStep(n) {
  document.getElementById(`step-${currentStep}`).classList.add('hidden');
  document.getElementById(`step-${n}`).classList.remove('hidden');

  // Update step dots
  for (let i = 1; i <= 3; i++) {
    const dot = document.getElementById(`step-dot-${i}`);
    dot.classList.remove('active', 'done');
    if (i === n) dot.classList.add('active');
    else if (i < n) dot.classList.add('done');
  }
  currentStep = n;
}

// Keep slider track fill in sync
document.querySelectorAll('input[type=range]').forEach(slider => {
  function updateFill() {
    const min = +slider.min, max = +slider.max, val = +slider.value;
    const pct = ((val - min) / (max - min)) * 100;
    slider.style.setProperty('--pct', pct + '%');
  }
  slider.addEventListener('input', updateFill);
  updateFill();
});

// Form submit
document.getElementById('athlete-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const form = e.target;
  const btn = document.getElementById('predict-btn');
  const btnText = document.getElementById('btn-text');
  const spinner = document.getElementById('spinner');

  btn.disabled = true;
  btnText.textContent = 'Analyzing...';
  spinner.classList.remove('hidden');

  const fd = new FormData(form);
  const data = {
    Age: +fd.get('Age'),
    Height_cm: +fd.get('Height_cm'),
    Weight_kg: +fd.get('Weight_kg'),
    Training_Intensity: +fd.get('Training_Intensity'),
    Training_Hours_Per_Week: +fd.get('Training_Hours_Per_Week'),
    Recovery_Days_Per_Week: +fd.get('Recovery_Days_Per_Week'),
    Match_Count_Per_Week: +fd.get('Match_Count_Per_Week'),
    Rest_Between_Events_Days: +fd.get('Rest_Between_Events_Days'),
    Fatigue_Score: +fd.get('Fatigue_Score'),
    Performance_Score: +fd.get('Performance_Score'),
    Team_Contribution_Score: +fd.get('Team_Contribution_Score'),
    Load_Balance_Score: +fd.get('Load_Balance_Score'),
    ACL_Risk_Score: +fd.get('ACL_Risk_Score'),
    Gender: fd.get('Gender'),
    Position: fd.get('Position'),
  };

  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    });
    if (!res.ok) {
      alert('Some values are outside the range the model was trained on. Please check them.');
      return;
    }
    const result = await res.json();
    displayResult(result);
  } catch (err) {
    alert('Could not connect to the server. Make sure the FastAPI backend is running.');
    console.error(err);
  } finally {
    btn.disabled = false;
    btnText.textContent = 'Analyze Injury Risk';
    spinner.classList.add('hidden');
  }
});

function displayResult(r) {
  document.getElementById('result-empty').classList.add('hidden');
  const content = document.getElementById('result-content');
  content.classList.remove('hidden');

  // Gauge
  const pct = r.risk_pct;
  const circumference = 251;
  const filled = (pct / 100) * circumference;
  const dashoffset = circumference - filled;
  const fill = document.getElementById('gauge-fill');
  fill.style.strokeDashoffset = circumference; // reset
  setTimeout(() => {
    fill.style.transition = 'stroke-dashoffset 1s cubic-bezier(0.16, 1, 0.3, 1)';
    fill.style.strokeDashoffset = dashoffset;
  }, 50);

  // Needle: rotate from -90 to +90 degrees based on pct
  const angle = -90 + (pct / 100) * 180;
  const needle = document.getElementById('gauge-needle');
  needle.style.transition = 'none';
  needle.setAttribute('transform', 'rotate(-90, 100, 100)');
  setTimeout(() => {
    needle.style.transition = 'transform 1s cubic-bezier(0.16, 1, 0.3, 1)';
    needle.setAttribute('transform', `rotate(${angle}, 100, 100)`);
  }, 50);

  // Gauge pct color
  const pctEl = document.getElementById('gauge-pct');
  pctEl.textContent = Math.round(pct) + ' / 100';
  pctEl.style.color = r.color === 'green' ? 'var(--accent)' : r.color === 'amber' ? 'var(--amber)' : 'var(--danger)';

  document.getElementById('gauge-label').textContent = 'Injury Risk Score';

  // Badge
  const badge = document.getElementById('risk-badge');
  badge.textContent = r.risk_level + ' Risk';
  badge.className = 'risk-badge ' + r.color;

  // Stats
  document.getElementById('stat-pred').textContent = r.prediction === 1 ? '🔴 At Risk' : '🟢 Safe';
  document.getElementById('stat-conf').textContent = Math.round(pct) + ' / 100';
  document.getElementById('stat-level').textContent = r.risk_level;

  // Factors
  const list = document.getElementById('factors-list');
  list.innerHTML = '';
  const maxAbs = Math.max(...r.top_factors.map(f => Math.abs(f.contribution)));

  r.top_factors.forEach(f => {
    const barWidth = maxAbs > 0 ? (Math.abs(f.contribution) / maxAbs) * 100 : 0;
    list.innerHTML += `
      <div class="factor-bar">
        <div class="factor-meta">
          <span class="factor-name">${f.feature}</span>
          <span class="factor-val ${f.direction}">${f.direction === 'risk' ? '▲ Risk' : '▼ Protective'}</span>
        </div>
        <div class="factor-track">
          <div class="factor-fill ${f.direction}" style="width: 0%" data-w="${barWidth.toFixed(1)}%"></div>
        </div>
      </div>
    `;
  });

  // Animate bars after render
  setTimeout(() => {
    document.querySelectorAll('.factor-fill').forEach(bar => {
      bar.style.width = bar.dataset.w;
    });
  }, 100);

  // Advice
  const adviceBox = document.getElementById('advice-box');
  adviceBox.style.borderColor = r.color === 'green' ? 'rgba(0,229,160,0.25)' : r.color === 'amber' ? 'rgba(255,179,71,0.25)' : 'rgba(255,87,87,0.25)';
  document.getElementById('advice-text').textContent = r.advice;

  // Scroll result into view on mobile
  if (window.innerWidth <= 700) {
    document.getElementById('result-panel').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

function resetForm() {
  document.getElementById('result-empty').classList.remove('hidden');
  document.getElementById('result-content').classList.add('hidden');
  goStep(1);
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

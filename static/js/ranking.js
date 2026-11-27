/**
 * Módulo de Filtragem, Deduplicação e Ranqueamento em Tempo Real (Ambiente Local).
 * Compatível com navegador (window.RankingEngine) e Node.js (module.exports) para testes unitários.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.RankingEngine = api;
  }
})(typeof window !== 'undefined' ? window : null, function () {
  function formatDurationMs(ms) {
    if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return '--';
    const val = Number(ms);
    if (val >= 10000) return `${(val / 1000).toFixed(2)} s`;
    if (val >= 1000) return `${(val / 1000).toFixed(2)} s (${Math.round(val)} ms)`;
    return `${val.toFixed(1)} ms`;
  }

  function pickTierMetric(taskTiers, tierPref = 'wasm') {
    if (!taskTiers || typeof taskTiers !== 'object') return null;
    if (tierPref === 'best') {
      let best = null;
      for (const tierName of ['webgpu', 'wasm', 'webgl']) {
        const blk = taskTiers[tierName];
        if (blk && blk.status === 'supported' && typeof blk.meanMs === 'number') {
          if (!best || blk.meanMs < best.meanMs) {
            best = { ...blk, tierUsed: tierName };
          }
        }
      }
      return best;
    }
    const blk = taskTiers[tierPref];
    if (blk && blk.status === 'supported' && typeof blk.meanMs === 'number') {
      return { ...blk, tierUsed: tierPref };
    }
    return null;
  }

  function extractPrimaryMetric(entry, examType = 'neuro_3d', tierPref = 'wasm') {
    const tiers = entry && entry.tiers ? entry.tiers : {};
    if (examType === 'composite') {
      const cxr = pickTierMetric(tiers.thorax_2d, tierPref);
      const skin = pickTierMetric(tiers.skin_2d, tierPref);
      const neuro = pickTierMetric(tiers.neuro_3d, tierPref);
      if (!cxr || !skin || !neuro) return null;
      const totalMs = Number((cxr.meanMs + skin.meanMs + neuro.meanMs).toFixed(1));
      const skinOk = skin.parityTotal ? skin.parityMatch === skin.parityTotal : true;
      const neuroOk = neuro.parityTotal ? neuro.parityMatch === neuro.parityTotal : true;
      return {
        meanMs: totalMs,
        stdMs: null,
        minMs: null,
        maxMs: null,
        compileMs: Number(((cxr.compileMs || 0) + (skin.compileMs || 0) + (neuro.compileMs || 0)).toFixed(1)),
        tierUsed: neuro.tierUsed || tierPref,
        parityOk: Boolean(skinOk && neuroOk),
        parityLabel: (skin.parityTotal && neuro.parityTotal)
          ? `Pele ${skin.parityMatch}/${skin.parityTotal} • Neuro ${neuro.parityMatch}/${neuro.parityTotal}`
          : '3/3 concluídos',
      };
    }

    const picked = pickTierMetric(tiers[examType], tierPref);
    if (!picked) return null;
    let parityOk = true;
    let parityLabel = `${picked.casesCount || picked.runs || 1} exec.`;
    if (typeof picked.parityMatch === 'number' && typeof picked.parityTotal === 'number') {
      parityOk = picked.parityMatch === picked.parityTotal;
      parityLabel = `${picked.parityMatch}/${picked.parityTotal}`;
    }
    return {
      ...picked,
      parityOk,
      parityLabel,
    };
  }

  function filterAndRankEntries(entries, filters = {}) {
    const {
      examType = 'neuro_3d',
      tier = 'wasm',
      dataset = 'tiers',
      browser = 'all',
      deviceClass = 'all',
      suiteMode = 'all',
      dedupe = 'best_per_device_browser',
      search = '',
      parityOnly = false,
      sortSlowest = false,
    } = filters;

    const q = String(search || '').trim().toLowerCase();

    let candidates = (Array.isArray(entries) ? entries : []).filter((e) => {
      if (dataset !== 'all' && e.datasetPreset !== dataset) return false;
      if (browser !== 'all' && String(e.browserName || '').toLowerCase() !== browser.toLowerCase()) return false;
      if (deviceClass !== 'all' && e.deviceClass !== deviceClass) return false;
      if (suiteMode !== 'all' && e.suiteMode !== suiteMode) return false;
      if (q) {
        const hay = [
          e.deviceLabel,
          e.clientDevice,
          e.browserName,
          e.gpuRenderer,
          e.filename,
        ].join(' ').toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const withMetrics = [];
    for (const e of candidates) {
      const m = extractPrimaryMetric(e, examType, tier);
      if (!m) continue;
      if (parityOnly && !m.parityOk) continue;
      withMetrics.push({ ...e, primaryMetric: m, runCountInGroup: 1 });
    }

    let finalList = withMetrics;
    if (dedupe === 'best_per_device_browser' || dedupe === 'latest_per_device_browser') {
      const grouped = new Map();
      const countMap = new Map();
      for (const item of withMetrics) {
        const key = `${String(item.deviceLabel || '').toLowerCase()}__${String(item.browserName || '').toLowerCase()}__${item.datasetPreset}`;
        countMap.set(key, (countMap.get(key) || 0) + 1);
        const existing = grouped.get(key);
        if (!existing) {
          grouped.set(key, item);
        } else if (dedupe === 'best_per_device_browser') {
          if (item.primaryMetric.meanMs < existing.primaryMetric.meanMs) {
            grouped.set(key, item);
          }
        } else {
          if ((item.mtimeEpoch || 0) > (existing.mtimeEpoch || 0)) {
            grouped.set(key, item);
          }
        }
      }
      finalList = Array.from(grouped.entries()).map(([key, item]) => ({
        ...item,
        runCountInGroup: countMap.get(key) || 1,
      }));
    }

    finalList.sort((a, b) => {
      const diff = a.primaryMetric.meanMs - b.primaryMetric.meanMs;
      return sortSlowest ? -diff : diff;
    });

    return finalList;
  }

  function computeSummaryStats(rankedEntries) {
    if (!rankedEntries || rankedEntries.length === 0) {
      return { count: 0, leader: null, medianMs: null, minMs: null, maxMs: null, parityVerifiedCount: 0, parityApplicableCount: 0 };
    }
    const vals = rankedEntries.map((r) => r.primaryMetric.meanMs).sort((a, b) => a - b);
    const mid = Math.floor(vals.length / 2);
    const medianMs = vals.length % 2 === 1 ? vals[mid] : Number(((vals[mid - 1] + vals[mid]) / 2).toFixed(1));
    let parityVerified = 0;
    let parityApplicable = 0;
    for (const r of rankedEntries) {
      if (typeof r.primaryMetric.parityTotal === 'number' || r.primaryMetric.parityLabel.includes('/')) {
        parityApplicable++;
        if (r.primaryMetric.parityOk) parityVerified++;
      }
    }
    const fastest = rankedEntries.reduce((best, cur) => (cur.primaryMetric.meanMs < best.primaryMetric.meanMs ? cur : best), rankedEntries[0]);
    return {
      count: rankedEntries.length,
      leader: fastest,
      medianMs,
      minMs: vals[0],
      maxMs: vals[vals.length - 1],
      parityVerifiedCount: parityVerified,
      parityApplicableCount: parityApplicable,
    };
  }

  function escapeHtml(str) {
    return String(str == null ? '' : str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function initRankingPage() {
    if (typeof document === 'undefined' || !document.getElementById('rankingTbody')) return;

    const els = {
      examType: document.getElementById('filterExamType'),
      tier: document.getElementById('filterTier'),
      dataset: document.getElementById('filterDataset'),
      browser: document.getElementById('filterBrowser'),
      deviceClass: document.getElementById('filterDeviceClass'),
      mode: document.getElementById('filterMode'),
      dedupe: document.getElementById('filterDedupe'),
      search: document.getElementById('filterSearch'),
      parityOnly: document.getElementById('chkParityOnly'),
      sortSlowest: document.getElementById('chkSortSlowest'),
      btnToggleLive: document.getElementById('btnToggleLive'),
      btnRefreshNow: document.getElementById('btnRefreshNow'),
      liveDot: document.getElementById('liveDot'),
      liveStatusText: document.getElementById('liveStatusText'),
      newToast: document.getElementById('newArrivalToast'),
      lastUpdateMeta: document.getElementById('lastUpdateMeta'),
      kpiCount: document.getElementById('kpiCount'),
      kpiCountSub: document.getElementById('kpiCountSub'),
      kpiLeaderVal: document.getElementById('kpiLeaderVal'),
      kpiLeaderSub: document.getElementById('kpiLeaderSub'),
      kpiMedianVal: document.getElementById('kpiMedianVal'),
      kpiMedianSub: document.getElementById('kpiMedianSub'),
      kpiParityVal: document.getElementById('kpiParityVal'),
      kpiParitySub: document.getElementById('kpiParitySub'),
      chartTitle: document.getElementById('chartTitle'),
      chartSubtitle: document.getElementById('chartSubtitle'),
      barsContainer: document.getElementById('barsContainer'),
      tbody: document.getElementById('rankingTbody'),
      thPrimary: document.getElementById('thPrimaryMetric'),
    };

    let rawData = { totalFiles: 0, entries: [] };
    let previousFilenames = new Set();
    let liveEnabled = true;
    let timerId = null;

    const examLabels = {
      neuro_3d: 'Neuro 3D (256³)',
      thorax_2d: 'Tórax 2D',
      skin_2d: 'Pele 2D',
      composite: 'Composto (2D+3D)',
    };

    function currentFilters() {
      return {
        examType: els.examType.value,
        tier: els.tier.value,
        dataset: els.dataset.value,
        browser: els.browser.value,
        deviceClass: els.deviceClass.value,
        suiteMode: els.mode.value,
        dedupe: els.dedupe.value,
        search: els.search.value,
        parityOnly: els.parityOnly.checked,
        sortSlowest: els.sortSlowest.checked,
      };
    }

    function fmtCell(entry, task, tierPref) {
      const m = pickTierMetric(entry.tiers && entry.tiers[task], tierPref);
      if (!m) {
        const rawBlock = entry.tiers && entry.tiers[task] && entry.tiers[task][tierPref === 'best' ? 'wasm' : tierPref];
        if (rawBlock && rawBlock.status && rawBlock.status !== 'missing') {
          return `<span class="badge badge-muted" title="${escapeHtml(rawBlock.error || rawBlock.status)}">${escapeHtml(rawBlock.status)}</span>`;
        }
        return '<span class="muted">--</span>';
      }
      let badge = '';
      if (typeof m.parityTotal === 'number') {
        const cls = m.parityMatch === m.parityTotal ? 'badge-ok' : 'badge-warn';
        badge = ` <span class="badge ${cls}">${m.parityMatch}/${m.parityTotal}</span>`;
      }
      return `<span class="mono" style="font-weight:600;">${formatDurationMs(m.meanMs)}</span>${badge}`;
    }

    function render() {
      const f = currentFilters();
      const ranked = filterAndRankEntries(rawData.entries, f);
      const stats = computeSummaryStats(ranked);

      els.kpiCount.textContent = String(stats.count);
      els.kpiCountSub.textContent = `${rawData.totalFiles} arquivos JSON em benchmarks/`;

      if (stats.leader) {
        els.kpiLeaderVal.textContent = formatDurationMs(stats.leader.primaryMetric.meanMs);
        els.kpiLeaderSub.textContent = `${stats.leader.deviceLabel} (${stats.leader.browserName})`;
        els.kpiMedianVal.textContent = formatDurationMs(stats.medianMs);
        els.kpiMedianSub.textContent = `Min ${formatDurationMs(stats.minMs)} • Máx ${formatDurationMs(stats.maxMs)}`;
      } else {
        els.kpiLeaderVal.textContent = '--';
        els.kpiLeaderSub.textContent = 'Nenhum resultado para estes filtros';
        els.kpiMedianVal.textContent = '--';
        els.kpiMedianSub.textContent = '--';
      }

      if (stats.parityApplicableCount > 0) {
        els.kpiParityVal.textContent = `${stats.parityVerifiedCount}/${stats.parityApplicableCount}`;
        els.kpiParitySub.textContent = stats.parityVerifiedCount === stats.parityApplicableCount
          ? '100% de paridade numérica no recorte'
          : 'Há desvios numéricos em parte do recorte';
      } else {
        els.kpiParityVal.textContent = stats.count > 0 ? 'OK' : '--';
        els.kpiParitySub.textContent = 'Paridade calculada em lotes tiers (N=10)';
      }

      const exTitle = examLabels[f.examType] || f.examType;
      els.chartTitle.textContent = `📊 Ranking — ${exTitle} (${f.tier.toUpperCase()})`;
      els.chartSubtitle.textContent = `${ranked.length} resultado(s) • ${f.sortSlowest ? 'Maior latência no topo' : 'Menor latência no topo'}`;
      els.thPrimary.textContent = `${exTitle} (${f.tier.toUpperCase()})`;

      if (ranked.length === 0) {
        els.barsContainer.innerHTML = '<div class="muted">Nenhum benchmark compatível com os filtros atuais.</div>';
        els.tbody.innerHTML = '<tr><td colspan="9" class="muted">Nenhum registro encontrado.</td></tr>';
        return;
      }

      const maxVal = Math.max(...ranked.map((r) => r.primaryMetric.meanMs), 1);
      const barSubset = ranked.slice(0, 20);
      els.barsContainer.innerHTML = barSubset.map((r, i) => {
        const pos = f.sortSlowest ? ranked.length - i : i + 1;
        const medal = pos === 1 ? '🥇' : (pos === 2 ? '🥈' : (pos === 3 ? '🥉' : `#${pos}`));
        const pct = Math.max(3, Math.round((r.primaryMetric.meanMs / maxVal) * 100));
        const fillCls = pos === 1 ? 'bar-fill top1' : (pos <= 3 ? 'bar-fill top3' : 'bar-fill');
        return `
          <div class="bar-row">
            <div class="bar-rank">${medal}</div>
            <div class="bar-name" title="${escapeHtml(r.deviceLabel)} (${escapeHtml(r.browserName)})">
              ${escapeHtml(r.deviceLabel)} <small>• ${escapeHtml(r.browserName)}</small>
            </div>
            <div class="bar-track"><div class="${fillCls}" style="width: ${pct}%;"></div></div>
            <div class="bar-val">${formatDurationMs(r.primaryMetric.meanMs)}</div>
          </div>
        `;
      }).join('');

      els.tbody.innerHTML = ranked.map((r, i) => {
        const pos = f.sortSlowest ? ranked.length - i : i + 1;
        const medal = pos === 1 ? '🥇 1' : (pos === 2 ? '🥈 2' : (pos === 3 ? '🥉 3' : String(pos)));
        const pm = r.primaryMetric;
        const dtStr = (r.mtimeIso || r.timestampIso || '').replace('T', ' ').replace('Z', '');
        const hwBits = [
          r.hardwareConcurrency ? `${r.hardwareConcurrency}c` : null,
          r.deviceMemoryGb ? `${r.deviceMemoryGb} GB` : null,
          r.gpuRenderer ? r.gpuRenderer.replace(/^ANGLE \((.*)\)$/, '$1') : null,
        ].filter(Boolean).join(' • ');
        const runsTag = r.runCountInGroup > 1 ? ` <span class="badge badge-info">${r.runCountInGroup}×</span>` : '';
        const parityBadge = pm.parityLabel
          ? `<span class="badge ${pm.parityOk ? 'badge-ok' : 'badge-warn'}">${escapeHtml(pm.parityLabel)}</span>`
          : '';
        const stdTxt = pm.stdMs != null ? ` ± ${pm.stdMs} ms` : '';
        return `
          <tr>
            <td style="font-weight: 800; white-space: nowrap;">${medal}</td>
            <td>
              <div style="font-weight: 700; color: #f8fafc;">${escapeHtml(r.deviceLabel)}${runsTag}</div>
              <div class="muted">${escapeHtml(hwBits || r.clientDevice || '--')}</div>
            </td>
            <td>
              <div>${escapeHtml(r.browserName)} <span class="muted">${escapeHtml(String(r.browserVersion || '').split('.')[0])}</span></div>
              <div class="muted">${escapeHtml(r.browserEngine || '')} • ${r.numThreads || 1}T ${r.crossOriginIsolated ? '• COI' : ''}</div>
            </td>
            <td>
              <div><span class="badge badge-info">${escapeHtml(r.datasetPreset)}</span> <span class="badge badge-muted">${escapeHtml(r.suiteMode)}</span></div>
              <div class="muted" style="margin-top:3px;">${escapeHtml(dtStr)}</div>
            </td>
            <td>
              <div class="mono" style="font-weight: 800; color: var(--cyan); font-size: 0.88rem;">${formatDurationMs(pm.meanMs)}</div>
              <div class="muted">${escapeHtml(pm.tierUsed || f.tier)}${escapeHtml(stdTxt)} ${parityBadge}</div>
            </td>
            <td>${fmtCell(r, 'thorax_2d', f.tier)}</td>
            <td>${fmtCell(r, 'skin_2d', f.tier)}</td>
            <td>${fmtCell(r, 'neuro_3d', f.tier)}</td>
            <td>
              <a class="json-link mono" href="/benchmarks/${encodeURIComponent(r.filename)}" target="_blank" title="Abrir relatório JSON bruto">
                ${escapeHtml(r.filename.replace(/^browser_/, '').replace(/\.json$/, ''))}
              </a>
            </td>
          </tr>
        `;
      }).join('');
    }

    async function fetchLatest(isManual = false) {
      try {
        const resp = await fetch('/api/benchmarks-ranking', { cache: 'no-store' });
        if (resp.status === 403) {
          els.tbody.innerHTML = '<tr><td colspan="9" style="color:#f43f5e;">Acesso negado: esta página é restrita ao ambiente local.</td></tr>';
          return;
        }
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();

        const currentNames = new Set((data.entries || []).map((e) => e.filename));
        if (previousFilenames.size > 0) {
          const arrivals = (data.entries || []).filter((e) => !previousFilenames.has(e.filename));
          if (arrivals.length > 0 && els.newToast) {
            const labels = arrivals.map((a) => `${a.deviceLabel} (${a.browserName})`).join(', ');
            els.newToast.textContent = `🆕 ${arrivals.length} novo(s) benchmark(s) recebido(s): ${labels}`;
            els.newToast.style.display = 'block';
            setTimeout(() => { els.newToast.style.display = 'none'; }, 10000);
          }
        }
        previousFilenames = currentNames;
        rawData = data;
        const nowStr = new Date().toLocaleTimeString('pt-BR');
        els.lastUpdateMeta.textContent = `Atualizado às ${nowStr} (${data.totalFiles} arquivos)`;
        render();
      } catch (err) {
        els.lastUpdateMeta.textContent = `Erro ao atualizar: ${err.message}`;
        if (isManual) console.error(err);
      }
    }

    function resetTimer() {
      if (timerId) clearInterval(timerId);
      timerId = liveEnabled ? setInterval(() => fetchLatest(false), 5000) : null;
    }

    els.btnToggleLive.addEventListener('click', () => {
      liveEnabled = !liveEnabled;
      els.liveDot.classList.toggle('paused', !liveEnabled);
      els.liveStatusText.textContent = liveEnabled ? 'Ambiente Local • Ao Vivo (5s)' : 'Ambiente Local • Pausado';
      els.btnToggleLive.textContent = liveEnabled ? '⏸️ Pausar Tempo Real' : '▶️ Retomar Tempo Real';
      els.btnToggleLive.classList.toggle('active-live', liveEnabled);
      resetTimer();
    });

    els.btnRefreshNow.addEventListener('click', () => fetchLatest(true));

    [
      els.examType, els.tier, els.dataset, els.browser,
      els.deviceClass, els.mode, els.dedupe, els.parityOnly, els.sortSlowest,
    ].forEach((el) => el.addEventListener('change', render));
    els.search.addEventListener('input', render);

    fetchLatest(false);
    resetTimer();
  }

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', initRankingPage);
    } else {
      initRankingPage();
    }
  }

  return {
    formatDurationMs,
    pickTierMetric,
    extractPrimaryMetric,
    filterAndRankEntries,
    computeSummaryStats,
  };
});

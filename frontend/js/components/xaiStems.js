// ==========================================================================
// Component: Multi-Stem TreeSHAP Forensic Audit (Demucs v4 + 120-D XAI)
// Decomposes active track into 5 stems and displays per-stem AI probabilities,
// top TreeSHAP drivers, inline audio preview, and one-click XAI inspection.
// ==========================================================================

export class MultiStemXaiManager {
  constructor(state, onInspectStemXai, onRestoreFullMix, showLoading, hideLoading) {
    this.state = state;
    this.onInspectStemXai = onInspectStemXai;
    this.onRestoreFullMix = onRestoreFullMix;
    this.showLoading = showLoading;
    this.hideLoading = hideLoading;
    this.previewAudio = null;
    this.playingStem = null;
    this.fullMixBackup = null;

    this.dom = {
      splitBtn: document.getElementById('xaiSplitStemsBtn'),
      restoreBtn: document.getElementById('xaiRestoreMixBtn'),
      statusEl: document.getElementById('xaiStemStatus'),
      listEl: document.getElementById('xaiStemList')
    };

    this.init();
  }

  init() {
    this.dom.splitBtn?.addEventListener('click', () => this.runStemDecomposition());
    this.dom.restoreBtn?.addEventListener('click', () => this.restoreFullMix());
  }

  resetForNewTrack(mlDetector) {
    this.stopPreview();
    this.fullMixBackup = mlDetector;
    if (this.dom.restoreBtn) this.dom.restoreBtn.style.display = 'none';
    if (this.dom.statusEl) {
      this.dom.statusEl.innerText = 'Decompose track via Demucs v4 to isolate per-stem (Vocals, Drums, Bass, Other) TreeSHAP attributions.';
    }
    if (this.dom.listEl) {
      this.dom.listEl.innerHTML = '';
    }
    if (this.dom.splitBtn) {
      this.dom.splitBtn.disabled = false;
      this.dom.splitBtn.innerText = 'Run Multi-Stem XAI Audit (Demucs v4)';
    }
  }

  stopPreview() {
    if (this.previewAudio) {
      this.previewAudio.pause();
      this.previewAudio = null;
    }
    this.playingStem = null;
  }

  restoreFullMix() {
    if (!this.fullMixBackup) return;
    if (this.dom.restoreBtn) this.dom.restoreBtn.style.display = 'none';
    if (this.onRestoreFullMix) {
      this.onRestoreFullMix(this.fullMixBackup);
    }
  }

  async runStemDecomposition() {
    if (!this.state.activeFileId) {
      alert('Please load or upload an audio track first.');
      return;
    }

    if (this.showLoading) {
      this.showLoading(
        'Separating Multi-Stem Components (Demucs v4)...',
        'Isolating Vocals, Drums, Bass, and Other & computing 120-D TreeSHAP per stem...'
      );
    }
    if (this.dom.splitBtn) this.dom.splitBtn.disabled = true;

    try {
      const res = await fetch('/api/split-stems', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ file_id: this.state.activeFileId })
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: 'Stem separation failed' }));
        throw new Error(err.detail || 'Stem separation failed');
      }

      const data = await res.json();
      this.renderStems(data);
    } catch (e) {
      if (this.dom.statusEl) {
        this.dom.statusEl.innerText = `Stem separation note: ${e.message}`;
      }
    } finally {
      if (this.dom.splitBtn) {
        this.dom.splitBtn.disabled = false;
        this.dom.splitBtn.innerText = 'Re-run Multi-Stem XAI Audit';
      }
      if (this.hideLoading) this.hideLoading();
    }
  }

  renderStems(data) {
    if (!this.dom.listEl) return;
    const stems = data.stems || {};
    const summary = data.stem_attribution_summary || {};
    const isLayman = this.state.explanationMode === 'layman';

    if (this.dom.statusEl && summary.highest_ai_risk_stem) {
      const topStem = summary.highest_ai_risk_stem.toUpperCase();
      const topProb = ((summary.highest_ai_risk_prob || 0) * 100).toFixed(1);
      this.dom.statusEl.innerHTML = `Highest AI synthesis concentration detected in <strong>${topStem}</strong> (${topProb}% AI probability).`;
    }

    const order = ['vocals', 'drums', 'bass', 'other', 'mixture'];
    let html = '';

    order.forEach((stemKey) => {
      const item = stems[stemKey];
      if (!item) return;

      const det = item.ai_detection;
      const aiProb = det ? (det.overall_ai_probability * 100).toFixed(1) : '--';
      const isSpoof = det ? det.overall_ai_probability >= 0.5 : false;
      const topFeat = det?.xai?.top_positive_features?.[0] || det?.xai?.top_negative_features?.[0];
      const driverLabel = topFeat
        ? (isLayman ? (topFeat.layman_title_en || topFeat.title) : `${topFeat.title} (${topFeat.shap_value >= 0 ? '+' : ''}${topFeat.shap_value.toFixed(3)})`)
        : 'Balanced signal profile';

      html += `
        <div class="xai-stem-row ${isSpoof ? 'stem-spoof' : 'stem-human'}">
          <div class="xai-stem-meta">
            <span class="xai-stem-name">${stemKey.toUpperCase()}</span>
            <span class="xai-stem-prob ${isSpoof ? 'prob-ai' : 'prob-human'}">${aiProb}% AI</span>
          </div>
          <div class="xai-stem-driver">Primary Driver: ${driverLabel}</div>
          <div class="xai-stem-actions">
            <button type="button" class="xai-stem-btn btn-stem-play" data-url="${item.stream_url}" data-stem="${stemKey}">▶ Preview</button>
            <button type="button" class="xai-stem-btn btn-stem-xai" data-stem="${stemKey}">Inspect Stem XAI</button>
          </div>
        </div>
      `;
    });

    this.dom.listEl.innerHTML = html;

    this.dom.listEl.querySelectorAll('.btn-stem-play').forEach((btn) => {
      btn.addEventListener('click', () => {
        const stemKey = btn.getAttribute('data-stem');
        const url = btn.getAttribute('data-url');
        if (this.playingStem === stemKey && this.previewAudio) {
          this.stopPreview();
          btn.innerText = '▶ Preview';
          return;
        }
        this.stopPreview();
        this.dom.listEl.querySelectorAll('.btn-stem-play').forEach((b) => { b.innerText = '▶ Preview'; });
        this.previewAudio = new Audio(url);
        this.playingStem = stemKey;
        btn.innerText = '⏸ Stop';
        this.previewAudio.play().catch(() => {});
        this.previewAudio.onended = () => {
          btn.innerText = '▶ Preview';
          this.playingStem = null;
        };
      });
    });

    this.dom.listEl.querySelectorAll('.btn-stem-xai').forEach((btn) => {
      btn.addEventListener('click', () => {
        const stemKey = btn.getAttribute('data-stem');
        const det = stems[stemKey]?.ai_detection;
        if (det && this.onInspectStemXai) {
          if (this.dom.restoreBtn) this.dom.restoreBtn.style.display = 'inline-flex';
          this.onInspectStemXai(stemKey, det);
        }
      });
    });
  }
}

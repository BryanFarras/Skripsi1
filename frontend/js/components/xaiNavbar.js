// ==========================================================================
// Component: XAI Navbar & Editorial Modals
// Handles: Editorial Header Links, Modal Dialogs (How It Works, Abstract, Paper)
// ==========================================================================

export function setupNavbar() {
  const btnHowItWorks = document.getElementById('btnHowItWorks');
  const btnAbstract = document.getElementById('btnAbstract');
  const btnPaper = document.getElementById('btnPaper');
  const modalBackdrop = document.getElementById('modalBackdrop');
  const modalTitle = document.getElementById('modalTitle');
  const modalBody = document.getElementById('modalBody');
  const modalCloseBtn = document.getElementById('modalCloseBtn');

  function showModal(title, contentHtml) {
    if (modalTitle) modalTitle.innerText = title;
    if (modalBody) modalBody.innerHTML = contentHtml;
    if (modalBackdrop) modalBackdrop.style.display = 'flex';
  }

  function closeModal() {
    if (modalBackdrop) modalBackdrop.style.display = 'none';
  }

  // 1. "How does it work?" modal
  btnHowItWorks?.addEventListener('click', () => {
    showModal('How Does It Work?', `
      <h4>1. 120-Dimensional Acoustic &amp; Modulation Signal Extraction</h4>
      <p>Each audio file is standardized to 22,050 Hz mono (EBU R128 -14.0 LUFS) and segmented into 5.0-second sliding windows (50% overlap). Across each window, our DSP engine extracts 120 physical dimensions: 40 MFCCs, 40 Delta-MFCCs, 12 Spectral Contrast features (Bands 0–5), Spectral Rolloff (85%, 95%, 99%), Spectral Centroid, Bandwidth, Flatness, Crest Factor, ZCR, RMS energy, HF energy ratios (&gt;7.7 kHz &amp; &gt;9.0 kHz), and 6 Sub-Audio Envelope Modulation Periodicity features (12.5 Hz, 21.5 Hz, 25.0 Hz, 50.0 Hz codec frame rates).</p>
      
      <h4>2. Open-Source Foundation Models &amp; Track-Level Grouped Protocol</h4>
      <p>Evaluated across <strong>3,750 acoustic slices</strong> from 150 unique tracks (ACE-Step v1.5, HeartMuLa, DiffRhythm, and Muse vs. MUSDB18 bona-fide studio masters) using strict <code>GroupShuffleSplit</code> (75% train / 25% test, 0% song-chunk leakage). The champion Random Forest achieves <strong>98.21% Accuracy</strong>, <strong>97.24% Balanced Accuracy</strong>, <strong>98.79% F1-Score</strong>, <strong>99.82% ROC-AUC</strong>, and <strong>2.00% EER</strong>, while our PyTorch <code>DeepAudioClassifier</code> (ResMLP) achieves <strong>98.67% &plusmn; 0.94%</strong> across 5-Fold StratifiedGroupKFold.</p>

      <h4>3. Key Acoustic Forensic Finding</h4>
      <p>Under strict -14.0 LUFS loudness normalization, <strong>RMS Micro-Dynamic Fluctuation (<code>rms_std</code>: 6.84%)</strong>, <strong>MFCC-13 Fine Spectral Contour (4.76%)</strong>, and <strong>Sub-Audio Envelope Modulation Variance (<code>mod_energy_std</code>: 4.34%)</strong> emerge as intrinsic physical discriminators immune to simple volume or container shortcuts.</p>

      <h4>4. Explainable AI via TreeSHAP</h4>
      <p>Computes exact additive Shapley values $\\phi_i(x)$ per 5s slice and averages them at track level ($\\bar{\\phi}_i = \\frac{1}{K}\\sum \\phi_{k,i}$), satisfying local efficiency $\\bar{p}_{\\text{AI}} = \\phi_0 + \\sum_{i=1}^{120} \\bar{\\phi}_i$. Features pushing right (red) indicate neural codec/diffusion synthesis traits, while features pushing left (green) confirm natural acoustic dynamics.</p>
    `);
  });

  // 2. "Abstract" modal
  btnAbstract?.addEventListener('click', () => {
    showModal('Thesis Abstract', `
      <h4>Abstrak (Bahasa Indonesia)</h4>
      <p>Perkembangan pesat model fondasi musik Kecerdasan Artifisial (AI) sumber terbuka (seperti <em>ACE-Step</em>, <em>HeartMuLa</em>, <em>DiffRhythm</em>, dan <em>Muse</em>) memicu kebutuhan akan sistem verifikasi forensik audio yang transparan dan bebas dari bias faktor perancu (<em>shortcut learning</em> akibat perbedaan kodek dan kenyaringan).</p>
      <p>Penelitian ini merancang dan mengimplementasikan sistem deteksi musik sintetis berbasis ekstraksi <strong>120 fitur akustik dan periodisitas modulasi sub-audio</strong> di bawah penyeragaman kenyaringan EBU R128 (-14,0 LUFS), yang dipadukan dengan mesin penjelas <em>Explainable AI</em> (TreeSHAP) serta pembanding jaringan saraf residual <code>DeepAudioClassifier</code>.</p>
      <p>Berdasarkan evaluasi bebas bocor per lagu (<em>Track-Level Grouping</em>) pada <strong>3.750 segmen dari 150 lagu unik</strong>, model inti <strong>Random Forest</strong> mencapai <strong>Akurasi 98,21%</strong>, <strong>Balanced Accuracy 97,24%</strong>, <strong>F1-Score 98,79%</strong>, <strong>ROC-AUC 99,82%</strong>, dan <strong>EER 2,00%</strong>, serta mampu menggeneralisasi secara lintas ranah pada korpus pasangan terkendali instrumen tradisional Nusantara (Gamelan, Rindik, Sasando, Angklung, Kolintang).</p>
      
      <h4>Abstract (English)</h4>
      <p>This study presents an interpretable audio forensic framework for detecting open-source AI-generated music (ACE-Step, HeartMuLa, DiffRhythm, Muse) versus authentic studio masters (MUSDB18) using 120-dimensional DSP and sub-audio modulation feature extraction under EBU R128 (-14.0 LUFS) normalization paired with TreeSHAP explainability. Evaluated across 3,750 slices from 150 tracks with zero song-chunk leakage, the champion Random Forest achieves 98.21% accuracy, 99.82% ROC-AUC, and 2.00% EER, complemented by a PyTorch Residual MLP achieving 98.67% &plusmn; 0.94% 5-Fold cross-validation accuracy.</p>
    `);
  });

  // 3. "Paper" modal
  btnPaper?.addEventListener('click', () => {
    showModal('Academic Paper & Model Benchmarks', `
      <h4>Research Details</h4>
      <p><strong>Judul Skripsi:</strong> Rancang Bangun Sistem Deteksi Musik Berbasis Kecerdasan Artifisial Menggunakan Ekstraksi Fitur Akustik dan Explainable AI (TreeSHAP)</p>
      <p><strong>Penulis:</strong> Muhammad Bryan Farras (NPM: 2306230975)</p>
      <p><strong>Institusi:</strong> Departemen Teknik Elektro, Fakultas Teknik, Universitas Indonesia</p>
      <p><strong>Dataset Evaluasi:</strong> 3,750 Slices (150 Unique Tracks • 2,800 Train / 950 Test • Grouped Track-Level Split)</p>
      
      <h4>Open-Source Foundation Models Benchmark Comparison</h4>
      <table class="modal-table">
        <thead>
          <tr>
            <th>Classifier Architecture</th>
            <th>Accuracy</th>
            <th>Bal-Acc</th>
            <th>F1-Score</th>
            <th>ROC-AUC</th>
            <th>EER</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Random Forest (Champion XAI)</strong></td>
            <td><strong>98.21%</strong></td>
            <td><strong>97.24%</strong></td>
            <td><strong>98.79%</strong></td>
            <td><strong>99.82%</strong></td>
            <td><strong>2.00%</strong></td>
          </tr>
          <tr>
            <td><strong>PyTorch DeepAudioClassifier (v3 ResMLP)</strong></td>
            <td><strong>97.58%</strong></td>
            <td><strong>96.69%</strong></td>
            <td><strong>98.36%</strong></td>
            <td><strong>99.63%</strong></td>
            <td><strong>2.34%</strong></td>
          </tr>
          <tr>
            <td>Extra Trees</td>
            <td>97.05%</td>
            <td>95.17%</td>
            <td>98.02%</td>
            <td>99.48%</td>
            <td>1.46%</td>
          </tr>
          <tr>
            <td>HistGradientBoosting</td>
            <td>96.53%</td>
            <td>93.91%</td>
            <td>97.68%</td>
            <td>99.74%</td>
            <td>1.66%</td>
          </tr>
          <tr>
            <td>LightGBM</td>
            <td>96.32%</td>
            <td>93.77%</td>
            <td>97.54%</td>
            <td>99.73%</td>
            <td>2.07%</td>
          </tr>
          <tr>
            <td>Support Vector Machine (RBF)</td>
            <td>96.00%</td>
            <td>93.81%</td>
            <td>97.32%</td>
            <td>99.49%</td>
            <td>3.30%</td>
          </tr>
          <tr>
            <td>Logistic Regression (L2)</td>
            <td>90.53%</td>
            <td>88.69%</td>
            <td>93.51%</td>
            <td>95.54%</td>
            <td>10.83%</td>
          </tr>
        </tbody>
      </table>

      <h4>Top 10 Global Discriminative Forensic Features (120-D)</h4>
      <ol style="margin-left: 20px; font-size: 0.82rem; line-height: 1.6; color: var(--c-navy);">
        <li><strong>RMS Energy Variance (<code>rms_std</code>):</strong> 6.84% importance</li>
        <li><strong>MFCC 13 Mean (Fine Spectral Envelope Contour):</strong> 4.76% importance</li>
        <li><strong>Sub-Audio Envelope Modulation Variance (<code>mod_energy_std</code>):</strong> 4.34% importance</li>
        <li><strong>RMS Effective Energy Density (<code>rms_mean</code>):</strong> 3.83% importance</li>
        <li><strong>Delta-MFCC 12 Std (Micro-Transient Velocity):</strong> 3.36% importance</li>
        <li><strong>Spectral Contrast Band 5 Std (3.2–6.4 kHz):</strong> 2.51% importance</li>
        <li><strong>MFCC 1 Mean (Broadband Spectral Energy):</strong> 2.25% importance</li>
        <li><strong>95% Spectral Rolloff Mean:</strong> 2.11% importance</li>
        <li><strong>Spectral Contrast Band 3 Std (800–1.6 kHz):</strong> 1.80% importance</li>
        <li><strong>Spectral Contrast Band 4 Std (1.6–3.2 kHz):</strong> 1.77% importance</li>
      </ol>

      <div style="margin-top: 18px; display: flex; gap: 10px;">
        <a href="/visualizer" class="btn-hero-dark" style="text-decoration: none; font-size: 0.85rem; padding: 8px 16px;">Open Spectrogram Visualizer</a>
        <a href="/docs" target="_blank" class="btn-hero-secondary" style="text-decoration: none; font-size: 0.85rem; padding: 8px 16px;">API Documentation</a>
      </div>
    `);
  });

  modalCloseBtn?.addEventListener('click', closeModal);
  modalBackdrop?.addEventListener('click', (e) => {
    if (e.target === modalBackdrop) closeModal();
  });
}

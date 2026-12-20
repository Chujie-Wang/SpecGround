/* ============================================================================
   SpecGround Project Page — Interactive Data & View Controllers
   All numbers strictly match Tables 1–5 and Table 11 of the SpecGround paper.
   ============================================================================ */

const BENCHMARK_DATA = {
  refcocoRank: [
    { name: "SpecGround (Rex)", val: 84.42, winner: true },
    { name: "GroundingAgent", val: 65.10 },
    { name: "SGREC", val: 65.08 },
    { name: "SpecGround (DINO-T)", val: 64.35, accent: "orange" },
    { name: "VIRO", val: 62.40 },
    { name: "GroundVLP", val: 62.30 },
    { name: "SpecGround (YOLO)", val: 57.90, accent: "orange" },
    { name: "Red Circle", val: 53.90 },
    { name: "ReCLIP", val: 48.40 }
  ],
  refcocoRows: [
    { method: "ReCLIP", vals: ["45.8", "46.7", "45.2", "45.3", "48.5", "42.7", "57.0", "56.2", "48.4"] },
    { method: "Red Circle", vals: ["49.8", "58.6", "39.9", "55.3", "63.9", "45.4", "59.4", "58.9", "53.9"] },
    { method: "GroundVLP", vals: ["59.1", "69.2", "48.7", "61.8", "70.6", "51.0", "69.1", "69.0", "62.3"] },
    { method: "GroundingAgent", vals: ["67.1", "73.3", "60.1", "62.4", "67.6", "53.8", "67.9", "68.8", "65.1"] },
    { method: "NAVER", vals: ["--", "70.1", "--", "--", "64.1", "--", "--", "69.5", "--"] },
    { method: "VIRO", vals: ["68.1", "71.9", "60.8", "56.5", "63.3", "46.2", "66.0", "66.3", "62.4"] },
    { method: "SGREC", vals: ["66.78", "71.38", "64.14", "57.17", "61.49", "53.43", "73.28", "72.97", "65.08"] },
    { method: "Rex-Omni (Direct)", vals: ["87.69", "89.48", "83.83", "80.37", "85.12", "72.94", "83.66", "84.07", "83.40"], divider: true },
    { method: "SpecGround (Rex)", vals: ["89.07", "89.94", "84.34", "80.96", "85.96", "73.25", "85.80", "86.04", "84.42"], highlight: true },
    { method: "GroundingDINO-T (Direct)", vals: ["50.45", "56.92", "45.02", "51.32", "56.79", "46.14", "60.56", "59.74", "53.37"] },
    { method: "SpecGround (DINO-T)", vals: ["67.13", "70.81", "61.73", "58.63", "64.06", "53.65", "69.36", "69.41", "64.35"], highlight: true },
    { method: "YOLO-World (Direct)", vals: ["38.74", "45.40", "33.50", "38.12", "42.77", "34.34", "45.77", "46.90", "40.69"] },
    { method: "SpecGround (YOLO)", vals: ["60.93", "68.53", "52.52", "53.44", "59.71", "45.76", "61.29", "61.00", "57.90"], highlight: true }
  ],
  pairedRows: [
    { method: "Rex-Omni (Direct)", acc: "83.69", miou: "77.83", recall: "85.13", ctrl: "0.000", det: "1.000", corr: "--", regr: "--", ratio: "--", delta: "--" },
    { method: "SpecGround (Rex)", acc: "84.78", miou: "78.91", recall: "92.08", ctrl: "0.833", det: "2.000", corr: "1,249", regr: "625", ratio: "2.00\u00d7", delta: "+1.09", highlight: true },
    { method: "GroundingDINO-T (Direct)", acc: "53.45", miou: "53.27", recall: "74.25", ctrl: "0.000", det: "1.000", corr: "--", regr: "--", ratio: "--", delta: "--", divider: true },
    { method: "SpecGround (DINO-T)", acc: "64.54", miou: "62.86", recall: "88.46", ctrl: "0.924", det: "1.866", corr: "7,281", regr: "908", ratio: "8.02\u00d7", delta: "+11.09", highlight: true },
    { method: "YOLO-World (Direct)", acc: "40.80", miou: "41.45", recall: "71.36", ctrl: "0.000", det: "1.000", corr: "--", regr: "--", ratio: "--", delta: "--", divider: true },
    { method: "SpecGround (YOLO)", acc: "58.16", miou: "56.71", recall: "78.74", ctrl: "0.870", det: "1.866", corr: "10,915", regr: "943", ratio: "11.57\u00d7", delta: "+17.36", highlight: true }
  ],
  ablations: {
    components: {
      callout: "Removing the affinity graph and spectral state causes the largest drop (-4.50 pp) and more than doubles regressions (908 \u2192 2,098). Even with affinities kept, removing the spectral state lowers accuracy by 3.22 pp.",
      rows: [
        { name: "SpecGround (Full)", acc: "64.54", miou: "62.86", corr: "7,281", regr: "908", det: "1.866", highlight: true },
        { name: "\u2212 Relation graph", acc: "61.88", miou: "60.21", corr: "6,035", regr: "1,191", det: "1.924" },
        { name: "\u2212 Spectral state", acc: "61.32", miou: "60.00", corr: "6,036", regr: "1,513", det: "1.812" },
        { name: "\u2212 Affinity graph (incl. spectral)", acc: "60.04", miou: "59.33", corr: "5,885", regr: "2,098", det: "1.801" }
      ]
    },
    controls: {
      callout: "Replacing the spectral model with scalar graph density triggers 3,482 regressions (+2,574 more than SpecGround). Avoiding regressions accounts for over half of SpecGround's 4,310-expression net advantage over Graph-density.",
      rows: [
        { name: "SpecGround (Full)", acc: "64.54", miou: "62.86", corr: "7,281", regr: "908", det: "1.866", highlight: true },
        { name: "Graph-density control", acc: "57.04", miou: "56.33", corr: "5,545", regr: "3,482", det: "1.961" },
        { name: "Flat-state multi-round control", acc: "55.54", miou: "55.33", corr: "2,887", regr: "1,685", det: "1.422" },
        { name: "GroundingDINO-T (Direct)", acc: "53.45", miou: "53.27", corr: "0", regr: "0", det: "1.000" }
      ]
    }
  },
  splitWise: {
    rex: {
      title: "Rex-Omni Split-Wise Paired Outcomes",
      summary: "Net +624 expressions across 57,457 queries (2.00\u00d7 correction-to-regression ratio; strongest gains on RefCOCOg).",
      rows: [
        ["RefCOCO val", "10,834", "183", "33", "5.55\u00d7", "+1.38"],
        ["RefCOCO testA", "5,657", "69", "43", "1.60\u00d7", "+0.46"],
        ["RefCOCO testB", "5,095", "74", "48", "1.54\u00d7", "+0.51"],
        ["RefCOCO+ val", "10,758", "230", "166", "1.39\u00d7", "+0.59"],
        ["RefCOCO+ testA", "5,726", "125", "77", "1.62\u00d7", "+0.84"],
        ["RefCOCO+ testB", "4,889", "121", "106", "1.14\u00d7", "+0.31"],
        ["RefCOCOg val", "4,896", "149", "44", "3.39\u00d7", "+2.14"],
        ["RefCOCOg test", "9,602", "298", "108", "2.76\u00d7", "+1.98"]
      ]
    },
    dino: {
      title: "GroundingDINO-T Split-Wise Paired Outcomes",
      summary: "Net +6,373 expressions across 57,457 queries (8.02\u00d7 ratio; up to 22.01\u00d7 on RefCOCO val).",
      rows: [
        ["RefCOCO val", "10,834", "1,893", "86", "22.01\u00d7", "+16.68"],
        ["RefCOCO testA", "5,657", "831", "45", "18.47\u00d7", "+13.89"],
        ["RefCOCO testB", "5,095", "918", "67", "13.70\u00d7", "+16.70"],
        ["RefCOCO+ val", "10,758", "986", "200", "4.93\u00d7", "+7.31"],
        ["RefCOCO+ testA", "5,726", "475", "59", "8.05\u00d7", "+7.27"],
        ["RefCOCO+ testB", "4,889", "483", "116", "4.16\u00d7", "+7.51"],
        ["RefCOCOg val", "4,896", "551", "120", "4.59\u00d7", "+8.80"],
        ["RefCOCOg test", "9,602", "1,144", "215", "5.32\u00d7", "+9.68"]
      ]
    },
    yolo: {
      title: "YOLO-World Split-Wise Paired Outcomes",
      summary: "Net +9,972 expressions across 57,457 queries (11.57\u00d7 ratio; up to +23.14 pp on RefCOCO testA).",
      rows: [
        ["RefCOCO val", "10,834", "2,534", "130", "19.49\u00d7", "+22.19"],
        ["RefCOCO testA", "5,657", "1,370", "61", "22.46\u00d7", "+23.14"],
        ["RefCOCO testB", "5,095", "1,023", "54", "18.94\u00d7", "+19.02"],
        ["RefCOCO+ val", "10,758", "1,853", "205", "9.04\u00d7", "+15.32"],
        ["RefCOCO+ testA", "5,726", "1,061", "91", "11.66\u00d7", "+16.94"],
        ["RefCOCO+ testB", "4,889", "655", "97", "6.75\u00d7", "+11.41"],
        ["RefCOCOg val", "4,896", "843", "83", "10.16\u00d7", "+15.52"],
        ["RefCOCOg test", "9,602", "1,576", "222", "7.10\u00d7", "+14.10"]
      ]
    }
  }
};

const REFSPATIAL_DATA = {
  overall: {
    all: {
      title: "Overall Point-in-Mask Accuracy (241 Expressions)",
      bars: [
        { name: "Rex-Omni", direct: 52.28, sg: 53.94, delta: "+1.66 pp", hits: "126 \u2192 130" },
        { name: "GroundingDINO", direct: 24.48, sg: 38.59, delta: "+14.11 pp", hits: "59 \u2192 93" },
        { name: "YOLO-World", direct: 12.45, sg: 19.92, delta: "+7.47 pp", hits: "30 \u2192 48" }
      ],
      highlightLabel: "Peak Overall Gain",
      highlightVal: "+14.11 pp",
      highlightSub: "GroundingDINO gains +34 Point-in-Mask hits (59 \u2192 93 / 241).",
      facts: [
        ["Highest Overall Acc", "53.94% (Rex-Omni + SG)"],
        ["YOLO-World Net Gain", "+7.47 pp (+18 hits)"],
        ["Multi-Step Queries (\u22652)", "187 / 241 expressions"]
      ]
    },
    valid: {
      title: "Hit Rate Among Valid Point Outputs (%)",
      bars: [
        { name: "Rex-Omni", direct: 54.31, sg: 56.77, delta: "+2.46 pp", hits: "232 \u2192 229 valid" },
        { name: "GroundingDINO", direct: 24.48, sg: 39.24, delta: "+14.76 pp", hits: "241 \u2192 237 valid" },
        { name: "YOLO-World", direct: 15.54, sg: 24.00, delta: "+8.46 pp", hits: "193 \u2192 200 valid" }
      ],
      highlightLabel: "Valid-Output Precision Gain",
      highlightVal: "+14.76 pp",
      highlightSub: "GroundingDINO and Rex-Omni gain hits with fewer valid outputs, confirming stricter verification.",
      facts: [
        ["Rex-Omni Valid Hit Rate", "54.31% \u2192 56.77%"],
        ["GroundingDINO Valid Rate", "24.48% \u2192 39.24%"],
        ["YOLO-World Valid Rate", "15.54% \u2192 24.00%"]
      ]
    }
  },
  indoor: {
    all: {
      title: "Indoor Split Point-in-Mask Accuracy (115 Expressions)",
      bars: [
        { name: "Rex-Omni", direct: 48.70, sg: 50.43, delta: "+1.73 pp", hits: "56 \u2192 58" },
        { name: "GroundingDINO", direct: 26.96, sg: 40.87, delta: "+13.91 pp", hits: "31 \u2192 47" },
        { name: "YOLO-World", direct: 13.04, sg: 20.00, delta: "+6.96 pp", hits: "15 \u2192 23" }
      ],
      highlightLabel: "Indoor Top Gain",
      highlightVal: "+13.91 pp",
      highlightSub: "GroundingDINO adds +16 indoor hits in cluttered tabletop and shelf scenes.",
      facts: [
        ["Rex-Omni Indoor", "48.70% \u2192 50.43%"],
        ["GroundingDINO Indoor", "26.96% \u2192 40.87%"],
        ["YOLO-World Indoor", "13.04% \u2192 20.00%"]
      ]
    },
    valid: {
      title: "Indoor Split (Overall Acc; Valid Counts Reported Globally)",
      bars: [
        { name: "Rex-Omni", direct: 48.70, sg: 50.43, delta: "+1.73 pp", hits: "56 \u2192 58 / 115" },
        { name: "GroundingDINO", direct: 26.96, sg: 40.87, delta: "+13.91 pp", hits: "31 \u2192 47 / 115" },
        { name: "YOLO-World", direct: 13.04, sg: 20.00, delta: "+6.96 pp", hits: "15 \u2192 23 / 115" }
      ],
      highlightLabel: "Indoor Consistency",
      highlightVal: "3 / 3",
      highlightSub: "All three frozen perception backends improve on indoor scenes.",
      facts: [
        ["Indoor Sample Count", "115 expressions"],
        ["Rex-Omni Gain", "+2 hits"],
        ["YOLO-World Gain", "+8 hits"]
      ]
    }
  },
  outdoor: {
    all: {
      title: "Outdoor Split Point-in-Mask Accuracy (126 Expressions)",
      bars: [
        { name: "Rex-Omni", direct: 55.56, sg: 57.14, delta: "+1.58 pp", hits: "70 \u2192 72" },
        { name: "GroundingDINO", direct: 22.22, sg: 36.51, delta: "+14.29 pp", hits: "28 \u2192 46" },
        { name: "YOLO-World", direct: 11.90, sg: 19.84, delta: "+7.94 pp", hits: "15 \u2192 25" }
      ],
      highlightLabel: "Outdoor Top Gain",
      highlightVal: "+14.29 pp",
      highlightSub: "GroundingDINO adds +18 outdoor hits across street, vehicle, and building layouts.",
      facts: [
        ["Rex-Omni Outdoor", "55.56% \u2192 57.14%"],
        ["GroundingDINO Outdoor", "22.22% \u2192 36.51%"],
        ["YOLO-World Outdoor", "11.90% \u2192 19.84%"]
      ]
    },
    valid: {
      title: "Outdoor Split (Overall Acc; Valid Counts Reported Globally)",
      bars: [
        { name: "Rex-Omni", direct: 55.56, sg: 57.14, delta: "+1.58 pp", hits: "70 \u2192 72 / 126" },
        { name: "GroundingDINO", direct: 22.22, sg: 36.51, delta: "+14.29 pp", hits: "28 \u2192 46 / 126" },
        { name: "YOLO-World", direct: 11.90, sg: 19.84, delta: "+7.94 pp", hits: "15 \u2192 25 / 126" }
      ],
      highlightLabel: "Outdoor Consistency",
      highlightVal: "3 / 3",
      highlightSub: "All three frozen perception backends improve on outdoor scenes.",
      facts: [
        ["Outdoor Sample Count", "126 expressions"],
        ["Rex-Omni Gain", "+2 hits"],
        ["YOLO-World Gain", "+10 hits"]
      ]
    }
  }
};

const DEMO_CASES = {
  corrections: {
    img: "assets/demo_refcoco_corrections.jpg",
    alt: "Qualitative correction gallery across Rex-Omni, GroundingDINO-T, and YOLO-World on RefCOCO, RefCOCO+, and RefCOCOg",
    desc: "<strong>RefCOCO / RefCOCO+ / RefCOCOg Correction Gallery:</strong> Six real corrections spanning all three frozen backends. SpecGround recovers targets missed or dropped by direct detection (proposal &amp; empty-detection recovery) and resolves multi-instance spatial, ordinal, and attribute competition."
  },
  spectral: {
    img: "assets/demo_dual_graph_spectral_trace.jpg",
    alt: "Real dual-graph and spectral state anatomy showing affinity matrix W, normalized Laplacian L_sym, eigenvalues, and 2D spectral embedding",
    desc: "<strong>Real Dual-Graph &amp; Spectral State Anatomy:</strong> End-to-end execution traces on RefSpatial-Expand-Bench showing the numbered candidate graph overlaid on the RGB scene alongside the exact affinity matrix <em>W</em>, symmetric normalized Laplacian <em>L</em><sub>sym</sub>, eigenvalue spectrum, and nearest-rival spectral separation <em>d</em><sub>t</sub><sup>spec</sup>."
  },
  refspatial: {
    img: "assets/demo_refspatial_cases.jpg",
    alt: "RefSpatial-Expand-Bench cross-dataset qualitative examples across 6 distinct indoor and outdoor scenes",
    desc: "<strong>RefSpatial-Expand-Bench Location Gallery:</strong> Six distinct indoor and outdoor scenes spanning 1-to-3 step spatial reasoning and all three frozen backends. Direct detection lands outside the ground-truth mask (\u2717), while SpecGround's multi-step reasoning places the final box center inside the target mask (\u2605)."
  },
  failures: {
    img: "assets/demo_failure_and_regression.jpg",
    alt: "Representative anchor-switch regression and unrecoverable proposal miss failure cases",
    desc: "<strong>Transparent Failure &amp; Regression Analysis:</strong> Top row shows anchor-switch regressions where a correct direct prediction (IoU 0.98) is replaced under fine-grained or perspective ambiguity. Bottom row illustrates unrecoverable proposal misses (max proposal IoU 0.01) and dense-clutter selection limits."
  }
};

const DIAG_CHARTS = {
  heatmaps: {
    img: "assets/viz_performance_heatmaps.png",
    alt: "Multi-metric improvement heatmaps across 3 frozen backends and 8 RefCOCO-family splits",
    caption: "<strong>Multi-Metric Improvement Heatmaps (24 Cells + Weighted Overall):</strong> Every backend&ndash;split cell is strictly positive across Acc@0.5, mIoU, and Proposal Recall@0.5, revealing complementary gains between strong (Rex-Omni) and weaker (GroundingDINO-T, YOLO-World) frozen detectors."
  },
  diagnostics: {
    img: "assets/viz_failure_modes_and_iou_shift.png",
    alt: "Full-dataset 57,457-expression outcome decomposition, IoU survival curves, and correction-to-regression ratio heatmap",
    caption: "<strong>Full-Dataset Diagnostic Analysis (57,457 Expressions):</strong> (a) Exact outcome decomposition shows proposal misses falling across every backend; (b) IoU survival curves confirm gains across the entire threshold spectrum \u03c4 \u2208 [0, 1]; (c) split-wise Corr/Regr ratio exceeds 1.0\u00d7 in all 24 cells (up to 22.46\u00d7)."
  },
  profiles: {
    img: "assets/viz_ablation_and_refspatial_profile.png",
    alt: "Ablation Pareto trade-off, zero-controller fast-path rate, and RefSpatial indoor/outdoor comparison",
    caption: "<strong>Verification &amp; System Profiles:</strong> (a) Full SpecGround dominates the GroundingDINO-T correction&ndash;regression Pareto frontier while Graph-density triggers 3,482 regressions; (b) bootstrap anchor preservation resolves up to 26.2% of episodes with zero LLM calls; (c) consistent RefSpatial indoor/outdoor transfer."
  }
};

// ============================================================================
// State & Rendering Functions
// ============================================================================
let activeBenchTab = "refcoco";
let activeAblSubtab = "components";
let activeSplitBackend = "dino";
let activeScene = "overall";
let activeMetric = "all";

function renderBenchmarkPanel() {
  const panel = document.getElementById("benchmarkPanel");

  if (activeBenchTab === "refcoco") {
    const rankBars = BENCHMARK_DATA.refcocoRank.map((item) => {
      const cls = item.winner ? "winner" : (item.accent === "orange" ? "accent-orange" : "");
      return `
        <div class="rank-row ${cls}">
          <div class="rank-meta">
            <span class="rank-name">${item.name}</span>
            <span class="rank-val">${item.val.toFixed(2)}%</span>
          </div>
          <div class="rank-track">
            <div class="rank-fill" style="width:${Math.min(item.val, 100)}%"></div>
          </div>
        </div>
      `;
    }).join("");

    const rowsHtml = BENCHMARK_DATA.refcocoRows.map((r) => {
      const cls = [r.highlight ? "highlight" : "", r.divider ? "divider-top" : ""].filter(Boolean).join(" ");
      return `<tr class="${cls}"><td>${r.method}</td>${r.vals.map((v) => `<td>${v}</td>`).join("")}</tr>`;
    }).join("");

    panel.innerHTML = `
      <div class="panel-header">
        <div>
          <h3>Top-1 Acc@0.5 Across the RefCOCO Family</h3>
          <p>SpecGround improves every frozen perception backend on all eight standard splits and achieves 84.42% unweighted mean with Rex-Omni, surpassing all training-free REC baselines.</p>
        </div>
        <div class="big-callout">
          <div class="big-number">84.42%</div>
          <div class="big-label">8-Split Mean (Rex)</div>
        </div>
      </div>

      <div class="split-results">
        <div class="rank-chart">
          <div class="rank-chart-title">Full 8-Split Unweighted Avg Acc@0.5</div>
          <div class="rank-grid">${rankBars}</div>
        </div>
        <div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Method</th>
                  <th>RC val</th><th>RC tA</th><th>RC tB</th>
                  <th>RC+ val</th><th>RC+ tA</th><th>RC+ tB</th>
                  <th>RCg val</th><th>RCg test</th><th>Avg.</th>
                </tr>
              </thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>
          <p class="table-note">Avg. is the unweighted mean over all eight splits ("--" denotes splits or eight-split averages not evaluated in the original paper; VIRO reports GroundingDINO inclusive accuracy). With lightweight GroundingDINO-T, SpecGround averages <strong>64.35%</strong> across all eight splits (outperforming VIRO's 62.4% on 6/8 splits) and <strong>68.09%</strong> on the three splits evaluated by NAVER (67.9%).</p>
        </div>
      </div>
    `;
  } else if (activeBenchTab === "paired") {
    const rowsHtml = BENCHMARK_DATA.pairedRows.map((r) => {
      const cls = [r.highlight ? "highlight" : "", r.divider ? "divider-top" : ""].filter(Boolean).join(" ");
      const deltaCell = r.delta === "--" ? "--" : `<span class="delta-pill">${r.delta} pp</span>`;
      return `
        <tr class="${cls}">
          <td>${r.method}</td>
          <td>${r.acc}</td>
          <td>${r.miou}</td>
          <td>${r.recall}</td>
          <td>${r.ctrl}</td>
          <td>${r.det}</td>
          <td>${r.corr}</td>
          <td>${r.regr}</td>
          <td>${r.ratio}</td>
          <td>${deltaCell}</td>
        </tr>
      `;
    }).join("");

    panel.innerHTML = `
      <div class="panel-header">
        <div>
          <h3>Weighted Overall Metrics &amp; Paired Changes (57,457 Expressions)</h3>
          <p>Sample-weighted top-1 accuracy, mean IoU, proposal Recall@0.5, mean tool calls, and exact per-expression corrections vs. regressions.</p>
        </div>
        <div class="big-callout">
          <div class="big-number">+17.36 pp</div>
          <div class="big-label">Max Weighted Gain</div>
        </div>
      </div>

      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Method</th>
              <th>Acc@0.5</th><th>mIoU</th><th>Recall@0.5</th>
              <th>Ctrl.</th><th>Det.</th>
              <th>Corr.</th><th>Regr.</th><th>Ratio</th><th>&Delta;Acc</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
      <p class="table-note">Correction coverage / regression risk: Rex-Omni 13.33% / 1.30%, GroundingDINO-T 27.22% / 2.96%, YOLO-World 32.09% / 4.02%. At least 95.98% of every backend's baseline successes are preserved.</p>
    `;
  } else if (activeBenchTab === "ablations") {
    const cur = BENCHMARK_DATA.ablations[activeAblSubtab];
    const rowsHtml = cur.rows.map((r) => `
      <tr class="${r.highlight ? "highlight" : ""}">
        <td>${r.name}</td>
        <td>${r.acc}</td>
        <td>${r.miou}</td>
        <td>${r.corr}</td>
        <td>${r.regr}</td>
        <td>${r.det}</td>
      </tr>
    `).join("");

    panel.innerHTML = `
      <div class="panel-header">
        <div>
          <h3>Ablations &amp; Multi-Round Controls on GroundingDINO-T</h3>
          <p>Evaluated across all 57,457 RefCOCO-family expressions under identical frozen Qwen3.6-35B decoding and detector budgets.</p>
        </div>
        <div class="big-callout">
          <div class="big-number">64.54%</div>
          <div class="big-label">Full SpecGround</div>
        </div>
      </div>

      <div class="subtabs" id="ablSubtabs">
        <button class="subtab-btn ${activeAblSubtab === "components" ? "active" : ""}" data-sub="components">Component Ablations</button>
        <button class="subtab-btn ${activeAblSubtab === "controls" ? "active" : ""}" data-sub="controls">Multi-Round Controls</button>
      </div>

      <div class="ablation-callout">
        <span class="callout-tag">KEY READOUT</span>${cur.callout}
      </div>

      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Variant</th><th>Acc@0.5 (%)</th><th>mIoU (%)</th>
              <th>Corr.</th><th>Regr.</th><th>Det. Calls</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    `;

    panel.querySelectorAll("#ablSubtabs .subtab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeAblSubtab = btn.dataset.sub;
        renderBenchmarkPanel();
      });
    });
  } else if (activeBenchTab === "splits") {
    const cur = BENCHMARK_DATA.splitWise[activeSplitBackend];
    const rowsHtml = cur.rows.map((r) => `
      <tr>
        <td>${r[0]}</td>
        <td>${r[1]}</td>
        <td>${r[2]}</td>
        <td>${r[3]}</td>
        <td><strong>${r[4]}</strong></td>
        <td><span class="delta-pill">${r[5]} pp</span></td>
      </tr>
    `).join("");

    panel.innerHTML = `
      <div class="panel-header">
        <div>
          <h3>${cur.title}</h3>
          <p>${cur.summary}</p>
        </div>
        <div class="big-callout">
          <div class="big-number">8 / 8</div>
          <div class="big-label">Splits Improved</div>
        </div>
      </div>

      <div class="subtabs" id="splitSubtabs">
        <button class="subtab-btn ${activeSplitBackend === "rex" ? "active" : ""}" data-backend="rex">Rex-Omni</button>
        <button class="subtab-btn ${activeSplitBackend === "dino" ? "active" : ""}" data-backend="dino">GroundingDINO-T</button>
        <button class="subtab-btn ${activeSplitBackend === "yolo" ? "active" : ""}" data-backend="yolo">YOLO-World</button>
      </div>

      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Split</th><th>Expressions</th><th>Corr.</th>
              <th>Regr.</th><th>Corr / Regr</th><th>&Delta;Acc</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    `;

    panel.querySelectorAll("#splitSubtabs .subtab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeSplitBackend = btn.dataset.backend;
        renderBenchmarkPanel();
      });
    });
  }
}

function renderRefSpatial() {
  const container = document.getElementById("refspatialContent");
  const entry = REFSPATIAL_DATA[activeScene][activeMetric];
  const maxVal = 65;

  const groupsHtml = entry.bars.map((b) => {
    const hDirect = Math.max((b.direct / maxVal) * 100, 4);
    const hSg = Math.max((b.sg / maxVal) * 100, 4);
    return `
      <div class="vbar-group">
        <div class="vbar-col">
          <span class="vbar-val">${b.direct.toFixed(1)}</span>
          <div class="vbar-bar direct" style="height:${hDirect}%"></div>
        </div>
        <div class="vbar-col">
          <span class="vbar-val">${b.sg.toFixed(1)}</span>
          <div class="vbar-bar specground" style="height:${hSg}%"></div>
        </div>
      </div>
    `;
  }).join("");

  const labelsHtml = entry.bars.map((b) => `
    <div>
      <div class="vbar-label-main">${b.name}</div>
      <div class="vbar-label-delta">${b.delta} (${b.hits})</div>
    </div>
  `).join("");

  const factsHtml = entry.facts.map((f) => `<li><span>${f[0]}</span><strong>${f[1]}</strong></li>`).join("");

  container.innerHTML = `
    <div class="vertical-chart-card">
      <div class="chart-legend">
        <span><span class="legend-swatch" style="background:#9cb8e2"></span>Direct Backend</span>
        <span><span class="legend-swatch" style="background:#e56a2f"></span>+ SpecGround (Qwen3.6-35B)</span>
      </div>
      <div class="vertical-chart">${groupsHtml}</div>
      <div class="vbar-labels">${labelsHtml}</div>
    </div>

    <aside class="real-summary">
      <div class="summary-highlight">
        <div class="sh-label">${entry.highlightLabel}</div>
        <div class="sh-val">${entry.highlightVal}</div>
        <div class="sh-sub">${entry.highlightSub}</div>
      </div>
      <ul class="summary-list">${factsHtml}</ul>
    </aside>
  `;
}

function renderDemo(key) {
  const item = DEMO_CASES[key];
  const stage = document.getElementById("demoStage");
  const toolbar = document.getElementById("demoToolbar");

  stage.innerHTML = `<img src="${item.img}" alt="${item.alt}" class="zoomable" />`;
  toolbar.innerHTML = `
    <p class="demo-desc">${item.desc}</p>
    <button class="demo-zoom-btn" type="button" id="demoZoomBtn">Inspect full resolution &#8599;</button>
  `;

  bindZoomables(stage);
  document.getElementById("demoZoomBtn").addEventListener("click", () => {
    openLightbox(item.img, item.alt);
  });
}

function renderDiag(key) {
  const item = DIAG_CHARTS[key];
  const panel = document.getElementById("diagPanel");
  panel.innerHTML = `
    <div class="diag-img-wrap">
      <img src="${item.img}" alt="${item.alt}" class="zoomable" />
    </div>
    <p class="diag-caption">${item.caption}</p>
  `;
  bindZoomables(panel);
}

// ============================================================================
// Lightbox Modal
// ============================================================================
const lightbox = document.getElementById("lightbox");
const lightboxImg = document.getElementById("lightboxImg");
const lightboxCaption = document.getElementById("lightboxCaption");

function openLightbox(src, alt) {
  lightboxImg.src = src;
  lightboxImg.alt = alt || "";
  lightboxCaption.textContent = alt || "";
  lightbox.classList.add("open");
  lightbox.setAttribute("aria-hidden", "false");
}

function closeLightbox() {
  lightbox.classList.remove("open");
  lightbox.setAttribute("aria-hidden", "true");
}

function bindZoomables(root) {
  (root || document).querySelectorAll("img.zoomable").forEach((img) => {
    if (img.dataset.zoomBound) return;
    img.dataset.zoomBound = "1";
    img.addEventListener("click", () => openLightbox(img.src, img.alt));
  });
}

document.getElementById("lightboxClose").addEventListener("click", closeLightbox);
lightbox.addEventListener("click", (e) => {
  if (e.target === lightbox) closeLightbox();
});

// ============================================================================
// Event Bindings & Init
// ============================================================================
document.getElementById("benchmarkTabs").addEventListener("click", (e) => {
  const btn = e.target.closest(".tab-btn");
  if (!btn) return;
  document.querySelectorAll("#benchmarkTabs .tab-btn").forEach((b) => {
    b.classList.toggle("active", b === btn);
    b.setAttribute("aria-selected", b === btn ? "true" : "false");
  });
  activeBenchTab = btn.dataset.tab;
  renderBenchmarkPanel();
});

document.getElementById("sceneControl").addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  document.querySelectorAll("#sceneControl .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
  activeScene = btn.dataset.scene;
  renderRefSpatial();
});

document.getElementById("metricControl").addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  document.querySelectorAll("#metricControl .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
  activeMetric = btn.dataset.metric;
  renderRefSpatial();
});

document.getElementById("demoTabs").addEventListener("click", (e) => {
  const btn = e.target.closest(".demo-tab");
  if (!btn) return;
  document.querySelectorAll("#demoTabs .demo-tab").forEach((b) => {
    b.classList.toggle("active", b === btn);
    b.setAttribute("aria-selected", b === btn ? "true" : "false");
  });
  renderDemo(btn.dataset.demo);
});

document.getElementById("diagTabs").addEventListener("click", (e) => {
  const btn = e.target.closest(".tab-btn");
  if (!btn) return;
  document.querySelectorAll("#diagTabs .tab-btn").forEach((b) => {
    b.classList.toggle("active", b === btn);
    b.setAttribute("aria-selected", b === btn ? "true" : "false");
  });
  renderDiag(btn.dataset.diag);
});

// Mobile Navigation Drawer
const menuToggle = document.getElementById("menuToggle");
const siteNav = document.getElementById("siteNav");
menuToggle.addEventListener("click", () => {
  const open = siteNav.classList.toggle("open");
  menuToggle.setAttribute("aria-expanded", open ? "true" : "false");
});
siteNav.querySelectorAll("a").forEach((link) => {
  link.addEventListener("click", () => {
    siteNav.classList.remove("open");
    menuToggle.setAttribute("aria-expanded", "false");
  });
});

// BibTeX Copy Button
const copyBtn = document.getElementById("copyBibtex");
copyBtn.addEventListener("click", async () => {
  const text = document.getElementById("bibtexCode").textContent;
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    document.body.removeChild(ta);
  }
  copyBtn.textContent = "Copied \u2713";
  copyBtn.classList.add("copied");
  setTimeout(() => {
    copyBtn.textContent = "Copy BibTeX";
    copyBtn.classList.remove("copied");
  }, 1800);
});

// Escape closes lightbox & mobile nav
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    closeLightbox();
    siteNav.classList.remove("open");
    menuToggle.setAttribute("aria-expanded", "false");
  }
});

// Hero Teaser Mode Switcher
const heroSwitch = document.getElementById("heroTeaserSwitch");
if (heroSwitch) {
  const views = {
    paradigm: document.getElementById("heroViewParadigm"),
    trace: document.getElementById("heroViewTrace"),
    cases: document.getElementById("heroViewCases"),
  };
  heroSwitch.addEventListener("click", (e) => {
    const btn = e.target.closest(".teaser-pill");
    if (!btn) return;
    const target = btn.dataset.heroView;
    heroSwitch.querySelectorAll(".teaser-pill").forEach((b) => {
      const active = b === btn;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    });
    Object.entries(views).forEach(([k, el]) => {
      if (el) el.classList.toggle("is-hidden", k !== target);
    });
  });
}

// Initial render
bindZoomables(document);
renderBenchmarkPanel();
renderRefSpatial();
renderDemo("corrections");
renderDiag("heatmaps");

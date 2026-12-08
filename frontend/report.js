// Escape all metadata received from the API or account form.
const escape = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
// Generate stable report metadata once per completed analysis, not on export.
export function reportMetadata(user, sample=false) {
  return { report_id: `${sample?'SAMPLE':'ES'}-${crypto.randomUUID()}`, analyzed_at: new Date().toISOString(), operator: user?.name || 'User' };
}
// Render a standalone print document using the validated prediction and approved image URLs.
export function renderReport({result, original, overlay, layer, classes}) {
  const e=escape;
  const date=new Date(result.analyzed_at);
  const image=(url,alt)=>url?`<img src="${e(url)}" alt="${e(alt)}">`:'<span>Not available</span>';
  return `<article class="report-sheet"><div class="report-brand"><strong>Eye<span>Scan</span> AI</strong><small>RETINAL INTELLIGENCE PLATFORM</small></div><h1>Retinal Analysis Report</h1>${result.sample?'<p class="report-warning">Sample report — illustrative values only. No image was analyzed.</p>':''}<dl class="report-meta"><div><dt>Report ID</dt><dd>${e(result.report_id)}</dd></div><div><dt>${result.sample?'Sample created':'Analysis date and time'}</dt><dd>${e(date.toLocaleString())} (${e(Intl.DateTimeFormat().resolvedOptions().timeZone)})</dd></div><div><dt>Prepared for</dt><dd>${e(result.operator)}</dd></div><div><dt>Model / Dataset</dt><dd>EfficientNetB0 / APTOS 2019</dd></div></dl><div class="report-summary"><div><small>Predicted classification</small><strong>${e(classes[result.predicted_class])}</strong><span>Class ${result.predicted_class}</span></div><div><small>Model confidence</small><strong>${(result.confidence*100).toFixed(1)}%</strong></div></div><h2>01 / Retinal imaging</h2><div class="report-images"><figure><div class="report-image">${image(original,'Original fundus photograph')}</div><figcaption>Original fundus photograph</figcaption></figure><figure><div class="report-image">${overlay?image(overlay,'Grad-CAM overlay'):layer&&original?`${image(original,'Original fundus photograph')}<img class="report-layer" src="${e(layer)}" alt="Aligned heatmap">`:image('','')}</div><figcaption>Grad-CAM visualization</figcaption></figure></div><p class="report-note">Grad-CAM indicates model attention, not verified lesions.</p><h2>02 / Classification probabilities</h2>${result.probabilities.map((p,i)=>`<div class="report-prob"><span>${i} — ${e(classes[i])}</span><div><i style="width:${p*100}%"></i></div><b>${(p*100).toFixed(1)}%</b></div>`).join('')}<p class="report-warning">AI-generated results are not a medical diagnosis and require review by a qualified healthcare professional.</p><div class="report-footer">EyeScan AI | Retinal Analysis Report</div></article>`;
}
// Wait for image decoding before printing; missing assets remain explicitly unavailable.
export async function printReport(container) {
  await Promise.all([...container.querySelectorAll('img')].map(async img=>{try{await img.decode();}catch{const parent=img.parentElement; if(img.classList.contains('report-layer')){parent.replaceChildren(document.createTextNode('Heatmap unavailable'));}else{parent.replaceChildren(document.createTextNode('Image unavailable'));}}}));
  window.print();
}
